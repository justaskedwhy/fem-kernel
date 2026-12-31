//! The memory budget (D-056, D-065): bytes in use, bytes promised to
//! plan-time reservations, and the hook through which fem-shm reports every
//! segment it creates and frees.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// Not `cfg(loom)`: tokio reads that flag too, and then does not build here.
#[cfg(fem_loom)]
use loom::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(fem_loom))]
use std::sync::atomic::{AtomicU64, Ordering};

use fem_ids::{ErrorCode, HistoryId, ModuleId, SegmentId, TaskId};
use fem_shm::{BackingKind, ReleaseHook};

/// The share of the budget from which objects go to disk. At the whole of it
/// the run is stopped, so that would be too late.
pub const SPILL_AT: f64 = 0.7;

/// Who holds or asked for memory. Used for reservations, for the
/// "biggest holders" list in `store.over_budget`, and in warnings.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Owner {
    /// A kernel task (fem-plan's scheduler).
    Task(TaskId),
    /// A module.
    Module(ModuleId),
    /// A history series.
    History(HistoryId),
    /// The kernel itself, with a short label such as `"mesh"`.
    Kernel(&'static str),
}

impl fmt::Display for Owner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Owner::Task(t) => write!(f, "task:{t}"),
            Owner::Module(m) => write!(f, "module:{m}"),
            Owner::History(h) => write!(f, "history:{h}"),
            Owner::Kernel(k) => write!(f, "kernel:{k}"),
        }
    }
}

impl Owner {
    /// Reads back what [`Owner`]'s `Display` wrote. Kernel labels that are
    /// not known come back as `Kernel("restored")`.
    pub fn parse(text: &str) -> Option<Owner> {
        let (kind, rest) = text.split_once(':')?;
        Some(match kind {
            "task" => Owner::Task(TaskId(rest.parse().ok()?)),
            "module" => Owner::Module(ModuleId::new(rest)),
            "history" => Owner::History(HistoryId(rest.parse().ok()?)),
            "kernel" => Owner::Kernel(match rest {
                "mesh" => "mesh",
                "space" => "space",
                "assembly" => "assembly",
                "plan" => "plan",
                "state" => "state",
                "qp_state" => "qp_state",
                "cache" => "cache",
                _ => "restored",
            }),
            _ => return None,
        })
    }
}

/// The budget's counters. `used` and `reserved` are atomics because
/// segments can be freed on any thread; everything else in the store is
/// touched only by the scheduler thread.
#[derive(Debug)]
pub struct Budget {
    limit: u64,
    used: AtomicU64,
    reserved: AtomicU64,
    outside: AtomicU64,
    peak: AtomicU64,
    window: AtomicU64,
    warn_at: f32,
}

impl Budget {
    /// A budget of `limit` bytes that warns above `warn_at` (a fraction of
    /// the limit, e.g. 0.85).
    pub fn new(limit: u64, warn_at: f32) -> Arc<Budget> {
        Arc::new(Budget {
            limit,
            used: AtomicU64::new(0),
            reserved: AtomicU64::new(0),
            outside: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            window: AtomicU64::new(0),
            warn_at,
        })
    }

    /// The limit in bytes.
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// Bytes held by live heap and shared segments.
    pub fn used(&self) -> u64 {
        self.used.load(Ordering::Acquire)
    }

    /// Bytes promised to reservations and not yet claimed.
    pub fn reserved(&self) -> u64 {
        self.reserved.load(Ordering::Acquire)
    }

    /// The highest `used` seen so far.
    pub fn peak(&self) -> u64 {
        self.peak.load(Ordering::Acquire)
    }

    /// The highest `used` since the last call of this, for the peak of a
    /// stage.
    pub fn take_window(&self) -> u64 {
        let now = self.used();
        self.window.swap(now, Ordering::AcqRel).max(now)
    }

    /// The warning threshold as a fraction of the limit.
    pub fn warn_at(&self) -> f32 {
        self.warn_at
    }

    /// Bytes that the run holds outside of the segments, as last measured:
    /// heap of the kernel, of libraries and of module processes (D-153).
    pub fn outside(&self) -> u64 {
        self.outside.load(Ordering::Acquire)
    }

    /// Notes what the run holds outside of the segments.
    pub fn set_outside(&self, bytes: u64) {
        self.outside.store(bytes, Ordering::Release);
    }

    /// All that counts: segments, promises, and what is outside of them.
    fn taken(&self) -> u64 {
        let own = self.used().saturating_add(self.reserved());
        own.saturating_add(self.outside())
    }

    /// Bytes that can still be allocated without passing the limit.
    pub fn free(&self) -> u64 {
        self.limit.saturating_sub(self.taken())
    }

    /// Where spilling starts, in bytes ([`SPILL_AT`]).
    pub fn spill_at(&self) -> u64 {
        (self.limit as f64 * SPILL_AT) as u64
    }

    /// By how much the run would be above [`Budget::spill_at`] with `bytes`
    /// more; 0 below it.
    pub fn excess(&self, bytes: u64) -> u64 {
        let then = self.taken().saturating_add(bytes);
        then.saturating_sub(self.spill_at())
    }

    /// True if `bytes` more fit under the limit.
    pub fn fits(&self, bytes: u64) -> bool {
        bytes <= self.free()
    }

    /// True once use is above the warning threshold.
    pub fn above_warning(&self) -> bool {
        (self.used() as f64) > (self.limit as f64) * f64::from(self.warn_at)
    }

    fn add_used(&self, n: u64) {
        let now = self.used.fetch_add(n, Ordering::AcqRel) + n;
        self.peak.fetch_max(now, Ordering::AcqRel);
        self.window.fetch_max(now, Ordering::AcqRel);
    }

    fn sub_used(&self, n: u64) {
        let before = self.used.fetch_sub(n, Ordering::AcqRel);
        debug_assert!(before >= n, "budget: more bytes freed than counted");
    }

    fn add_reserved(&self, n: u64) {
        self.reserved.fetch_add(n, Ordering::AcqRel);
    }

    fn sub_reserved(&self, n: u64) {
        let before = self.reserved.fetch_sub(n, Ordering::AcqRel);
        debug_assert!(
            before >= n,
            "budget: more reserved bytes returned than promised"
        );
    }
}

/// A promise of memory made at plan time (D-055, D-077). The bytes count
/// against the budget until the owner claims them by allocating, or until
/// the reservation is dropped.
#[derive(Debug)]
pub struct Reservation {
    bytes: u64,
    owner: Owner,
    budget: Arc<Budget>,
}

impl Reservation {
    pub(crate) fn new(bytes: u64, owner: Owner, budget: Arc<Budget>) -> Reservation {
        budget.add_reserved(bytes);
        Reservation {
            bytes,
            owner,
            budget,
        }
    }

    /// Bytes still promised.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Who the promise is for.
    pub fn owner(&self) -> &Owner {
        &self.owner
    }

    /// Turns up to `n` promised bytes into a real allocation: they stop
    /// counting as reserved (the allocation counts them as used instead).
    /// Returns how many bytes were claimed.
    pub fn claim(&mut self, n: u64) -> u64 {
        let c = n.min(self.bytes);
        self.bytes -= c;
        self.budget.sub_reserved(c);
        c
    }
}

impl Reservation {
    /// Gives back a claim whose allocation did not happen.
    pub(crate) fn unclaim(&mut self, n: u64) {
        self.bytes += n;
        self.budget.add_reserved(n);
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.sub_reserved(self.bytes);
    }
}

/// fem-store's [`ReleaseHook`] (D-068): the only place bytes enter and leave
/// `Budget.used`, so the count always equals the live segments.
///
/// Heap and shared segments count. File mappings (reloaded spill files,
/// mapped inputs) do not: their pages belong to the OS page cache, which
/// drops them under pressure on its own.
#[derive(Debug)]
pub struct StoreHook {
    budget: Arc<Budget>,
}

impl StoreHook {
    /// A hook that counts into `budget`.
    pub fn new(budget: Arc<Budget>) -> Arc<StoreHook> {
        Arc::new(StoreHook { budget })
    }
}

fn counted(kind: BackingKind) -> bool {
    matches!(kind, BackingKind::Heap | BackingKind::Shared)
}

impl ReleaseHook for StoreHook {
    fn allocated(&self, _id: SegmentId, bytes: usize, backing: BackingKind) {
        if counted(backing) {
            self.budget.add_used(bytes as u64);
        }
    }

    fn released(&self, _id: SegmentId, bytes: usize, backing: BackingKind) {
        if counted(backing) {
            self.budget.sub_used(bytes as u64);
        }
    }
}

/// A warning diagnostic (D-066): never stops the run, carries the owner,
/// the numbers and a hint.
#[derive(Clone, Debug, PartialEq)]
pub struct StoreWarning {
    /// `store.high_usage` or `store.spilling`.
    pub code: ErrorCode,
    /// Who it is about, when it is about one owner.
    pub owner: Option<Owner>,
    /// What happened, with the numbers.
    pub message: String,
    /// What to do about it.
    pub hint: String,
}

/// The default limit: 60% of the memory there is for the run (D-065). Falls
/// back to 4 GiB when that cannot be read.
pub fn default_limit() -> u64 {
    machine().map(|m| m.bytes / 10 * 6).unwrap_or(4 << 30)
}

/// A share of the memory there is for the run in bytes, for a budget given
/// in percent.
pub fn share_of_ram(share: f64) -> u64 {
    let all = machine().map_or((4u64 << 30) as f64 / 0.6, |m| m.bytes as f64);
    (all * share) as u64
}

/// The memory there is for this process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Machine {
    /// Bytes: the RAM, or the limit of a container or batch job when that is
    /// smaller.
    pub bytes: u64,
    /// The file that sets the limit, when it is not the RAM.
    pub limit: Option<PathBuf>,
}

/// Read once: it is asked for often, and a run keeps its budget.
pub fn machine() -> Option<Machine> {
    static ALL: std::sync::OnceLock<Option<Machine>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| smaller(physical_ram(), cgroup_limit()))
        .clone()
}

fn smaller(ram: Option<u64>, group: Option<(u64, PathBuf)>) -> Option<Machine> {
    match (ram, group) {
        (ram, Some((bytes, file))) if ram.is_none_or(|r| bytes < r) => Some(Machine {
            bytes,
            limit: Some(file),
        }),
        (ram, _) => ram.map(|bytes| Machine { bytes, limit: None }),
    }
}

#[cfg(target_os = "linux")]
fn cgroup_limit() -> Option<(u64, PathBuf)> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    limit_in(&own, Path::new("/sys/fs/cgroup"))
}

#[cfg(not(target_os = "linux"))]
fn cgroup_limit() -> Option<(u64, PathBuf)> {
    None
}

/// The smallest memory limit of the control groups in `own`, the text of
/// `/proc/self/cgroup`, and of those above them. A batch system often sets it
/// on a group further up. In a container the path may be that of the host,
/// which is not there; the group at the top is the container's own then.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn limit_in(own: &str, root: &Path) -> Option<(u64, PathBuf)> {
    let mut least: Option<(u64, PathBuf)> = None;
    for line in own.lines() {
        // `0::/path` for version 2, `4:cpu,memory:/path` for version 1.
        let mut parts = line.splitn(3, ':').skip(1);
        let (Some(kinds), Some(path)) = (parts.next(), parts.next()) else {
            continue;
        };
        let (top, file) = match kinds {
            "" => (root.to_path_buf(), "memory.max"),
            k if k.split(',').any(|k| k == "memory") => {
                (root.join("memory"), "memory.limit_in_bytes")
            }
            _ => continue,
        };
        let path = Path::new(path.trim_start_matches('/'));
        for up in path.ancestors() {
            let file = top.join(up).join(file);
            let text = std::fs::read_to_string(&file).unwrap_or_default();
            // `max` when there is none; version 1 has a huge number.
            let Ok(n) = text.trim().parse::<u64>() else {
                continue;
            };
            if n > 0 && least.as_ref().is_none_or(|l| n < l.0) {
                least = Some((n, file));
            }
        }
    }
    least
}

#[cfg(target_os = "linux")]
fn physical_ram() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

#[cfg(target_os = "macos")]
fn physical_ram() -> Option<u64> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    String::from_utf8(out.stdout).ok()?.trim().parse().ok()
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn physical_ram() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [10-5]: only the RAM of the machine counted.
    #[test]
    fn the_limit_of_a_container_or_batch_job_counts() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let put = |name: &str, text: &str| {
            let p = root.join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, text).unwrap();
            p
        };
        // Version 2: the limit is on the job, two groups up.
        put("slurm/job_7/step_0/user/memory.max", "max\n");
        let job = put("slurm/job_7/memory.max", "17179869184\n");
        put("slurm/memory.max", "max\n");
        let own = "0::/slurm/job_7/step_0/user\n";
        assert_eq!(limit_in(own, root), Some((16 << 30, job.clone())));
        // A path of the host, seen from a container.
        assert_eq!(limit_in("0::/docker/abc\n", root), None);
        let top = put("memory.max", "1073741824\n");
        assert_eq!(limit_in("0::/docker/abc\n", root), Some((1 << 30, top)));
        // Version 1, beside other controllers.
        let one = put("memory/batch/memory.limit_in_bytes", "2147483648\n");
        let own = "5:cpu,cpuacct:/batch\n4:memory:/batch\n1:name=systemd:/batch\n";
        assert_eq!(limit_in(own, root), Some((2 << 30, one.clone())));

        let m = smaller(Some(256 << 30), Some((16 << 30, job.clone())));
        assert_eq!(m.unwrap().limit, Some(job));
        // No limit, in version 1.
        let m = smaller(Some(256 << 30), Some((9223372036854771712, one)));
        let ram = Machine {
            bytes: 256 << 30,
            limit: None,
        };
        assert_eq!(m, Some(ram));
    }
}

#[cfg(all(test, fem_loom))]
mod loom_tests {
    //! Every interleaving of the budget's counters (D-137). Run with
    //! `RUSTFLAGS="--cfg fem_loom" cargo test -p fem-store --release --lib loom`.
    use super::*;

    /// Threads that allocate and free at once: the count never goes below
    /// zero (`sub_used` checks it), ends at zero, and the peak is at least
    /// the largest allocation and at most all of them together.
    #[test]
    fn loom_budget_counts_every_byte() {
        loom::model(|| {
            let budget = Budget::new(100, 0.85);
            let hs: Vec<_> = [10usize, 20]
                .map(|n| {
                    let hook = StoreHook::new(budget.clone());
                    loom::thread::spawn(move || {
                        hook.allocated(SegmentId(n as u64), n, BackingKind::Heap);
                        hook.released(SegmentId(n as u64), n, BackingKind::Heap);
                    })
                })
                .into();
            for h in hs {
                h.join().unwrap();
            }
            assert_eq!(budget.used(), 0);
            assert!((20..=30).contains(&budget.peak()), "{}", budget.peak());
        });
    }

    /// The scheduler turns a promise into an allocation while another
    /// thread frees a segment: the bytes promised come back, and the peak
    /// of the stage is taken without losing one of the next.
    #[test]
    fn loom_reservations_and_windows() {
        loom::model(|| {
            let budget = Budget::new(100, 0.85);
            let hook = StoreHook::new(budget.clone());
            hook.allocated(SegmentId(1), 40, BackingKind::Shared);
            let freed = {
                let hook = hook.clone();
                loom::thread::spawn(move || {
                    hook.released(SegmentId(1), 40, BackingKind::Shared);
                })
            };
            let mut r = Reservation::new(30, Owner::Kernel("mesh"), budget.clone());
            assert!(budget.free() <= 70);
            assert_eq!(r.claim(20), 20);
            hook.allocated(SegmentId(2), 20, BackingKind::Heap);
            let window = budget.take_window();
            assert!((40..=60).contains(&window), "{window}");
            drop(r);
            freed.join().unwrap();
            assert_eq!((budget.used(), budget.reserved()), (20, 0));
            assert!((20..=60).contains(&budget.take_window()));
        });
    }
}

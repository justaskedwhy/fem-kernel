//! The run folder (D-061, L-50): `runs/<timestamp>_<hash>/`, never
//! overwritten.
//!
//! ```text
//! runs/20261218T101500Z_3f2a9c1e/
//!   problem.toml   the problem as run (includes and --set applied)
//!   modules.lock   the lock the run used, when there is one
//!   plan.json      pipeline, forms, task graph, memory estimate
//!   run.json       the run record (D-091), rewritten at the end
//!   log.jsonl      structured log (fem-cli installs the subscriber)
//!   results.h5     the outputs, one group per output time
//!   report.json    timings, memory peaks, warnings, module list
//!   modules/       messages of each module, T0 exchange folders
//!   spill/         spilled objects (kernel binary files, D-066)
//!   checkpoints/   between-step checkpoints (D-099)
//! ```

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use fem_ids::{Hash256, codes};
use fem_schema::ErrorObject;

/// A run folder.
#[derive(Clone, Debug)]
pub struct RunFolder {
    /// Its root.
    pub root: PathBuf,
    /// Its name (`run_id` in run.json).
    pub id: String,
}

/// UTC civil time from a Unix time (days-from-civil, Howard Hinnant).
fn civil(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y };
    (
        y,
        m,
        d,
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
    )
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Now as RFC 3339 UTC.
pub fn rfc3339() -> String {
    let (y, mo, d, h, mi, s) = civil(now_secs());
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

fn stamp() -> String {
    let (y, mo, d, h, mi, s) = civil(now_secs());
    format!("{y:04}{mo:02}{d:02}T{h:02}{mi:02}{s:02}Z")
}

/// The error for a file that could not be written: with its path, and what
/// to do when the disk is full.
pub fn cannot_write(path: &Path, why: &str) -> ErrorObject {
    let m = format!("cannot write {}: {why}", path.display());
    let e = ErrorObject::new(codes::PXF_IO, m);
    if !why.contains("No space left") && !why.contains("quota") {
        return e;
    }
    e.with_hint("make room on that disk; `runs` may also be a link to a folder on another one")
}

impl RunFolder {
    /// Creates `<runs>/<name>` (`--out NAME`) or `<runs>/<timestamp>_<hash>`.
    /// An existing folder is never reused: a timestamped name gets a
    /// suffix, a chosen name is an error.
    pub fn create(
        runs: &Path,
        out: Option<&str>,
        hash: &Hash256,
    ) -> Result<RunFolder, ErrorObject> {
        let io = |p: &Path, e: std::io::Error| {
            ErrorObject::new(codes::PXF_IO, format!("run folder {}: {e}", p.display()))
        };
        std::fs::create_dir_all(runs).map_err(|e| io(runs, e))?;
        let base = match out {
            Some(n) => n.to_string(),
            None => format!("{}_{}", stamp(), &hash.to_hex()[..8]),
        };
        let mut id = base.clone();
        let mut k = 1;
        loop {
            let root = runs.join(&id);
            match std::fs::create_dir(&root) {
                Ok(()) => {
                    for sub in ["spill", "checkpoints"] {
                        std::fs::create_dir_all(root.join(sub)).map_err(|e| io(&root, e))?;
                    }
                    return Ok(RunFolder { root, id });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if out.is_some() {
                        return Err(ErrorObject::new(
                            codes::PLAN_PROBLEM,
                            format!(
                                "run folder {} exists; a run folder is never overwritten (pick another --out)",
                                root.display()
                            ),
                        ));
                    }
                    k += 1;
                    id = format!("{base}-{k}");
                }
                Err(e) => return Err(io(&root, e)),
            }
        }
    }

    /// Removes all folders in `dir` but the newest `n`.
    pub fn keep_newest(dir: &Path, n: usize) {
        let mut all: Vec<_> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
            .filter(|(_, p)| p.is_dir())
            .collect();
        all.sort();
        for (_, p) in all.iter().rev().skip(n) {
            let _ = std::fs::remove_dir_all(p);
        }
    }

    /// A file in the folder.
    pub fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    /// Where fem-cli writes the log.
    pub fn log_path(&self) -> PathBuf {
        self.path("log.jsonl")
    }

    /// Writes a file, reporting failures as errors. It appears all at once,
    /// under another name until it is complete: a run that is killed, or a
    /// full disk, leaves the old file or none, never half of one.
    pub fn write(&self, name: &str, bytes: &[u8]) -> Result<(), ErrorObject> {
        let p = self.path(name);
        let new = self.path(&format!(".{name}.new"));
        std::fs::write(&new, bytes)
            .and_then(|()| std::fs::rename(&new, &p))
            .map_err(|e| {
                let _ = std::fs::remove_file(&new);
                cannot_write(&p, &e.to_string())
            })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_file_is_replaced_all_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let folder = super::RunFolder {
            root: dir.path().into(),
            id: "x".into(),
        };
        folder.write("run.json", b"old").unwrap();
        folder.write("run.json", b"new").unwrap();
        let all = std::fs::read_dir(dir.path()).unwrap();
        let all: Vec<_> = all.map(|e| e.unwrap().file_name()).collect();
        assert_eq!(all, ["run.json"]);
        assert_eq!(std::fs::read(folder.path("run.json")).unwrap(), b"new");
        // What cannot be written leaves the old file, and the error its path.
        std::fs::create_dir(folder.path(".run.json.new")).unwrap();
        let e = folder.write("run.json", b"newer").unwrap_err();
        assert!(e.message.contains("cannot write"), "{}", e.message);
        assert!(e.message.contains("run.json"), "{}", e.message);
        assert_eq!(std::fs::read(folder.path("run.json")).unwrap(), b"new");
    }

    #[test]
    fn civil_dates() {
        assert_eq!(super::civil(0), (1970, 1, 1, 0, 0, 0));
        // 2026-12-18T10:15:00Z
        assert_eq!(super::civil(1_797_588_900), (2026, 12, 18, 10, 15, 0));
    }
}

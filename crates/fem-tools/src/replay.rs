//! `fem replay <run>`: makes calls of a run again, with the inputs, the
//! params and the answers of services that the run kept, and compares what
//! comes out (D-137). The calls are in `objects/` of a run with
//! `--keep-intermediates`; a call in which a module stopped is in `bad/` of
//! every run.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fem_host::record::{self, Answers, CALLS, Kept};
use fem_host::{CallSpec, Host, HostConfig, InstanceId};
use fem_ids::{StageId, codes};
use fem_pxf::{DType, PxfObject};
use fem_runtime::{Runtime, RuntimeConfig};
use fem_schema::ErrorObject;
use fem_shm::{Allocator, NoopHook};
use serde_json::Value;

use crate::tools::{ModulesScope, read_json};

/// Numbers that differ by less than this, relative to the largest of their
/// array, are the same up to the order in which threads add.
const ROUNDING: f64 = 1e-10;

/// Which calls to make again.
#[derive(Clone, Debug, Default)]
pub struct ReplayOptions {
    /// Only the calls of this stage.
    pub stage: Option<String>,
    /// Only this call.
    pub call: Option<u64>,
    /// `--module-dir` folders.
    pub extra: Vec<PathBuf>,
    /// The project; `None` is the one that holds the run folder.
    pub project: Option<PathBuf>,
}

/// How a call went the second time.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// Every bit is the same.
    Same,
    /// The numbers differ by rounding: the largest relative difference.
    Rounding(f64),
    /// It failed as in the run.
    FailsAgain(ErrorObject),
    /// Something else came out: what differs.
    Differs(Vec<String>),
}

/// A call made again.
#[derive(Clone, Debug)]
pub struct Replayed {
    /// The call as the run kept it.
    pub kept: Kept,
    /// What came of it.
    pub outcome: Outcome,
}

/// What `fem replay` did.
#[derive(Debug)]
pub struct Replay {
    /// The folder the calls are from.
    pub from: PathBuf,
    /// The calls, in the order of the run.
    pub calls: Vec<Replayed>,
    /// What to know when reading them.
    pub notes: Vec<String>,
}

type Res<T> = Result<T, ErrorObject>;

/// Makes the calls of a run again.
pub fn replay(run: &Path, opts: &ReplayOptions) -> Result<Replay, Vec<ErrorObject>> {
    let one = |e: ErrorObject| vec![e];
    let info = read_json(&run.join("run.json")).map_err(one)?;
    let dir = [run.join("objects"), run.join("bad")]
        .into_iter()
        .find(|d| d.join(CALLS).exists());
    let Some(dir) = dir else {
        let m = format!("{} kept no calls", run.display());
        let h = "run the problem again with --keep-intermediates; without it only a call in which a module stopped is kept";
        return Err(one(ErrorObject::new(codes::PLAN_PROBLEM, m).with_hint(h)));
    };
    let kept = record::read_calls(&dir).map_err(one)?;
    let chosen = choose(&kept, opts).map_err(one)?;

    let project = match &opts.project {
        Some(p) => p.clone(),
        // The run folder is <project>/runs/<name>.
        None => match std::fs::canonicalize(run) {
            Ok(p) => p.ancestors().nth(2).unwrap_or(&p).to_path_buf(),
            Err(_) => PathBuf::from("."),
        },
    };
    let scope = ModulesScope {
        project,
        extra: opts.extra.clone(),
        isolated: false,
    };
    let registry = scope.registry()?;
    let mut notes = changed(&info, &registry, &kept, &chosen);
    let answers = Arc::new(Answers::new(dir.clone()));
    let tmp = tempfile::tempdir()
        .map_err(|e| one(ErrorObject::new(codes::PXF_IO, format!("no folder: {e}"))))?;
    let mut hc = HostConfig::new(tmp.path());
    // The run let these modules in already.
    hc.dev = true;
    hc.replay = Some(answers.clone());
    let cores = kept.iter().filter_map(|k| k.cores).max().unwrap_or(1);
    hc.threads = cores;
    let rt = Runtime::new(RuntimeConfig::with_cores(cores as usize))
        .map_err(|e| one(ErrorObject::new(e.code(), e.to_string())))?;
    let alloc = Arc::new(Allocator::new(Arc::new(NoopHook)));
    let host = Host::new(hc, registry, rt, alloc);

    let mut calls = Vec::new();
    let instances: BTreeSet<u32> = chosen.iter().map(|c| kept[*c].instance).collect();
    let all_kept = dir.ends_with("objects");
    for inst in instances {
        let last = chosen.iter().filter(|c| kept[**c].instance == inst).max();
        let own = kept[..=*last.expect("it has a chosen call")].iter();
        let own = own.enumerate().filter(|(_, k)| k.instance == inst);
        let mut id = None;
        for (n, k) in own {
            let again = match (k.method.as_str(), id) {
                ("configure", _) => {
                    let conf = Value::Object(k.params.clone());
                    id = Some(
                        host.start(&at_version(&k.module), &k.slot, conf)
                            .map_err(one)?,
                    );
                    continue;
                }
                ("initialize" | "checkpoint" | "shutdown", _) => continue,
                (_, None) => {
                    let m = format!("{} has no `configure` of {}", dir.display(), k.module);
                    return Err(one(ErrorObject::new(codes::PLAN_PROBLEM, m)));
                }
                (_, Some(id)) => again(&host, &answers, &dir, tmp.path(), id, k).map_err(one)?,
            };
            if chosen.contains(&n) {
                calls.push(Replayed {
                    kept: k.clone(),
                    outcome: again,
                });
            }
        }
    }
    host.shutdown_all();
    calls.sort_by_key(|c| c.kept.call);
    if !all_kept {
        notes.push("only the call in which the module stopped was kept, so a module that builds on earlier calls does not have them".into());
    }
    Ok(Replay {
        from: dir,
        calls,
        notes,
    })
}

/// The places in `kept` of the calls to compare.
fn choose(kept: &[Kept], opts: &ReplayOptions) -> Res<BTreeSet<usize>> {
    let runs = |k: &&Kept| k.method == "run";
    let bad = |m: String, known: BTreeSet<String>| {
        let known: Vec<String> = known.into_iter().collect();
        let h = format!("there are {}", known.join(", "));
        Err(ErrorObject::new(codes::PLAN_PROBLEM, m).with_hint(h))
    };
    let is = |k: &Kept| {
        k.method == "run"
            && opts.call.is_none_or(|c| c == k.call)
            && opts
                .stage
                .as_deref()
                .is_none_or(|s| k.stage.as_deref() == Some(s))
    };
    let found: BTreeSet<usize> = (0..kept.len()).filter(|i| is(&kept[*i])).collect();
    if !found.is_empty() {
        return Ok(found);
    }
    let stages = || kept.iter().filter(runs).filter_map(|k| k.stage.clone());
    match (&opts.stage, opts.call) {
        (Some(s), _) if !stages().any(|x| x == *s) => bad(
            format!("no call of a stage {s} was kept"),
            stages().collect(),
        ),
        (_, Some(c)) => {
            let all = kept.iter().filter(runs);
            let all = all.map(|k| format!("{} ({})", k.call, k.operation.as_deref().unwrap_or("")));
            let mut all: Vec<String> = all.collect();
            let more = all.len().saturating_sub(10);
            all.truncate(10);
            if more > 0 {
                all.push(format!("and {more} more"));
            }
            let m = format!("call {c} was not kept");
            let h = format!("the calls are {}", all.join(", "));
            Err(ErrorObject::new(codes::PLAN_PROBLEM, m).with_hint(h))
        }
        _ => bad("no call to a module was kept".into(), BTreeSet::new()),
    }
}

/// `id@1.2.3` as a reference to that very version.
fn at_version(label: &str) -> String {
    label.replacen('@', "@=", 1)
}

/// Modules that are not what they were in the run.
fn changed(
    info: &Value,
    registry: &fem_host::Registry,
    kept: &[Kept],
    chosen: &BTreeSet<usize>,
) -> Vec<String> {
    let used: BTreeSet<&str> = chosen.iter().map(|c| kept[*c].module.as_str()).collect();
    let was = |label: &str| {
        let l = info["modules"].as_array()?.iter();
        let mut of = l.filter(|m| {
            format!(
                "{}@{}",
                m["id"].as_str().unwrap_or(""),
                m["version"].as_str().unwrap_or("")
            ) == label
        });
        of.next()?["hash"].as_str().map(str::to_string)
    };
    let now = |label: &str| {
        let mut all = registry.modules();
        all.find(|r| r.label() == label).map(|r| r.hash.to_hex())
    };
    let differs = |l: &&&str| matches!((was(l), now(l)), (Some(a), Some(b)) if a != b);
    let text = |l: &&str| format!("the files of {l} changed since the run");
    used.iter().filter(differs).map(text).collect()
}

/// Makes one call again.
fn again(
    host: &Host,
    answers: &Answers,
    dir: &Path,
    tmp: &Path,
    id: InstanceId,
    k: &Kept,
) -> Res<Outcome> {
    let mut inputs = Vec::new();
    for (port, file) in &k.inputs {
        inputs.push((
            port.clone(),
            record::read_object(dir, file, host.allocator())?,
        ));
    }
    let mut params = k.params.clone();
    // A writer must not write over the files of the run.
    if let Some(p) = params.get_mut("out_dir") {
        let out = tmp.join("output");
        let _ = std::fs::create_dir_all(&out);
        *p = Value::from(out.display().to_string());
    }
    let spec = CallSpec {
        method: k.method.clone(),
        operation: k.operation.clone(),
        params,
        inputs,
        outputs: k.ports.clone(),
        stage: k.stage.as_deref().map(StageId::new),
        deadline: None,
        cores: k.cores,
    };
    answers.next_call(k);
    let out = match (host.call(id, spec), &k.error) {
        (Ok(_), Some(was)) => {
            let m = format!("it works now; in the run it failed: {}", was.message);
            return Ok(Outcome::Differs(vec![m]));
        }
        (Err(e), Some(was)) if e.code == was.code => return Ok(Outcome::FailsAgain(e)),
        (Err(e), _) => {
            let hint = e.hint.map(|h| format!(" ({h})")).unwrap_or_default();
            let m = format!("it fails [{}]: {}{hint}", e.code.as_str(), e.message);
            return Ok(Outcome::Differs(vec![m]));
        }
        (Ok(out), None) => out,
    };
    let mut worst: f64 = 0.0;
    let mut wrong = Vec::new();
    for (port, file) in &k.outputs {
        let was = record::read_object(dir, file, host.allocator())?;
        match out.output(port) {
            None => wrong.push(format!("no output {port}")),
            Some(now) => objects(port, &was, now, &mut worst, &mut wrong),
        }
    }
    values("result", &k.result, &out.result, &mut worst, &mut wrong);
    Ok(if !wrong.is_empty() {
        Outcome::Differs(wrong)
    } else if worst > 0.0 {
        Outcome::Rounding(worst)
    } else {
        Outcome::Same
    })
}

fn objects(port: &str, was: &PxfObject, now: &PxfObject, worst: &mut f64, wrong: &mut Vec<String>) {
    if was.content_hash() == now.content_hash() {
        return;
    }
    if was.object_type() != now.object_type() {
        let (a, b) = (was.object_type(), now.object_type());
        wrong.push(format!("{port} is a {b}, it was a {a}"));
        return;
    }
    values(port, was.meta(), now.meta(), worst, wrong);
    for (path, a) in was.arrays() {
        let at = format!("{port}.{}", path.as_str());
        let Some(b) = now.get(path.as_str()) else {
            wrong.push(format!("no {at}"));
            continue;
        };
        if (a.shape(), a.dtype()) != (b.shape(), b.dtype()) {
            let (s, t) = (a.shape(), b.shape());
            wrong.push(format!("{at} has the shape {t:?}, it had {s:?}"));
            continue;
        }
        let (kind, (Ok(a), Ok(b))) = (a.dtype(), (a.read(), b.read())) else {
            wrong.push(format!("{at} cannot be read"));
            continue;
        };
        if a.bytes() == b.bytes() {
            continue;
        }
        let far = match kind {
            DType::F64 => difference::<f64>(a.as_slice().ok(), b.as_slice().ok()),
            DType::F32 => difference::<f32>(a.as_slice().ok(), b.as_slice().ok()),
            _ => f64::INFINITY,
        };
        judge(&at, far, worst, wrong);
    }
}

/// The largest difference, relative to the largest number of the run.
fn difference<T: Copy + Into<f64>>(a: Option<&[T]>, b: Option<&[T]>) -> f64 {
    let (Some(a), Some(b)) = (a, b) else {
        return f64::INFINITY;
    };
    let (mut size, mut far) = (0.0f64, 0.0f64);
    for (a, b) in a.iter().zip(b) {
        let (a, b): (f64, f64) = ((*a).into(), (*b).into());
        if a.to_bits() == b.to_bits() {
            size = size.max(a.abs());
        } else if a.is_finite() && b.is_finite() {
            size = size.max(a.abs());
            far = far.max((a - b).abs());
        } else {
            return f64::INFINITY;
        }
    }
    if far == 0.0 {
        0.0
    } else {
        far / size.max(f64::MIN_POSITIVE)
    }
}

fn judge(at: &str, far: f64, worst: &mut f64, wrong: &mut Vec<String>) {
    if far <= ROUNDING {
        *worst = worst.max(far);
    } else if far.is_finite() {
        wrong.push(format!(
            "{at} differs by up to {far:.2e} of its largest number"
        ));
    } else {
        wrong.push(format!("{at} differs"));
    }
}

/// Keys with what a module measured of its own work.
fn own_time(key: &str) -> bool {
    key == "metrics" || key.ends_with("time_s")
}

/// JSON values; what the module measured of itself is new each time.
fn values(at: &str, was: &Value, now: &Value, worst: &mut f64, wrong: &mut Vec<String>) {
    match (was, now) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for k in keys.into_iter().filter(|k| !own_time(k)) {
                let none = Value::Null;
                let (x, y) = (a.get(k).unwrap_or(&none), b.get(k).unwrap_or(&none));
                values(&format!("{at}.{k}"), x, y, worst, wrong);
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                values(&format!("{at}[{i}]"), x, y, worst, wrong);
            }
        }
        _ if was == now => {}
        _ => match (was.as_f64(), now.as_f64()) {
            (Some(a), Some(b)) => judge(at, difference(Some(&[a]), Some(&[b])), worst, wrong),
            _ => wrong.push(format!("{at} is {now}, it was {was}")),
        },
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn rounding_is_told_from_other_numbers() {
        let far = |a: Value, b: Value| {
            let (mut worst, mut wrong) = (0.0, vec![]);
            values("result", &a, &b, &mut worst, &mut wrong);
            (worst, wrong)
        };
        let same = far(
            json!({"n": [1, 2.5], "metrics": {"s": 1}}),
            json!({"n": [1, 2.5], "metrics": {"s": 2}}),
        );
        assert_eq!(same, (0.0, vec![]));
        let (worst, wrong) = far(json!({"n": 1.0}), json!({"n": 1.0 + 1e-13}));
        assert!(worst > 0.0 && wrong.is_empty());
        let (_, wrong) = far(json!({"n": 1.0}), json!({"n": 1.5}));
        assert_eq!(
            wrong,
            ["result.n differs by up to 5.00e-1 of its largest number"]
        );
        let (_, wrong) = far(json!({"n": 1.0}), json!({}));
        assert_eq!(wrong, ["result.n is null, it was 1.0"]);
        assert_eq!(
            difference(Some(&[1.0, f64::NAN]), Some(&[1.0, 2.0])),
            f64::INFINITY
        );
        assert_eq!(at_version("a.b@1.2.0"), "a.b@=1.2.0");
    }
}

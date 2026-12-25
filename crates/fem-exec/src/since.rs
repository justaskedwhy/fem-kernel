//! What changed since the last run of the same problem file (D-105): a
//! module with other content gives other results, whatever its version says.

use std::path::Path;

use fem_plan::resolve::SlotUse;
use serde_json::{Value, json};

/// Run folders looked at, the newest first.
const MOST: usize = 50;

fn read(run: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(run.join("run.json")).ok()?;
    serde_json::from_str(&text).ok()
}

/// run.json of the last run of `problem` in `runs`, other than `own`.
fn last(runs: &Path, own: &Path, problem: &Path) -> Option<Value> {
    let full = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let problem = full(problem);
    let mut all: Vec<_> = std::fs::read_dir(runs)
        .ok()?
        .flatten()
        .filter(|e| e.path() != own)
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    all.sort();
    let mut found = all
        .into_iter()
        .rev()
        .take(MOST)
        .filter_map(|(_, p)| read(&p));
    found.find(|r| {
        let of = r["problem"]["path"].as_str().map(Path::new);
        let ran = r["dry_run"] != true && r["modules"].is_array();
        ran && of.is_some_and(|p| full(p) == problem)
    })
}

/// The modules of `uses` that are not what the last run of `problem` used.
pub(crate) fn changed(runs: &Path, own: &Path, problem: &Path, uses: &[&SlotUse]) -> Vec<Value> {
    let Some(old) = last(runs, own, problem) else {
        return vec![];
    };
    let mut out: Vec<Value> = Vec::new();
    for m in old["modules"].as_array().into_iter().flatten() {
        let id = m["id"].as_str().unwrap_or_default();
        let now = uses.iter().find(|u| u.record.id.as_str() == id);
        let Some(r) = now.map(|u| &u.record) else {
            continue;
        };
        let hash = r.hash.to_hex();
        if m["hash"] == hash.as_str() || out.iter().any(|c| c["id"] == id) {
            continue;
        }
        out.push(json!({
            "id": id, "run": old["run_id"],
            "old": {"version": m["version"], "hash": m["hash"]},
            "new": {"version": r.version.to_string(), "hash": hash},
        }));
    }
    out
}

/// An entry of [`changed`] for people.
pub(crate) fn text(c: &Value) -> String {
    let t = |v: &Value| v.as_str().unwrap_or("?").to_string();
    let short = |v: &Value| t(v).chars().take(12).collect::<String>();
    let (old, new) = (&c["old"], &c["new"]);
    let what = match old["version"] == new["version"] {
        true => format!("{}@{} changed", t(&c["id"]), t(&new["version"])),
        false => format!(
            "{} went from {} to {}",
            t(&c["id"]),
            t(&old["version"]),
            t(&new["version"])
        ),
    };
    format!(
        "{what} since the last run of this problem; that was {} with hash {}, now it is {}",
        t(&c["run"]),
        short(&old["hash"]),
        short(&new["hash"])
    )
}

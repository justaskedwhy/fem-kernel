//! `fem bench`: a standard example on fixed mesh sizes, as it is and with a
//! module in the slot it fills: time, memory and data per stage, so that
//! modules, tiers and languages can be compared on one machine (D-053).

use std::path::{Path, PathBuf};
use std::process::Command;

use fem_host::{ModuleRecord, Origin, registry};
use fem_ids::codes;
use fem_schema::ErrorObject;
use serde_json::{Value as Json, json};
use toml::Table;

use crate::examples::{FILES, Module, problem};

/// What to measure.
#[derive(Clone, Debug)]
pub struct BenchOptions {
    /// Folders of the modules; none = the reference modules alone.
    pub modules: Vec<PathBuf>,
    /// An example (`E06`, `E06_heat/bdf2`); `None` = the first that each
    /// module has a place in.
    pub example: Option<String>,
    /// How often the mesh of the example is refined, one size each.
    pub refine: Vec<u32>,
    /// Runs of each; the fastest counts.
    pub repeat: u32,
}

/// One stage of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct StageCost {
    /// Its name.
    pub stage: String,
    /// Seconds.
    pub seconds: f64,
    /// Most memory of the budget in use, in bytes.
    pub peak: u64,
    /// Bytes to and from modules.
    pub moved: u64,
}

/// One problem on one mesh with one set of modules.
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    /// `E01_poisson/problem`.
    pub example: String,
    /// How often every cell was split.
    pub refine: u32,
    /// The module in the example, or `reference`.
    pub module: String,
    /// How it is called, if it is one module.
    pub tier: Option<String>,
    /// Size of the problem.
    pub cells: u64,
    /// Unknowns.
    pub dofs: u64,
    /// Seconds from start to end.
    pub wall_s: f64,
    /// Most memory of the budget in use.
    pub peak: u64,
    /// Per stage, in the order they ran.
    pub stages: Vec<StageCost>,
    /// Of the module, or of all modules of the reference: calls, seconds in
    /// them, seconds the kernel took around them, and the most memory its
    /// process held.
    pub calls: (u64, f64, f64, Option<u64>),
}

impl Measured {
    /// For scripts.
    pub fn json(&self) -> Json {
        let stages = self.stages.iter().map(
            |s| json!({"stage": s.stage, "seconds": s.seconds, "peak": s.peak, "moved": s.moved}),
        );
        json!({"example": self.example, "refine": self.refine, "module": self.module,
               "tier": self.tier, "cells": self.cells, "dofs": self.dofs, "wall_s": self.wall_s,
               "peak": self.peak, "stages": stages.collect::<Vec<_>>(),
               "calls": self.calls.0, "module_s": self.calls.1, "around_s": self.calls.2,
               "module_peak": self.calls.3})
    }
}

fn io(e: std::io::Error) -> ErrorObject {
    ErrorObject::new(codes::PXF_IO, format!("bench: {e}"))
}

/// The seconds, memory and bytes of each stage: the nodes of the graph
/// without the loops, whose costs are those of the nodes in them.
fn stages(nodes: &Json) -> Vec<StageCost> {
    let nodes: Vec<&Json> = nodes.as_array().into_iter().flatten().collect();
    let id = |n: &Json| n["id"].as_str().unwrap_or_default().to_string();
    let mut out: Vec<StageCost> = Vec::new();
    for n in &nodes {
        let own = id(n) + ".";
        if nodes.iter().any(|m| id(m).starts_with(&own)) {
            continue;
        }
        let name = n["stage"].as_str().unwrap_or("-");
        let num = |k: &str| n[k].as_u64().unwrap_or(0);
        let at = out.iter().position(|s| s.stage == name).unwrap_or_else(|| {
            out.push(StageCost {
                stage: name.into(),
                seconds: 0.0,
                peak: 0,
                moved: 0,
            });
            out.len() - 1
        });
        let s = &mut out[at];
        s.seconds += n["seconds"].as_f64().unwrap_or(0.0);
        s.peak = s.peak.max(num("peak"));
        s.moved += num("bytes_in") + num("bytes_out");
    }
    out
}

struct Bench<'a> {
    fem: &'a Path,
    modules: Option<&'a Path>,
    work: &'a Path,
    repeat: u32,
}

impl Bench<'_> {
    /// Runs one problem; `Err(text)` when it does not work.
    fn run(
        &self,
        name: &str,
        p: &Table,
        refine: u32,
        module: Option<&ModuleRecord>,
    ) -> Result<Measured, String> {
        let (dir, _) = name.split_once('/').unwrap_or((name, ""));
        let here = tempfile::tempdir_in(self.work).map_err(|e| e.to_string())?;
        for (_, file, text) in FILES.iter().filter(|f| f.0 == dir) {
            std::fs::write(here.path().join(file), text).map_err(|e| e.to_string())?;
        }
        let mut p = p.clone();
        // Only the solve: no study over several meshes, no checks.
        p.remove("expect");
        finer(&mut p, refine);
        let text = toml::to_string(&p).map_err(|e| e.to_string())?;
        std::fs::write(here.path().join("bench.toml"), text).map_err(|e| e.to_string())?;
        let mut best: Option<Measured> = None;
        for k in 0..self.repeat.max(1) {
            let run = format!("r{k}");
            let mut c = Command::new(self.fem);
            c.current_dir(here.path());
            c.args(["run", "bench.toml", "--dev", "--log", "json", "--out", &run]);
            if let Some(m) = self.modules {
                c.arg("--module-dir").arg(m);
            }
            let o = c.output().map_err(|e| e.to_string())?;
            if !o.status.success() {
                let text = String::from_utf8_lossy(&o.stderr);
                let lines = text.lines().filter_map(|l| serde_json::from_str(l).ok());
                let mut errors = lines.filter(|l: &Json| l["severity"] == "error");
                let first = errors.next().map(|e| {
                    let t = |k: &str| e[k].as_str().unwrap_or_default().to_string();
                    format!("{}: {}", t("code"), t("message"))
                });
                return Err(first.unwrap_or_else(|| text.trim().to_string()));
            }
            let read = |f: &str| -> Result<Json, String> {
                let at = here.path().join("runs").join(&run).join(f);
                let text = std::fs::read_to_string(&at).map_err(|e| e.to_string())?;
                serde_json::from_str(&text).map_err(|e| e.to_string())
            };
            let one = measured(name, refine, module, &read("report.json")?);
            if best.as_ref().is_none_or(|b| one.wall_s < b.wall_s) {
                best = Some(one);
            }
        }
        best.ok_or_else(|| "nothing ran".into())
    }
}

/// Splits every cell `n` times, with the entry the problem has for that or
/// with the reference module.
fn finer(p: &mut Table, n: u32) {
    const REFINE: &str = "fem.ref.refine";
    let list = p
        .entry("mesh_transform")
        .or_insert_with(|| toml::Value::Array(vec![]));
    let Some(list) = list.as_array_mut() else {
        return;
    };
    let ours = |e: &toml::Value| {
        let used = e.get("use").and_then(toml::Value::as_str);
        used.is_some_and(|u| u.split('@').next() == Some(REFINE))
    };
    let k = list.iter().position(ours).unwrap_or_else(|| {
        let mut t = Table::new();
        t.insert("use".into(), format!("{REFINE}@*").into());
        list.push(t.into());
        list.len() - 1
    });
    if let Some(t) = list[k].as_table_mut() {
        let params = t.entry("params").or_insert_with(|| Table::new().into());
        if let Some(params) = params.as_table_mut() {
            params.insert("levels".into(), i64::from(n).into());
        }
    }
}

fn measured(name: &str, refine: u32, module: Option<&ModuleRecord>, r: &Json) -> Measured {
    let own = |m: &&Json| module.is_none_or(|x| m["module"] == x.label().as_str());
    let calls = r["module_calls"].as_array().into_iter().flatten();
    let mut sum = (0, 0.0, 0.0, None);
    for m in calls.filter(own) {
        sum.0 += m["calls"].as_u64().unwrap_or(0);
        sum.1 += m["seconds"].as_f64().unwrap_or(0.0);
        sum.2 += m["around_s"].as_f64().unwrap_or(0.0);
        sum.3 = sum.3.max(m["peak_memory"].as_u64());
    }
    let tier = module.and_then(|x| {
        let mut all = r["modules"].as_array().into_iter().flatten();
        let used = all.find(|m| m["id"] == x.id.as_str())?;
        used["tier"].as_str().map(str::to_string)
    });
    Measured {
        example: name.into(),
        refine,
        module: module.map_or("reference".into(), ModuleRecord::label),
        tier,
        cells: r["stats"]["cells"].as_u64().unwrap_or(0),
        dofs: r["stats"]["dofs"].as_u64().unwrap_or(0),
        wall_s: r["wall_s"].as_f64().unwrap_or(0.0),
        peak: r["memory"]["peak"].as_u64().unwrap_or(0),
        stages: stages(&r["stages"]),
        calls: sum,
    }
}

/// The problem files to try, in order.
fn candidates(example: Option<&str>) -> Result<Vec<(&'static str, &'static str)>, ErrorObject> {
    let all = || {
        let toml = FILES.iter().filter(|f| f.1.ends_with(".toml"));
        toml.map(|f| (f.0, f.1))
    };
    let Some(want) = example else {
        // A folder's `problem.toml` is what it is about.
        let (mut main, rest): (Vec<_>, Vec<_>) = all().partition(|f| f.1 == "problem.toml");
        main.extend(rest);
        return Ok(main);
    };
    let (folder, file) = want.split_once('/').unwrap_or((want, "problem"));
    let folder = crate::examples::files(folder).map(|f| f.0);
    let file = format!("{}.toml", file.trim_end_matches(".toml"));
    let hit: Vec<_> = all()
        .filter(|f| Some(f.0) == folder && f.1 == file)
        .collect();
    match hit.is_empty() {
        false => Ok(hit),
        true => {
            let m = format!("there is no example {want}");
            let names = crate::examples::names().join(", ");
            Err(ErrorObject::new(codes::PLAN_PROBLEM, m).with_hint(format!("there is {names}")))
        }
    }
}

/// Runs the examples as the options say; `on` hears of every result.
pub fn bench(
    o: &BenchOptions,
    fem: &Path,
    on: &mut dyn FnMut(&Measured),
) -> Result<Vec<Measured>, ErrorObject> {
    let work = tempfile::tempdir().map_err(io)?;
    let links = work.path().join("modules-under-test");
    std::fs::create_dir(&links).map_err(io)?;
    let mut records = Vec::new();
    for m in &o.modules {
        let folder = std::fs::canonicalize(m).map_err(io)?;
        let r = registry::load_module(&folder, Origin::Builtin)?;
        if !r.id.as_str().starts_with("fem.") {
            std::os::unix::fs::symlink(&folder, links.join(r.id.as_str())).map_err(io)?;
        }
        records.push(r);
    }
    let b = Bench {
        fem,
        modules: Some(&links),
        work: work.path(),
        repeat: o.repeat,
    };
    let files = candidates(o.example.as_deref())?;
    // Which example each module goes into; several may share one.
    // An example, its problem, and each module with the problem that has it.
    type Row<'a> = (String, Table, Vec<(&'a ModuleRecord, Table)>);
    let mut plan: Vec<Row> = Vec::new();
    if records.is_empty() {
        let (dir, file) = files[0];
        plan.push((label(dir, file), problem(dir, file), vec![]));
    }
    let probe = Bench { repeat: 1, ..b };
    for r in &records {
        let module = Module::new(r);
        let mut why = String::new();
        let found = files.iter().find_map(|(dir, file)| {
            let (name, base) = (label(dir, file), problem(dir, file));
            let mut p = base.clone();
            let fits = module.fill(&name, &mut p).map_err(|e| e.why());
            match fits.and_then(|_| probe.run(&name, &p, 0, Some(r)).map(|_| ())) {
                Ok(()) => Some((name, base, p)),
                Err(e) => {
                    why = format!("{name}: {e}");
                    None
                }
            }
        });
        let Some((name, base, p)) = found else {
            let m = format!("no example for {}; the last one tried was {why}", r.label());
            return Err(ErrorObject::new(codes::PLAN_PROBLEM, m)
                .with_hint("`fem test --examples` tells why for each example"));
        };
        match plan.iter_mut().find(|x| x.0 == name) {
            Some(x) => x.2.push((r, p)),
            None => plan.push((name, base, vec![(r, p)])),
        }
    }
    let mut out = Vec::new();
    for (name, base, with) in &plan {
        for &k in &o.refine {
            let wrong = |e: String| {
                ErrorObject::new(
                    codes::PLAN_PROBLEM,
                    format!("{name} refined {k} times: {e}"),
                )
            };
            let mut add = |m: Measured| {
                on(&m);
                out.push(m);
            };
            add(b.run(name, base, k, None).map_err(wrong)?);
            for (r, p) in with {
                add(b.run(name, p, k, Some(r)).map_err(wrong)?);
            }
        }
    }
    Ok(out)
}

fn label(dir: &str, file: &str) -> String {
    format!("{dir}/{}", file.trim_end_matches(".toml"))
}

/// The results that belong together side by side.
pub fn table(all: &[Measured]) -> String {
    let mib = |b: u64| match b {
        0..1048576 => format!("{:.1} KiB", b as f64 / 1024.0),
        _ => format!("{:.1} MiB", b as f64 / 1048576.0),
    };
    let mut out = String::new();
    let mut rest = all;
    while let Some(first) = rest.first() {
        let same = |m: &&Measured| m.example == first.example && m.refine == first.refine;
        let n = rest.iter().take_while(same).count();
        let (set, more) = rest.split_at(n);
        rest = more;
        out += &format!(
            "{}, {} cells, {} unknowns (refined {} times)\n",
            first.example, first.cells, first.dofs, first.refine
        );
        let mut row = |label: &str, cells: Vec<String>| {
            let mut l = format!("  {label:<22}");
            for c in cells {
                l += &format!("{c:>32}");
            }
            out += l.trim_end();
            out.push('\n');
        };
        let name = |m: &Measured| match &m.tier {
            Some(t) => format!("{} {t}", m.module),
            None => m.module.clone(),
        };
        row("", set.iter().map(name).collect());
        let mut stages: Vec<&str> = Vec::new();
        for s in set.iter().flat_map(|m| &m.stages) {
            if !stages.contains(&s.stage.as_str()) {
                stages.push(&s.stage);
            }
        }
        for stage in stages {
            let cell = |m: &Measured| {
                let s = m.stages.iter().find(|s| s.stage == stage);
                s.map_or("-".into(), |s| {
                    format!("{:.4} s {:>12}", s.seconds, mib(s.peak))
                })
            };
            row(stage, set.iter().map(cell).collect());
        }
        let each = |f: &dyn Fn(&Measured) -> String| set.iter().map(f).collect::<Vec<_>>();
        row(
            "whole run",
            each(&|m| format!("{:.4} s {:>12}", m.wall_s, mib(m.peak))),
        );
        row(
            "module calls",
            each(&|m| format!("{} in {:.4} s", m.calls.0, m.calls.1)),
        );
        row(
            "  kernel around them",
            each(&|m| format!("{:.4} s", m.calls.2)),
        );
        let moved = |m: &Measured| mib(m.stages.iter().map(|s| s.moved).sum());
        row("  data moved", each(&moved));
        let held = |m: &Measured| m.calls.3.map_or("-".into(), mib);
        row("  peak of its process", each(&held));
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_are_sums_without_the_loops() {
        let n = |id: &str, stage: &str, s: f64, peak: u64| json!({"id": id, "stage": stage, "seconds": s, "peak": peak, "bytes_in": 1, "bytes_out": 2});
        let v = json!([
            n("1", "mesh", 1.0, 5),
            n("2", "solve", 9.0, 9),
            n("2.1", "solve", 2.0, 7),
            n("2.2", "solve", 3.0, 6)
        ]);
        let s = stages(&v);
        assert_eq!(s.len(), 2);
        assert_eq!((s[1].seconds, s[1].peak, s[1].moved), (5.0, 7, 6));
    }

    #[test]
    fn examples_by_name() {
        assert_eq!(
            candidates(Some("E6/bdf2")).unwrap(),
            [("E06_heat", "bdf2.toml")]
        );
        assert_eq!(
            candidates(Some("E06")).unwrap(),
            [("E06_heat", "problem.toml")]
        );
        assert!(candidates(Some("E99")).is_err());
        assert_eq!(candidates(None).unwrap()[0].1, "problem.toml");
    }
}

//! `fem test --examples` (D-050, D-104): the standard examples with the
//! module in the slot it fills. Each example checks its own answer
//! (`[expect]`), so a run that ends well has found it.

use std::path::Path;
use std::process::Command;

use fem_host::{ModuleRecord, Origin, registry};
use fem_ids::{Category, category_of, codes};
use fem_schema::hook::OUTPUT_INTERPOLATE;
use fem_schema::{ErrorObject, check_value};
use serde_json::{Map, Value as Json};
use toml::{Table, Value};

use crate::problems::{at, spaces, to_toml};

macro_rules! examples {
    ($($folder:literal: $($file:literal)*;)*) => {
        /// The files of `examples/`: folder, name and content.
        pub(crate) const FILES: &[(&str, &str, &str)] = &[$($(
            ($folder, $file, include_str!(concat!("../../../examples/", $folder, "/", $file))),
        )*)*];
    };
}

examples! {
    "E01_poisson": "p1_quad.toml" "p2_quad.toml" "p2_tri.toml" "problem.toml";
    "E02_poisson_3d": "p2_tet.toml" "problem.toml";
    "E03_cooks_membrane": "cook.geo" "cook.msh" "nearly_incompressible.toml" "problem.toml";
    "E04_stokes": "problem.toml";
    "E06_heat": "bdf2.toml" "problem.toml";
    "E07_elastic_wave": "central_difference.toml" "central_difference_rate.toml" "problem.toml";
    "E08_advection_diffusion": "dg.toml" "dg_rate.toml" "problem.toml" "supg_rate.toml";
    "E09_nonlinear_diffusion": "p1.toml" "problem.toml";
    "E10_neo_hookean": "problem.toml";
    "E11_thermoelasticity": "problem.toml";
    "E13_laplace_eigenvalues": "p1_tri.toml" "problem.toml";
    "E14_dg_poisson": "p2.toml" "problem.toml";
    "E15_adaptive_l_shape": "p1_tri.toml" "p2_quad.toml" "problem.toml" "quad.msh" "tri.msh" "uniform.toml";
    "E16_sphere": "p2.toml" "problem.toml" "sphere.msh" "sphere_p2.msh";
}

/// The names of the standard examples: `E01_poisson`, ...
pub fn names() -> Vec<&'static str> {
    let mut all: Vec<&str> = FILES.iter().map(|f| f.0).collect();
    all.dedup();
    all
}

/// The files of an example given by its name or its number (`E03`, `E3`), as
/// (name, text).
pub fn files(example: &str) -> Option<(&'static str, Vec<(&'static str, &'static str)>)> {
    let all = names();
    let same = |n: &&&str| {
        let number = |t: &str| -> Option<u32> {
            let start = t.split('_').next().unwrap_or(t);
            start.strip_prefix(['E', 'e'])?.parse().ok()
        };
        let whole = example.contains('_');
        n.eq_ignore_ascii_case(example)
            || !whole && number(example).is_some_and(|k| number(n) == Some(k))
    };
    let name = *all.iter().find(same)?;
    let own = FILES.iter().filter(|f| f.0 == name);
    Some((name, own.map(|f| (f.1, f.2)).collect()))
}

/// How an example went.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Every check of the example held.
    Pass,
    /// A check did not hold, or the run failed: what it said.
    Fail(String),
    /// The module has no place in the example: why.
    Skip(String),
}

impl Verdict {
    /// `pass`, `fail` or `skip`.
    pub fn name(&self) -> &'static str {
        match self {
            Verdict::Pass => "pass",
            Verdict::Fail(_) => "fail",
            Verdict::Skip(_) => "skip",
        }
    }
}

/// One problem file of the examples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Example {
    /// `E01_poisson/p2_tri`.
    pub name: String,
    /// How it went.
    pub verdict: Verdict,
}

/// Puts `b` over `a`, table by table, as `include` does.
fn merge(a: &mut Table, b: Table) {
    for (k, v) in b {
        match (a.get_mut(&k), v) {
            (Some(Value::Table(a)), Value::Table(b)) => merge(a, b),
            (_, v) => {
                a.insert(k, v);
            }
        }
    }
}

/// A problem file with its includes in it.
pub(crate) fn problem(folder: &str, file: &str) -> Table {
    let of = |f: &&(&str, &str, &str)| f.0 == folder && f.1 == file;
    let text = FILES.iter().find(of).expect("a file of the examples").2;
    let mut own: Table = toml::from_str(text).expect("an example is valid TOML");
    let includes = own.remove("include");
    let mut all = Table::new();
    for i in includes.iter().filter_map(Value::as_array).flatten() {
        merge(&mut all, problem(folder, i.as_str().unwrap_or_default()));
    }
    merge(&mut all, own);
    all
}

/// What fills the slots.
pub(crate) struct Module<'a> {
    m: &'a ModuleRecord,
    /// `id@=version`.
    reference: String,
    /// The id without the version.
    id: &'a str,
}

impl<'a> Module<'a> {
    pub(crate) fn new(m: &'a ModuleRecord) -> Module<'a> {
        Module {
            reference: format!("{}@={}", m.id, m.version),
            id: m.id.as_str(),
            m,
        }
    }

    /// Its slot: of the params that stood there, those it knows, and those it
    /// cannot do without from the first case of its manifest.
    fn slot(&self, old: Option<&Value>) -> Table {
        let own = &self.m.manifest.parameters;
        let known = own.get("properties");
        let known = known.and_then(Json::as_object);
        let old = old.and_then(|o| o.get("params")).and_then(Value::as_table);
        let mut params = old.cloned().unwrap_or_default();
        params.retain(|k, _| known.is_some_and(|p| p.contains_key(k)));
        let needed = own.get("required");
        for k in needed.and_then(Json::as_array).into_iter().flatten() {
            let k = k.as_str().unwrap_or_default();
            let given = self.params().and_then(|p| p.get(k)).and_then(to_toml);
            if let (false, Some(v)) = (params.contains_key(k), given) {
                params.insert(k.into(), v);
            }
        }
        let mut t = Table::new();
        t.insert("use".into(), self.reference.clone().into());
        if !params.is_empty() {
            t.insert("params".into(), params.into());
        }
        t
    }

    fn params(&self) -> Option<&Map<String, Json>> {
        let c = self.m.manifest.conformance.as_ref()?;
        Some(&c.cases.iter().find(|c| c.problem.is_none())?.params)
    }

    fn can(&self, capability: &str) -> bool {
        self.m.capability(capability).and_then(Json::as_bool) == Some(true)
    }

    /// Whether a mesh transform refines what it gets.
    fn refines(&self) -> bool {
        let kinds = self.m.capability("kinds").and_then(Json::as_array);
        kinds.is_none_or(|k| k.iter().any(|k| k == "refine"))
    }

    fn is(&self, entry: &Value) -> bool {
        let used = entry.get("use").and_then(Value::as_str);
        used.and_then(|u| u.split('@').next()) == Some(self.id)
    }

    /// Whether a mesher knows the geometry, by the schema in its manifest.
    fn takes(&self, geometry: Option<&Value>) -> Result<(), String> {
        let schema = &self.m.manifest.geometry;
        if schema.is_empty() {
            return Ok(());
        }
        let given = geometry.map_or(Ok(Json::Object(Map::new())), serde_json::to_value);
        let given = given.map_err(|e| e.to_string())?;
        let wrong = check_value(&Json::Object(schema.clone()), &given, "geometry")?;
        match wrong.first() {
            Some(w) => Err(format!("it does not make this geometry: {}", w.message)),
            None => Ok(()),
        }
    }

    /// Fills the slots of the problem; the error says why it has none.
    pub(crate) fn fill(&self, name: &str, p: &mut Table) -> Result<(), String> {
        let ty = self.m.module_type();
        let conformance = self.m.manifest.conformance.iter();
        let folder = name.split('/').next().unwrap_or(name);
        for (k, why) in conformance.flat_map(|c| &c.not_for) {
            if k.as_str() == name || k.as_str() == folder {
                return Err(why.to_string());
            }
        }
        let none = |what: &str| Err(format!("it has no {what}"));
        match ty.as_str() {
            "mesher" => {
                self.takes(p.get("geometry"))?;
                let s = self.slot(p.get("mesher"));
                p.insert(ty, s.into());
            }
            "element" | "quadrature" | "function_space" => {
                let own = self.m.capability("continuity").and_then(Json::as_str);
                let own = own.unwrap_or("H1");
                for s in spaces(p) {
                    // Only the discontinuous examples name an element.
                    let has = if s.contains_key("element") {
                        "L2"
                    } else {
                        "H1"
                    };
                    if ty == "element" && own != has {
                        return Err(format!("its spaces are {has}, the element is {own}"));
                    }
                    s.insert(ty.clone(), self.reference.clone().into());
                }
            }
            "linalg" => {
                let ops = self.m.capability("ops").and_then(Json::as_array);
                let solves = ops.is_none_or(|o| o.iter().any(|x| x == "solve"));
                let role = if solves { "default" } else { "eigen" };
                let all = at(p, &["linalg"]);
                let Some(old) = all.get(role) else {
                    return none("eigenproblem");
                };
                let s = self.slot(Some(old));
                all.insert(role.into(), s.into());
            }
            "time_integrator" => {
                let Some(old) = p.get(&ty) else {
                    return none("time steps");
                };
                let own = self.is(old);
                let s = self.slot(Some(old));
                p.insert(ty, s.into());
                if !own {
                    self.expect_order(p);
                }
            }
            // One more in the list, unless it is there already.
            "form_transform" | "mesh_transform" | "postprocessor" | "writer" => {
                if ty == "form_transform"
                    && self.m.capability("preserves").and_then(Json::as_str) != Some("exact")
                {
                    return Err("the module changes the equation".into());
                }
                if ty == "postprocessor" && !p.contains_key(&ty) {
                    return none("postprocessor");
                }
                let there = p.get(&ty).and_then(Value::as_array);
                let there = there.is_some_and(|l| l.iter().any(|e| self.is(e)));
                if ty == "mesh_transform" && !there && self.refines() {
                    fewer_levels(p);
                }
                let list = p.entry(ty).or_insert_with(|| Value::Array(vec![]));
                let Some(list) = list.as_array_mut() else {
                    return none("list for it");
                };
                match list.iter_mut().find(|e| self.is(e)) {
                    Some(e) => {
                        let s = self.slot(Some(e));
                        if let Some(e) = e.as_table_mut() {
                            e.extend(s);
                        }
                    }
                    None => list.push(self.slot(None).into()),
                }
            }
            // Outputs that fall between the steps, for it to make.
            "provider" if self.m.hook(OUTPUT_INTERPOLATE).is_some() => {
                let dt = p.get("time").and_then(|t| t.get("dt0"));
                let Some(dt) = dt.and_then(Value::as_float) else {
                    return none("time steps");
                };
                let mut times = Table::new();
                times.insert("every".into(), (2.7 * dt).into());
                let output = at(p, &["output"]);
                output.insert("times".into(), times.into());
                output.insert("off_grid".into(), "interpolate".into());
                // Without this it steps onto the times of the outputs.
                let by = p.get("time_integrator").and_then(|t| t.get("use"));
                let by = by.and_then(Value::as_str);
                if by.is_some_and(|u| u.starts_with("fem.ref.bdf")) {
                    let params = at(p, &["time_integrator", "params"]);
                    params.insert("output".into(), "grid".into());
                }
                let s = self.slot(None);
                at(p, &["hooks", "output"]).insert("interpolate".into(), s.into());
            }
            "form_compiler" => {
                p.insert(ty, self.slot(None).into());
            }
            _ => return Err(format!("no standard example has a {ty}")),
        }
        Ok(())
    }

    /// A measured order in time is that of the scheme, not of the example's
    /// own one; a scheme that chooses its steps has none to measure.
    fn expect_order(&self, p: &mut Table) {
        let vary = p.get("expect").and_then(|e| e.get("convergence"));
        let vary = vary.and_then(|c| c.get("vary")).and_then(Value::as_str);
        if !vary.is_some_and(|v| v.starts_with("time.")) {
            return;
        }
        let cases = self.m.manifest.conformance.iter().flat_map(|c| &c.cases);
        let order = cases.filter_map(|c| c.order).next();
        match order.filter(|_| !self.can("adaptive_dt")) {
            Some(o) => {
                at(p, &["expect", "convergence", "rate"]).insert("value".into(), o.into());
            }
            None => {
                let e = at(p, &["expect"]);
                e.remove("convergence");
                let mut near = Table::new();
                near.insert("value".into(), 0.0.into());
                near.insert("atol".into(), 1e-2.into());
                e.insert("error.l2".into(), near.into());
            }
        }
    }
}

/// A mesh transform may refine every level of a study; one level less keeps
/// the finest mesh as it was.
fn fewer_levels(p: &mut Table) {
    let c = p.get_mut("expect").and_then(|e| e.get_mut("convergence"));
    let Some(c) = c.and_then(Value::as_table_mut) else {
        return;
    };
    let mesh = c.get("vary").and_then(Value::as_str) == Some("mesh.refine");
    if let (true, Some(n)) = (mesh, c.get("levels").and_then(Value::as_integer)) {
        c.insert("levels".into(), (n - 1).max(2).into());
    }
}

/// The error lines of `fem run --log json`: the code of the first cause, and
/// what the console would say.
fn errors(stderr: &[u8]) -> Vec<(String, String)> {
    let text = String::from_utf8_lossy(stderr);
    let lines = text.lines().filter_map(|l| serde_json::from_str(l).ok());
    lines
        .filter(|l: &Json| l["severity"] == "error")
        .filter_map(|e| {
            let code = e["code"].as_str()?;
            let message = e["message"].as_str().unwrap_or_default();
            Some((
                e["cause"].as_str().unwrap_or(code).to_string(),
                format!("{code}: {message}"),
            ))
        })
        .collect()
}

/// Whether the plan or the module says that the two do not fit, and not that
/// one of them does not work.
fn does_not_fit(planned: bool, errors: &[(String, String)]) -> bool {
    let broken = ["host.", "transport.", "registry.", "schema.", "module."];
    let fits = |code: &str| {
        code == codes::PLAN_MODULE_MISSING.0 || broken.iter().any(|b| code.starts_with(b))
    };
    !errors.is_empty()
        && errors.iter().all(|(code, _)| {
            category_of(code) == Some(Category::Unsupported)
                || code == codes::MESHER_GEOMETRY_INVALID.0
                || (!planned && !fits(code))
        })
}

fn run_one(fem: &Path, dir: &Path, modules: Option<&Path>, file: &str) -> Result<Verdict, String> {
    let mut c = Command::new(fem);
    c.current_dir(dir);
    c.args(["run", file, "--dev", "--log", "json"]);
    if let Some(m) = modules {
        c.arg("--module-dir").arg(m);
    }
    let o = c.output().map_err(|e| format!("{}: {e}", fem.display()))?;
    let errors = errors(&o.stderr);
    let mut said: Vec<String> = errors.iter().map(|(_, m)| m.clone()).collect();
    if !o.status.success() && does_not_fit(o.status.code() != Some(1), &errors) {
        return Ok(Verdict::Skip(said.swap_remove(0)));
    }
    let last = String::from_utf8_lossy(&o.stdout);
    let last = last
        .lines()
        .last()
        .and_then(|l| serde_json::from_str(l).ok());
    let last: Json = last.unwrap_or_default();
    let checks = last["expect"].as_array().map_or(0, Vec::len);
    if o.status.success() && checks > 0 {
        return Ok(Verdict::Pass);
    }
    if checks == 0 && o.status.success() {
        said.push("the example checked nothing".into());
    }
    for r in last["expect"].as_array().into_iter().flatten() {
        if r["passed"] == false {
            said.push(format!("[expect] {r}"));
        }
    }
    if said.is_empty() {
        said.push(format!(
            "{}\n{}",
            o.status,
            String::from_utf8_lossy(&o.stderr)
        ));
    }
    Ok(Verdict::Fail(said.join("\n")))
}

/// Runs every standard example that the module in `folder` can take part in,
/// each in a process `fem run` of its own; `on` hears of each one.
pub fn run(
    folder: &Path,
    fem: &Path,
    on: &mut dyn FnMut(&Example),
) -> Result<Vec<Example>, ErrorObject> {
    let io = |e: std::io::Error| ErrorObject::new(codes::PXF_IO, format!("examples: {e}"));
    let folder = std::fs::canonicalize(folder).map_err(io)?;
    // Modules named fem.* are the kernel's own, which finds them itself.
    let own = |r: &ModuleRecord| r.id.as_str().starts_with("fem.");
    let m = registry::load_module(&folder, Origin::Builtin)?;
    let module = Module::new(&m);
    let work = tempfile::tempdir().map_err(io)?;
    let modules = work.path().join("modules-under-test");
    std::fs::create_dir(&modules).map_err(io)?;
    std::os::unix::fs::symlink(&folder, modules.join(m.id.as_str())).map_err(io)?;
    let modules = (!own(&m)).then_some(modules);
    let mut all = Vec::new();
    for (dir, file, _) in FILES.iter().filter(|f| f.1.ends_with(".toml")) {
        let mut p = problem(dir, file);
        let name = format!("{dir}/{}", file.trim_end_matches(".toml"));
        let verdict = match module.fill(&name, &mut p) {
            Err(why) => Verdict::Skip(why),
            Ok(()) => {
                let here = tempfile::tempdir_in(work.path()).map_err(io)?;
                for (_, name, text) in FILES.iter().filter(|f| f.0 == *dir) {
                    std::fs::write(here.path().join(name), text).map_err(io)?;
                }
                let text = toml::to_string(&p)
                    .map_err(|e| ErrorObject::new(codes::SCHEMA_INVALID, e.to_string()))?;
                std::fs::write(here.path().join(file), text).map_err(io)?;
                run_one(fem, here.path(), modules.as_deref(), file)
                    .map_err(|m| ErrorObject::new(codes::PXF_IO, m))?
            }
        };
        let e = Example { name, verdict };
        on(&e);
        all.push(e);
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_file_of_the_examples_is_here() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        let mut n = 0;
        for d in std::fs::read_dir(root).unwrap().map(|d| d.unwrap()) {
            if !d.file_type().unwrap().is_dir() {
                continue;
            }
            let dir = d.file_name().into_string().unwrap();
            for f in std::fs::read_dir(d.path()).unwrap().map(|f| f.unwrap()) {
                let name = f.file_name().into_string().unwrap();
                if !f.file_type().unwrap().is_file()
                    || name == "README.md"
                    || name == "modules.lock"
                {
                    continue;
                }
                n += 1;
                let here = FILES.iter().any(|x| x.0 == dir && x.1 == name);
                assert!(here, "{dir}/{name} is not in examples.rs");
            }
        }
        assert_eq!(n, FILES.len());
    }

    #[test]
    fn includes_are_merged() {
        let p = problem("E06_heat", "bdf2.toml");
        let t = &p["time_integrator"];
        assert_eq!(t["use"].as_str(), Some("fem.ref.bdf@^1"));
        assert_eq!(t["params"]["order"].as_integer(), Some(2));
        let rate = &p["expect"]["convergence"]["rate"];
        assert_eq!(rate["value"].as_float(), Some(2.0));
        assert_eq!(rate["tol"].as_float(), Some(0.1));
    }
}

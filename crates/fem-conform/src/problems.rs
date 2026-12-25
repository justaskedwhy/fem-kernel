//! Problem files for the tests: the solutions of the fixture pack around
//! the module under test, and the slot each module type fills.

use serde_json::{Map, Value as Json};
use toml::{Table, Value};

use crate::native::{INTEGRATOR, MESHER, SOLVER};

/// JSON params as TOML; `null` has no TOML form and is left out.
pub fn to_toml(v: &Json) -> Option<Value> {
    Some(match v {
        Json::Null => return None,
        Json::Bool(b) => (*b).into(),
        Json::Number(n) => match n.as_i64() {
            Some(i) => i.into(),
            None => n.as_f64()?.into(),
        },
        Json::String(s) => s.clone().into(),
        Json::Array(a) => a.iter().filter_map(to_toml).collect::<Vec<_>>().into(),
        Json::Object(o) => table(o).into(),
    })
}

fn table(o: &Map<String, Json>) -> Table {
    let v = o.iter();
    v.filter_map(|(k, v)| Some((k.clone(), to_toml(v)?)))
        .collect()
}

/// `{ use = module, params = params }`. A module of this program needs no
/// version range.
pub fn slot(module: &str, params: &Map<String, Json>) -> Table {
    let mut t = Table::new();
    let range = if module.contains('@') { "" } else { "@*" };
    t.insert("use".into(), format!("{module}{range}").into());
    if !params.is_empty() {
        t.insert("params".into(), table(params).into());
    }
    t
}

/// The table `path` of a problem, made when missing.
pub fn at<'a>(p: &'a mut Table, path: &[&str]) -> &'a mut Table {
    path.iter().fold(p, |t, k| {
        let v = t.entry(k.to_string());
        let v = v.or_insert_with(|| Table::new().into());
        if !v.is_table() {
            *v = Table::new().into();
        }
        v.as_table_mut().expect("just made")
    })
}

/// A solution of the pack on `n` cells per side with elements of `degree`,
/// all its slots filled with modules of this program.
pub fn solution(name: &str, cell: &str, n: usize, degree: usize) -> Table {
    let s = fem_fixtures::solution(name).expect("a solution of the pack");
    around(s.problem(), cell, n, degree)
}

/// A form of the pack in the same way, for its matrices.
pub fn form(f: &fem_fixtures::Form, cell: &str, n: usize, degree: usize) -> Table {
    let dim = if ["tet", "hex"].contains(&cell) { 3 } else { 2 };
    around(f.problem(dim), cell, n, degree)
}

fn around(mut p: Table, cell: &str, n: usize, degree: usize) -> Table {
    mesh(&mut p, cell, n, false);
    at(&mut p, &["fields", "u", "space"]).insert("degree".into(), (degree as i64).into());
    at(&mut p, &["linalg"]).insert("default".into(), slot(SOLVER, &Map::new()).into());
    if let Some(end) = p.get("time").and_then(|t| t.get("end")?.as_float()) {
        p.insert(
            "time_integrator".into(),
            slot(INTEGRATOR, &Map::new()).into(),
        );
        at(&mut p, &["time"]).insert("dt0".into(), (end / 8.0).into());
    }
    p
}

/// Meshes the problem with `n` cells of type `cell` per side.
pub fn mesh(p: &mut Table, cell: &str, n: usize, distorted: bool) {
    let mut m = Map::new();
    m.insert("cell".into(), cell.into());
    m.insert("cells".into(), n.into());
    m.insert("distorted".into(), distorted.into());
    p.insert("mesher".into(), slot(MESHER, &m).into());
}

/// Meshes the problem with a mesh of the pack in orientation `turn`.
pub fn fixture(p: &mut Table, name: &str, turn: usize) {
    let mut m = Map::new();
    m.insert("mesh".into(), name.into());
    m.insert("turn".into(), turn.into());
    p.insert("mesher".into(), slot(MESHER, &m).into());
}

/// Lets the run report `quantity`, whatever its value.
pub fn ask(p: &mut Table, quantity: &str) {
    let e = at(p, &["expect"]);
    e.retain(|k, _| k == "exact");
    let mut any = Table::new();
    any.insert("value".into(), 0.0.into());
    any.insert("atol".into(), 1e300.into());
    e.insert(quantity.into(), any.into());
}

/// Every space of the unknowns, mixed parts included.
pub fn spaces(p: &mut Table) -> Vec<&mut Table> {
    let fields = p.get_mut("fields").and_then(Value::as_table_mut);
    let mut out = Vec::new();
    for f in fields.into_iter().flat_map(|t| t.iter_mut()) {
        let Some(s) = f.1.get_mut("space").and_then(Value::as_table_mut) else {
            continue;
        };
        if s.contains_key("mixed") {
            let parts = s.get_mut("mixed").and_then(Value::as_array_mut);
            let parts = parts.into_iter().flatten();
            out.extend(parts.filter_map(Value::as_table_mut));
        } else {
            out.push(s);
        }
    }
    out
}

/// Puts `module` into the slot (or slots) its type fills. `op` tells the
/// two roles of a linalg module apart. False when the problem has no such
/// slot and none can be added to it.
pub fn fill(p: &mut Table, ty: &str, module: &str, params: &Map<String, Json>, op: &str) -> bool {
    let s = slot(module, params);
    match ty {
        "mesher" | "form_compiler" | "monolithic" => {
            let mut s = s;
            // The stages it replaces stay as the problem names them.
            let old = p.get(ty).and_then(|m| m.get("replaces")).cloned();
            if let Some(r) = old {
                s.insert("replaces".into(), r);
            }
            p.insert(ty.into(), s.into());
        }
        "time_integrator" => {
            if !p.contains_key("time") {
                return false;
            }
            p.insert(ty.into(), s.into());
        }
        "mesh_transform" | "form_transform" | "postprocessor" | "writer" => {
            let list = p.entry(ty.to_string());
            let list = list.or_insert_with(|| Value::Array(vec![]));
            if let Some(a) = list.as_array_mut() {
                // Its own entry of the problem, else one more.
                let id = |s: &str| s.split('@').next().map(str::to_string);
                let used = |e: &Value| e.get("use").and_then(Value::as_str).and_then(id);
                a.retain(|e| used(e) != id(module));
                a.push(s.into());
            }
        }
        "element" | "quadrature" | "function_space" => {
            let all = spaces(p);
            if all.is_empty() {
                return false;
            }
            for t in all {
                t.insert(ty.into(), module.into());
            }
        }
        "formulation" => {
            let e = at(p, &["equations"]);
            *e = s;
        }
        "bc" => {
            let all = p.get_mut("bc").and_then(Value::as_array_mut);
            let Some(all) = all.filter(|a| !a.is_empty()) else {
                return false;
            };
            for b in all.iter_mut().filter_map(Value::as_table_mut) {
                b.remove("value");
                b.extend(s.clone());
            }
        }
        "linalg" => {
            let name = if op == "eigen" { "eigen" } else { "default" };
            if (op == "eigen") != p.contains_key("eigen") {
                return false;
            }
            at(p, &["linalg"]).insert(name.into(), s.into());
        }
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_slot_can_be_filled() {
        for (ty, _) in fem_schema::iface::SOURCES {
            let mut p = solution("heat_2d", "tri", 2, 1);
            assert!(fill(&mut p, ty, "a.b@1.0.0", &Map::new(), "solve"), "{ty}");
            let text = toml::to_string(&p).unwrap();
            assert!(text.contains("a.b"), "{ty}: {text}");
            fem_schema::from_toml::<fem_schema::ProblemFile>(&text)
                .unwrap_or_else(|e| panic!("{ty}: {e}\n{text}"));
        }
    }
}

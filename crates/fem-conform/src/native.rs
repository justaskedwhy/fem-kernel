//! Modules that are part of this program: a mesher that gives the meshes of
//! the fixture pack and a direct solver. The test problems use them for the
//! slots around the module under test, so that no other module takes part
//! in its result.

use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use fem_assembly::{CsrMatrix, vector_from_pxf};
use fem_fixtures::build::{Raw, cube, square};
use fem_host::plugs::vector;
use fem_host::{
    Callbacks, GivenModule, KERNEL_API, ModuleHandle, ModuleRecord, Origin, Request, Response, Tier,
};
use fem_ids::{Hash256, ModuleId, codes};
use fem_pxf::PxfObject;
use fem_schema::{ErrorObject, Manifest};
use fem_shm::Allocator;
use fem_units::Unit;
use serde_json::{Map, Value, json};

type Res<T> = Result<T, ErrorObject>;

/// Id of the mesher.
pub const MESHER: &str = "fem.conform.mesher";
/// Id of the solver.
pub const SOLVER: &str = "fem.conform.solver";

/// Id of the time integrator. It never steps: it stands in the slot of
/// problems that are only assembled.
pub const INTEGRATOR: &str = "fem.conform.integrator";

const INTEGRATOR_MANIFEST: &str = r#"manifest_version = 1
[module]
id = "fem.conform.integrator"
version = "1.0.0"
type = "time_integrator"
license = "Apache-2.0"
[interface]
implements = ["time_integrator/1"]
[[entry.driver]]
tier = "T2"
library = "none"
[capabilities]
accepts = { max_order = 2, densities = true, nonlinear_force = true, time_varying_constraints = true }
"#;

const MESHER_MANIFEST: &str = r#"manifest_version = 1
[module]
id = "fem.conform.mesher"
version = "1.0.0"
type = "mesher"
license = "Apache-2.0"
[interface]
implements = ["mesher/1"]
[[entry.driver]]
tier = "T2"
library = "none"
[capabilities]
dims = [1, 2, 3]
cell_types = ["line", "tri", "quad", "tet", "hex", "wedge", "pyramid", "poly"]
max_order = 2
"#;

const SOLVER_MANIFEST: &str = r#"manifest_version = 1
[module]
id = "fem.conform.solver"
version = "1.0.0"
type = "linalg"
license = "Apache-2.0"
[interface]
implements = ["linalg/1"]
[[entry.driver]]
tier = "T2"
library = "none"
[capabilities]
ops = ["solve"]
matrix_kinds = ["general", "symmetric", "spd"]
reuses_setup = true
"#;

/// The modules, for `HostConfig::given`.
pub fn modules(alloc: &Arc<Allocator>) -> Vec<GivenModule> {
    [MESHER_MANIFEST, SOLVER_MANIFEST, INTEGRATOR_MANIFEST]
        .into_iter()
        .map(|text| {
            let manifest: Manifest = fem_schema::from_toml(text).expect("a manifest of this file");
            let id = ModuleId::new(manifest.module.id.as_str());
            let run = match manifest.module.id.as_str() {
                MESHER => generate as Operation,
                SOLVER => solve,
                _ => halve,
            };
            let hash = Hash256(*blake3::hash(text.as_bytes()).as_bytes());
            let record = ModuleRecord {
                id: id.clone(),
                version: semver::Version::new(1, 0, 0),
                license: "Apache-2.0".into(),
                manifest,
                root: ".".into(),
                hash,
                run_hash: hash,
                built: Vec::new(),
                stale_build: false,
                manifest_hash: hash,
                origin: Origin::Builtin,
            };
            let alloc = alloc.clone();
            GivenModule {
                record,
                open: Some(Arc::new(move || {
                    Box::new(Native {
                        id: id.clone(),
                        alloc: alloc.clone(),
                        run,
                        params: Mutex::default(),
                        factors: Mutex::default(),
                    })
                })),
            }
        })
        .collect()
}

type Operation = fn(&Native, &Request<'_>, &str) -> Res<Response>;

struct Native {
    id: ModuleId,
    alloc: Arc<Allocator>,
    run: Operation,
    params: Mutex<Map<String, Value>>,
    factors: Mutex<Option<Lu>>,
}

impl std::fmt::Debug for Native {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Native({})", self.id)
    }
}

impl ModuleHandle for Native {
    fn tier(&self) -> Tier {
        Tier::T2
    }

    fn request(&self, req: Request<'_>, _: &mut dyn Callbacks) -> Res<Response> {
        match req.method {
            "initialize" => Ok(Response {
                result: json!({"module": self.id.as_str(), "version": "1.0.0", "kernel_api": KERNEL_API}),
                outputs: vec![],
            }),
            "configure" => {
                *self.params.lock().unwrap_or_else(|e| e.into_inner()) = req.params;
                Ok(Response::default())
            }
            "run" => {
                let op = req.params.get("operation").and_then(Value::as_str);
                let op = op.unwrap_or_default().to_string();
                (self.run)(self, &req, &op)
            }
            _ => Ok(Response::default()),
        }
    }

    fn shutdown(&self, _: Duration) {}

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn pxf(e: fem_pxf::PxfError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

/// The mesh that `[mesher] params` or a case of a suite names: `mesh` (one
/// of the pack, in orientation `turn`), or `cells` of type `cell` along each
/// side of the unit square or cube, `distorted` if asked.
pub fn mesh_of(p: &Map<String, Value>, alloc: &Allocator) -> Res<Raw> {
    let number = |k: &str| p.get(k).and_then(Value::as_u64).map(|n| n as usize);
    let bad = |m: String| ErrorObject::new(codes::MESHER_GEOMETRY_INVALID, m);
    let mut raw = if let Some(name) = p.get("mesh").and_then(Value::as_str) {
        let info = fem_fixtures::mesh(name).ok_or_else(|| bad(format!("no fixture {name}")))?;
        info.raw(alloc).map_err(pxf)?
    } else {
        let cell = p.get("cell").and_then(Value::as_str).unwrap_or("tri");
        let n = number("cells").unwrap_or(2);
        let distorted = p.get("distorted") == Some(&Value::Bool(true));
        match cell {
            "tri" | "quad" => square(cell, n, distorted),
            "tet" | "hex" => cube(cell, n, distorted),
            _ => return Err(bad(format!("no fixture of {cell} cells"))),
        }
    };
    if let Some(k) = number("turn") {
        raw = raw.oriented(k);
    }
    Ok(raw)
}

fn generate(m: &Native, _: &Request<'_>, _: &str) -> Res<Response> {
    let params = m.params.lock().unwrap_or_else(|e| e.into_inner());
    let raw = mesh_of(&params, &m.alloc)?;
    Ok(Response {
        result: json!({}),
        outputs: vec![("mesh".into(), raw.object(&m.alloc).map_err(pxf)?)],
    })
}

/// Halves the state in every step: for tests that need a course of states
/// but not a right one.
fn halve(m: &Native, r: &Request<'_>, op: &str) -> Res<Response> {
    if op != "step" {
        return Ok(Response::default());
    }
    let n = |k: &str| r.params.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let dt = n("dt").min(n("t_next_output") - n("t"));
    let mut outputs = Vec::new();
    for (port, o) in r.inputs {
        let v = fem_assembly::vector_from_pxf(o);
        let mut v = v.map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        v.iter_mut().for_each(|v| *v *= 0.5);
        let a = o.array("values").map_err(pxf)?;
        let new =
            fem_assembly::vector_to_pxf(&m.alloc, &v, a.unit().unwrap_or(Unit::ONE), json!({}));
        let new = new.map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        outputs.push((port.replace("state", "state_new"), new));
    }
    Ok(Response {
        result: json!({"result": {"status": "accepted", "dt_taken": dt, "dt_next": n("dt")}}),
        outputs,
    })
}

/// LU factors with partial pivoting, stored as a band.
struct Lu {
    n: usize,
    /// Entries of row i in columns i - below .. i + above.
    rows: Vec<Vec<f64>>,
    below: usize,
    pivots: Vec<usize>,
}

impl Lu {
    fn new(a: &CsrMatrix) -> Res<Lu> {
        let p = &a.pattern;
        let n = p.rows;
        let (mut below, mut above) = (0, 0);
        let mut largest = 0.0f64;
        for i in 0..n {
            for k in p.indptr[i] as usize..p.indptr[i + 1] as usize {
                let j = p.indices[k] as usize;
                below = below.max(i.saturating_sub(j));
                above = above.max(j.saturating_sub(i));
                largest = largest.max(a.data[k].abs());
            }
        }
        // Row exchanges widen the upper part by the lower one.
        let width = 2 * below + above + 1;
        let mut rows = vec![vec![0.0; width]; n];
        for (i, row) in rows.iter_mut().enumerate() {
            for k in p.indptr[i] as usize..p.indptr[i + 1] as usize {
                row[p.indices[k] as usize + below - i] += a.data[k];
            }
        }
        let mut pivots = Vec::with_capacity(n);
        for c in 0..n {
            let last = (c + below).min(n - 1);
            let at = |rows: &Vec<Vec<f64>>, i: usize| rows[i][c + below - i];
            let best = (c..=last)
                .max_by(|&i, &j| at(&rows, i).abs().total_cmp(&at(&rows, j).abs()))
                .unwrap_or(c);
            if at(&rows, best).abs() <= 1e-13 * largest {
                return Err(ErrorObject::new(
                    codes::LINALG_SINGULAR,
                    "the matrix is singular",
                ));
            }
            pivots.push(best);
            let end = (c + below + above).min(n - 1);
            if best != c {
                for j in c..=end {
                    let x = rows[c][j + below - c];
                    rows[c][j + below - c] = rows[best][j + below - best];
                    rows[best][j + below - best] = x;
                }
            }
            for i in c + 1..=last {
                let f = at(&rows, i) / at(&rows, c);
                rows[i][c + below - i] = f;
                if f != 0.0 {
                    let (up, down) = rows.split_at_mut(i);
                    for j in c + 1..=end {
                        down[0][j + below - i] -= f * up[c][j + below - c];
                    }
                }
            }
        }
        Ok(Lu {
            n,
            rows,
            below,
            pivots,
        })
    }

    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let (n, below) = (self.n, self.below);
        let mut x = b.to_vec();
        for c in 0..n {
            x.swap(c, self.pivots[c]);
            for i in c + 1..=(c + below).min(n - 1) {
                x[i] -= self.rows[i][c + below - i] * x[c];
            }
        }
        for i in (0..n).rev() {
            let row = &self.rows[i];
            for j in i + 1..(i + row.len() - below).min(n) {
                x[i] -= row[j + below - i] * x[j];
            }
            x[i] /= row[below];
        }
        x
    }
}

/// Solves `a x = b`; an error when `a` is singular.
pub fn direct(a: &CsrMatrix, b: &[f64]) -> Res<Vec<f64>> {
    Ok(Lu::new(a)?.solve(b))
}

fn solve(m: &Native, req: &Request<'_>, op: &str) -> Res<Response> {
    let input = |port: &str| {
        let o = req.inputs.iter().find(|(p, _)| p == port).map(|(_, o)| o);
        o.ok_or_else(|| ErrorObject::new(codes::HOST_PORT_TYPE, format!("no input {port}")))
    };
    let asm = |e: fem_assembly::AssemblyError| ErrorObject::new(e.code(), e.to_string());
    let mut factors = m.factors.lock().unwrap_or_else(|e| e.into_inner());
    if op == "setup" {
        *factors = Some(Lu::new(
            &CsrMatrix::from_pxf(input("matrix")?).map_err(asm)?,
        )?);
        return Ok(Response::default());
    }
    let b = vector_from_pxf(input("rhs")?).map_err(asm)?;
    let lu = factors
        .as_ref()
        .ok_or_else(|| ErrorObject::new(codes::MODULE_NOT_IMPLEMENTED, "solve before setup"))?;
    let report = json!({"converged": true, "iterations": 1, "method": "band LU"});
    let header = fem_pxf::Header::new("LinalgReport/1.0", report);
    let report = PxfObject::assemble(header, Default::default()).map_err(pxf)?;
    Ok(Response {
        result: json!({}),
        outputs: vec![
            ("solution".into(), vector(&m.alloc, &lu.solve(&b))?),
            ("report".into(), report),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_solver_finds_the_known_answers_of_the_pack() {
        for s in &fem_fixtures::systems::all().linear {
            let a = crate::ctx::csr(&s.matrix);
            match &s.solution {
                Some(x) => {
                    let y = direct(&a, &s.rhs).unwrap();
                    let off = x.iter().zip(&y).map(|(a, b)| (a - b).abs());
                    assert!(off.fold(0.0, f64::max) < 1e-10, "{}", s.name);
                }
                None => {
                    let e = direct(&a, &s.rhs).unwrap_err();
                    assert_eq!(e.code.as_str(), codes::LINALG_SINGULAR.0, "{}", s.name);
                }
            }
        }
    }
}

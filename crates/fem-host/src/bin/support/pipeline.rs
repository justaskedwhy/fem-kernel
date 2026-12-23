//! Pipeline roles of the test module: function spaces, boundary
//! conditions, form transforms. The module id picks the variant.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::process::Command;

use fem_pxf::{DType, PxfBuilder, PxfObject, PxfType, types};
use fem_shm::Allocator;
use fem_units::Unit;
use serde_json::{Value, json};

use super::{Res, fail};

type Outs = Vec<(String, PxfObject)>;

/// What a call gets.
pub struct Call<'a> {
    pub module: &'a str,
    pub op: &'a str,
    pub params: &'a Value,
    pub inputs: &'a BTreeMap<String, PxfObject>,
}

impl Call<'_> {
    fn input(&self, port: &str) -> Res<&PxfObject> {
        let o = self.inputs.get(port);
        o.ok_or_else(|| fail(format!("no input {port}")))
    }

    fn numbers(&self, port: &str, path: &str) -> Res<Vec<f64>> {
        let a = self.input(port)?.array(path);
        a.and_then(|a| a.to_vec()).map_err(|e| fail(e.to_string()))
    }

    fn indices(&self, port: &str, path: &str) -> Res<Vec<i32>> {
        let a = self.input(port)?.array(path);
        a.and_then(|a| a.to_vec()).map_err(|e| fail(e.to_string()))
    }
}

/// What the module keeps between calls.
#[derive(Default)]
pub struct Memory {
    /// Points and cells of the mesh the last space was built on.
    points: Vec<f64>,
    cells: Vec<Vec<i32>>,
}

/// The numbers of an array.
enum Data {
    F64(Unit, Vec<f64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

/// Collects the arrays of an object.
struct Make<'a>(PxfBuilder<'a>, Vec<(String, Vec<usize>, Data)>);

impl<'a> Make<'a> {
    fn new<T: PxfType>(a: &'a Allocator, meta: Value) -> Make<'a> {
        Make(PxfBuilder::of::<T>(a, meta), vec![])
    }

    fn with(mut self, path: &str, shape: &[usize], d: Data) -> Make<'a> {
        self.1.push((path.into(), shape.to_vec(), d));
        self
    }

    fn f64(self, path: &str, shape: &[usize], unit: Unit, v: &[f64]) -> Make<'a> {
        self.with(path, shape, Data::F64(unit, v.to_vec()))
    }

    fn i32(self, path: &str, shape: &[usize], v: &[i32]) -> Make<'a> {
        self.with(path, shape, Data::I32(v.to_vec()))
    }

    fn i64(self, path: &str, shape: &[usize], v: &[i64]) -> Make<'a> {
        self.with(path, shape, Data::I64(v.to_vec()))
    }

    fn done(self) -> PxfObject {
        let Make(mut b, list) = self;
        let mut slots = Vec::new();
        for (path, shape, d) in &list {
            let (ty, unit) = match d {
                Data::F64(u, _) => (DType::F64, Some(*u)),
                Data::I32(_) => (DType::I32, None),
                Data::I64(_) => (DType::I64, None),
            };
            slots.push(b.array(path, ty, shape, unit).unwrap());
        }
        for (s, (_, _, d)) in slots.into_iter().zip(&list) {
            match d {
                Data::F64(_, v) => b.fill_from(s, v).unwrap(),
                Data::I32(v) => b.fill_from(s, v).unwrap(),
                Data::I64(v) => b.fill_from(s, v).unwrap(),
            }
        }
        b.finish().unwrap()
    }
}

/// Answers the operations of this file; `None` for the others.
pub fn run(a: &Allocator, m: &mut Memory, c: &Call<'_>) -> Option<Res<(Value, Outs)>> {
    let one = |port: &str, o: Res<PxfObject>| Some(o.map(|o| (json!({}), vec![(port.into(), o)])));
    match c.op {
        "build" => one("parts", space(a, m, c)),
        "interpolate" => one("values", interpolate(a, c)),
        "geometry" => one("geometry", geometry(a, m, c)),
        "extract" => one("local", extract(a, c)),
        "values" => one("values", bc_values(a, c)),
        "constraints" => one("constraints", bc_rows(a, c)),
        "compile" => one("library", compile(a, c)),
        "transform" => one("form", scaled_term(a, c)),
        _ => None,
    }
}

// ------------------------------------------------------------ spaces

/// The unknowns are the values at the mesh nodes, numbered backwards. In
/// the variants with an extraction they are half the values, and every
/// cell lists them in the opposite order of its element's functions.
fn space(a: &Allocator, m: &mut Memory, c: &Call<'_>) -> Res<PxfObject> {
    let mesh = c.input("mesh")?;
    let bs = c.params["components"].as_u64().unwrap_or(1) as usize;
    m.points = c.numbers("mesh", "points")?;
    m.cells.clear();
    let n = m.points.len() / 3;
    let unit = mesh.get("points").and_then(|p| p.unit());
    let kind = match c.module {
        "test.space_table" => "table",
        "test.space_module" => "module",
        _ => "none",
    };
    let block = mesh.get("blocks/0/connectivity");
    let width = block.ok_or_else(|| fail("a mesh with one block"))?.shape()[1];
    let mut dofs = Vec::new();
    for cell in c.indices("mesh", "blocks/0/connectivity")?.chunks(width) {
        let mut own: Vec<i32> = cell.iter().map(|v| n as i32 - 1 - v).collect();
        if kind != "none" {
            own.reverse();
        }
        dofs.extend(own);
        m.cells.push(cell.to_vec());
    }
    let at: Vec<f64> = m.points.chunks(3).rev().flatten().copied().collect();
    let meta = json!({"num_dofs": n * bs, "block_size": bs, "extraction": kind});
    let mut o = Make::new::<types::SpaceParts>(a, meta)
        .i32("cell_dofs", &[m.cells.len(), width], &dofs)
        .f64("dof_coords", &[n, 3], unit.unwrap_or(Unit::ONE), &at);
    if kind == "table" {
        let mut t = vec![0.0; width * width];
        for i in 0..width {
            t[i * width + width - 1 - i] = 2.0;
        }
        o = o
            .f64("extraction/matrices", &[1, width, width], Unit::ONE, &t)
            .i32("extraction/cell", &[m.cells.len()], &vec![0; m.cells.len()]);
    }
    Ok(o.done())
}

fn interpolate(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let mut v = c.numbers("f", "values")?;
    if c.module != "test.space" {
        v.iter_mut().for_each(|x| *x *= 0.5);
    }
    let f = c.input("f")?;
    let unit = f.get("values").and_then(|x| x.unit()).unwrap_or(Unit::ONE);
    let o = Make::new::<types::Vector>(a, json!({}));
    Ok(o.f64("values", &[v.len()], unit, &v).done())
}

fn extract(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let local = c.input("local")?;
    let m = local.get("values").map_or(1, |x| x.shape()[1]);
    let mut v = c.numbers("local", "values")?;
    for row in v.chunks_mut(m) {
        row.reverse();
        row.iter_mut().for_each(|x| *x *= 2.0);
    }
    let o = Make::new::<types::LocalVectors>(a, local.meta().clone());
    Ok(o.f64("values", &[v.len() / m, m], Unit::ONE, &v).done())
}

/// The straight-sided triangle or quad of the mesh.
fn geometry(a: &Allocator, m: &Memory, c: &Call<'_>) -> Res<PxfObject> {
    let pts = c.numbers("points", "values")?;
    let mut out = Vec::new();
    for k in c.indices("cells", "indices")? {
        let cell = &m.cells[k as usize];
        for p in pts.chunks(2) {
            let (x, y) = (p[0], p[1]);
            // Value and both derivatives of each corner's function.
            let n: Vec<[f64; 3]> = match cell.len() {
                3 => vec![[1.0 - x - y, -1.0, -1.0], [x, 1.0, 0.0], [y, 0.0, 1.0]],
                _ => vec![
                    [(1.0 - x) * (1.0 - y), y - 1.0, x - 1.0],
                    [x * (1.0 - y), 1.0 - y, -x],
                    [(1.0 - x) * y, -y, 1.0 - x],
                    [x * y, y, x],
                ],
            };
            let sum = |i: usize, d: usize| -> f64 {
                let at = |v: i32| m.points[3 * v as usize + i];
                cell.iter().zip(&n).map(|(v, n)| at(*v) * n[d]).sum()
            };
            out.extend([sum(0, 0), sum(1, 0)]);
            out.extend([sum(0, 1), sum(0, 2), sum(1, 1), sum(1, 2)]);
        }
    }
    let o = Make::new::<types::Array>(a, json!({}));
    Ok(o.f64("values", &[out.len() / 6, 6], Unit::ONE, &out).done())
}

// ------------------------------------------------------------ forms

/// The form with term `term` multiplied by `factor`; or, with `expr`, that
/// term replaced by an expression.
fn scaled_term(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let conf = &c.params["config"];
    let mut form = c.input("form")?.meta().clone();
    let k = conf["term"].as_u64().unwrap_or(0) as usize;
    let term = &mut form["terms"][k]["expr"];
    *term = match conf.get("expr") {
        Some(e) => e.clone(),
        None => json!({"op": "mul", "args": [{"const": conf["factor"]}, term.clone()]}),
    };
    Ok(Make::new::<types::WeakForm>(a, form).done())
}

/// Builds `kernel.c` around the form with the C compiler. The slot's params
/// say where the reference evaluator's library is (`reference`) and give a
/// `scale` for a kernel that is wrong. It counts its builds in `log`.
fn compile(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let io = |e: std::io::Error| fail(e.to_string());
    let conf = |k: &str| c.params["config"][k].as_str().unwrap_or_default();
    let dir = Path::new(c.params["dir"].as_str().unwrap_or_default());
    let form = c.input("form")?.meta();
    let head = json!({
        "weak_form": form, "basis": c.params["basis"], "coefficients": c.params["coefficients"],
    })
    .to_string();
    // As a C text, without the closing brace.
    let head = json!(head[..head.len() - 1]).to_string();
    let source = format!("#define FORM {head}\n{}", include_str!("kernel.c"));
    let (src, lib) = (dir.join("kernel.c"), dir.join("kernel.so"));
    std::fs::write(&src, source).map_err(io)?;
    let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let reference = conf("reference");
    let ok = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()))
        .args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&lib)
        .arg(&src)
        .arg(format!(
            "-DSCALE={}",
            c.params["config"]["scale"].as_f64().unwrap_or(1.0)
        ))
        .arg(format!("-I{}", here.join("fem-host/include").display()))
        .arg(format!(
            "-I{}",
            here.join("fem-reference-capi/include").display()
        ))
        .arg(format!("-L{reference}"))
        .arg(format!("-Wl,-rpath,{reference}"))
        .arg("-lfem_reference_capi")
        .status()
        .map_err(io)?;
    if !ok.success() {
        return Err(fail("the C compiler failed"));
    }
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(conf("log"));
    writeln!(log.map_err(io)?, "{}", lib.display()).map_err(io)?;
    let bytes = std::fs::read(&lib).map_err(io)?;
    let meta = json!({
        "library": lib.display().to_string(),
        "hash": blake3::hash(&bytes).to_hex().as_str(),
        "form": c.input("form")?.content_hash().to_hex(),
        "target": "cpu",
        "kernels": [{
            "name": "kernel.eval", "out": c.params["out"],
            "measure": form["terms"][0]["measure"]["kind"],
        }],
    });
    Ok(Make::new::<types::CompiledFormulation>(a, meta).done())
}

// ------------------------------------------------------------ conditions

/// `scale * x * t^power`, or `scale * x` without a power. The module
/// `test.bc_rates` also gives the time derivatives.
fn bc_values(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let conf = |key: &str| c.params["config"][key].as_f64();
    let t = c.params["t"].as_f64().unwrap_or(0.0);
    let p = conf("power").unwrap_or(0.0);
    let f = match c.params["derivative"].as_u64().unwrap_or(0) {
        0 => t.powf(p),
        1 => p * t.powf(p - 1.0),
        _ => p * (p - 1.0) * t.powf(p - 2.0),
    };
    let tags = c.indices("tags", "indices")?;
    let points = c.numbers("points", "values")?;
    if tags.len() * 3 != points.len() {
        return Err(fail("a tag for every point"));
    }
    let of = |x: &[f64]| conf("scale").unwrap_or(1.0) * x[0] * f;
    let v: Vec<f64> = points.chunks(3).map(of).collect();
    let o = Make::new::<types::Array>(a, json!({}));
    Ok(o.f64("values", &[v.len()], Unit::ONE, &v).done())
}

/// Ties the side x = 1 to the side x = 0.
fn bc_rows(a: &Allocator, c: &Call<'_>) -> Res<PxfObject> {
    let x = c.numbers("space", "dof_coords")?;
    let (mut left, mut right) = (vec![], vec![]);
    for (i, p) in x.chunks(3).enumerate() {
        match p[0] {
            x if x.abs() < 1e-12 => left.push((p[1], i as i32)),
            x if (x - 1.0).abs() < 1e-12 => right.push((p[1], i as i32)),
            _ => {}
        }
    }
    left.sort_by(|a, b| a.0.total_cmp(&b.0));
    right.sort_by(|a, b| a.0.total_cmp(&b.0));
    let of = |l: &[(f64, i32)]| -> Vec<i32> { l.iter().map(|x| x.1).collect() };
    let (n, offsets) = (left.len(), (0..=left.len() as i64).collect::<Vec<_>>());
    let meta = json!({"num_dofs": c.input("space")?.meta()["num_dofs"]});
    let o = Make::new::<types::Constraints>(a, meta)
        .i32("rows", &[n], &of(&right))
        .i64("offsets", &[n + 1], &offsets)
        .i32("cols", &[n], &of(&left))
        .f64("vals", &[n], Unit::ONE, &vec![1.0; n]);
    Ok(o.done())
}

use std::path::Path;
use std::sync::Arc;

use fem_form::{Symbols, parse_form, split_time};
use fem_mesh::{Mesh, RefCellRegistry, Topology};
use fem_shm::{Allocator, NoopHook};
use fem_space::{GeomTable, GeometryMap, NodeGeometry};
use fem_units::Unit;

use super::build::{Cells, symmetries};
use super::*;

fn alloc() -> Allocator {
    Allocator::new(Arc::new(NoopHook))
}

fn load(o: PxfObject) -> Mesh {
    Mesh::from_pxf(o, &RefCellRegistry::builtin()).expect("a sound mesh")
}

/// Area of a polygon in the plane.
fn shoelace(ring: &[[f64; 3]]) -> f64 {
    let next = |i: usize| ring[(i + 1) % ring.len()];
    let cross = |i: usize| ring[i][0] * next(i)[1] - ring[i][1] * next(i)[0];
    (0..ring.len()).map(cross).sum::<f64>() / 2.0
}

/// The size of the domain, and the smallest Jacobian determinant.
fn measure(raw: &Raw, mesh: &Mesh) -> (f64, f64) {
    let (mut sum, mut least) = (0.0, f64::MAX);
    for (b, block) in raw.blocks.iter().enumerate() {
        match block {
            Cells::Poly { offsets, vertices } => {
                for w in offsets.windows(2) {
                    let ring = &vertices[w[0] as usize..w[1] as usize];
                    let at: Vec<_> = ring.iter().map(|v| raw.points[*v as usize]).collect();
                    sum += shoelace(&at);
                    least = least.min(shoelace(&at));
                }
            }
            Cells::Fixed { cell, .. } => {
                let rule = fem_quadrature::rule(cell, 6).expect("a rule");
                let map = NodeGeometry::new(mesh).expect("a map");
                let cells: Vec<i32> = (0..mesh.blocks()[b].len() as i32).collect();
                let mut t = GeomTable::default();
                map.eval(b as u16, &cells, &rule.points, &mut t).unwrap();
                for (i, d) in t.detj.iter().enumerate() {
                    sum += d * rule.weights[i % rule.len()];
                    least = least.min(*d);
                }
            }
        }
    }
    (sum, least)
}

#[test]
fn the_files_are_what_the_generator_writes() {
    let hint = "run `cargo run -p fem-fixtures --example fixtures`";
    let same = |a: &[f64], b: &[f64]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(a, b)| (a - b).abs() <= 1e-12 * b.abs().max(1.0))
    };
    for m in &MESHES {
        let old = m.raw(&alloc()).unwrap();
        let mut new = generate(m.name).expect("a recipe");
        // sin and cos may differ in the last place between platforms.
        let flat = |r: &Raw| r.points.iter().flatten().copied().collect::<Vec<f64>>();
        assert!(same(&flat(&old), &flat(&new)), "{}: {hint}", m.name);
        new.points = old.points.clone();
        assert_eq!(old, new, "{}: {hint}", m.name);
    }
    let (old, new) = (systems::all(), systems::generate());
    let flat = |s: &systems::Systems| {
        let e = s.eigen.iter().flat_map(|e| e.values.iter().flatten());
        let t = s.time.iter().flat_map(|t| t.u.iter().flatten());
        e.chain(t).copied().collect::<Vec<f64>>()
    };
    assert_eq!(old.version, new.version);
    assert_eq!(old.linear, new.linear, "{hint}");
    assert!(same(&flat(old), &flat(&new)), "{hint}");
}

#[test]
fn every_mesh_is_sound_in_every_orientation() {
    for m in &MESHES {
        let raw = m.raw(&alloc()).unwrap();
        let mut blocks: Vec<_> = raw
            .blocks
            .iter()
            .map(|b| match b {
                Cells::Fixed { cell, order, .. } => {
                    assert_eq!(*order, m.order, "{}", m.name);
                    cell.as_str()
                }
                Cells::Poly { .. } => "polygon",
            })
            .collect();
        blocks.sort();
        assert_eq!(blocks, m.cells, "{}", m.name);
        assert_eq!((raw.dim, raw.gdim, raw.hanging), (m.dim, m.gdim, m.hanging));
        for k in 0..raw.orientations() {
            let turned = raw.oriented(k);
            let mesh = load(turned.object(&alloc()).unwrap());
            let (size, least) = measure(&turned, &mesh);
            let off = (size - m.measure).abs() / m.measure;
            assert!(off <= m.measure_rtol, "{} turned {k}: {size}", m.name);
            assert!(least > 0.0, "{} turned {k}: inverted", m.name);
        }
    }
}

#[path = "../../../tools/fixtures/tables.rs"]
mod tables;

#[test]
fn the_sdks_have_the_same_meshes() {
    let old: serde_json::Value = serde_json::from_str(include_str!("../data/meshes.json")).unwrap();
    let new = tables::generate(&alloc()).unwrap();
    same_json(&old, &new, "meshes.json");
}

/// Equal but for the last places of numbers, which differ between platforms.
fn same_json(a: &serde_json::Value, b: &serde_json::Value, at: &str) {
    use serde_json::Value;
    let hint = "run `cargo run -p fem-fixtures --example fixtures`";
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            assert_eq!(x.len(), y.len(), "{at}: {hint}");
            for (i, (x, y)) in x.iter().zip(y).enumerate() {
                same_json(x, y, &format!("{at}/{i}"));
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            assert!(x.keys().eq(y.keys()), "{at}: {hint}");
            for (k, x) in x {
                same_json(x, &y[k], &format!("{at}/{k}"));
            }
        }
        (Value::Number(x), Value::Number(y)) if x.is_f64() && y.is_f64() => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            assert!((x - y).abs() <= 1e-12 * y.abs().max(1.0), "{at}: {hint}");
        }
        _ => assert_eq!(a, b, "{at}: {hint}"),
    }
}

/// Neighbours share whole faces: a crack would show as faces without a
/// partner that carry no tag.
#[test]
fn the_meshes_have_no_cracks() {
    use fem_runtime::{Runtime, RuntimeConfig, TaskMode, TaskSpec};
    let rt = Runtime::new(RuntimeConfig::with_cores(2)).unwrap();
    for m in MESHES.iter().filter(|m| m.dim > 1) {
        let raw = m.raw(&alloc()).unwrap();
        let tagged: usize = raw.facets.values().map(|f| f.1.len()).sum();
        let topo = Topology::new(Arc::new(load(raw.object(&alloc()).unwrap())));
        let spec = TaskSpec {
            id: fem_ids::TaskId(1),
            name: "faces",
            mode: TaskMode::Parallel { max_cores: 2 },
        };
        let count = move |ctx: &fem_runtime::TaskCtx| {
            let of = topo.connectivity(ctx, m.dim - 1, m.dim).unwrap();
            Ok((0..of.len()).filter(|f| of.row(*f).len() == 1).count())
        };
        let single = rt.submit(spec, count).wait().unwrap();
        // Two coarse edges with a hanging node, and the four fine ones on them.
        let extra = if m.hanging { 6 } else { 0 };
        assert_eq!(single, tagged + extra, "{}", m.name);
    }
}

#[test]
fn cells_turn_in_every_way_their_shape_allows() {
    let reg = RefCellRegistry::builtin();
    let count = |cell: &str, order: u8, mirrored: bool| {
        let (id, ..) = reg.resolve(cell).unwrap();
        symmetries(reg.get(id), order, mirrored).len()
    };
    // The rotation groups, and with mirror images the whole ones.
    for (cell, turns) in [
        ("line", 1),
        ("tri", 3),
        ("quad", 4),
        ("tet", 12),
        ("hex", 24),
    ] {
        assert_eq!(count(cell, 1, false), turns, "{cell}");
        assert_eq!(count(cell, 2, true), 2 * turns, "{cell}");
    }
    assert_eq!(count("wedge", 1, false), 6);
    assert_eq!(count("pyramid", 1, false), 4);
}

#[test]
fn the_forms_parse_in_two_and_three_dimensions() {
    for f in forms() {
        for dim in [2, 3] {
            let f = f.at(dim);
            let n = if f.vector { dim } else { 1 };
            let mut s = Symbols::new(dim as u8, dim as u8);
            s.length_unit = Unit::ONE;
            s.time_unit = Unit::ONE;
            s.trial("u", n, Unit::ONE).test("v", "u");
            for (name, c) in &f.coefficients {
                s.coefficient(name, c.len(), Unit::ONE);
            }
            s.defines = f.define.clone();
            let form = parse_form(&f.weak_form, &s).unwrap_or_else(|e| panic!("{}: {e}", f.name));
            if !f.orders.is_empty() {
                split_time(&form).unwrap_or_else(|e| panic!("{}: {e}", f.name));
            }
        }
    }
}

/// The standard examples solve the pack's equations.
#[test]
fn the_examples_use_the_same_solutions() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let squash = |s: &str| s.split_whitespace().collect::<String>();
    let mut seen = 0;
    for s in solutions() {
        assert!(form(&s.form).is_some(), "{}: no form {}", s.name, s.form);
        let Some(example) = &s.example else { continue };
        seen += 1;
        let text = std::fs::read_to_string(root.join(example)).unwrap();
        let p: toml::Value = toml::from_str(&text).unwrap();
        let exact = p["expect"]["exact"]["u"]["expr"].as_str().unwrap();
        assert_eq!(squash(exact), squash(&s.exact[0]), "{example}");
        let weak = p["equations"]["weak_form"].as_str().unwrap();
        assert_eq!(squash(weak), squash(&s.weak_form), "{example}");
        for (name, c) in &s.coefficients {
            let own = p["coefficients"][name]["expr"].as_str().unwrap();
            assert_eq!(squash(own), squash(&c[0]), "{example}: {name}");
        }
    }
    assert_eq!(seen, 3);
}

#[test]
fn the_systems_have_the_answers_they_claim() {
    let all = systems::all();
    for s in &all.linear {
        let n = s.matrix.len();
        let symmetric = (0..n).all(|i| (0..n).all(|j| s.matrix[i][j] == s.matrix[j][i]));
        assert_eq!(symmetric, s.symmetric, "{}", s.name);
        match &s.solution {
            Some(x) => assert_eq!(systems::times(&s.matrix, x), s.rhs, "{}", s.name),
            None => {
                // Constants are in the kernel of A and not orthogonal to b.
                assert_eq!(systems::times(&s.matrix, &vec![1.0; n]), vec![0.0; n]);
                assert!(s.rhs.iter().sum::<f64>() != 0.0);
            }
        }
    }
    // An eigenvalue makes K - l M singular; |det| is compared with its size
    // half way to the neighbours.
    for e in &all.eigen {
        assert_eq!(e.values.len(), e.k.len(), "{}", e.name);
        let trace: f64 = match &e.m {
            // tr(M^-1 K) is not at hand: check the pencil instead.
            Some(_) => f64::NAN,
            None => (0..e.k.len()).map(|i| e.k[i][i]).sum(),
        };
        let sum: f64 = e.values.iter().map(|v| v[0]).sum();
        assert!(trace.is_nan() || (sum - trace).abs() < 1e-10, "{}", e.name);
        for v in &e.values {
            let (d, scale) = shifted_pivot(e, *v);
            assert!(
                d < 1e-9 * scale,
                "{}: {v:?} is no eigenvalue ({d:e})",
                e.name
            );
        }
    }
    let decay = &all.time[0];
    assert!((decay.u[3][0] - (-2.0f64).exp()).abs() < 1e-15);
    // E_1/2(-1) = e erfc(1).
    let half = all.time.iter().find(|t| t.name == "fractional_relaxation");
    assert!((half.unwrap().u[3][0] - 0.427_583_576_155_807).abs() < 1e-13);
}

/// The smallest pivot of K - l M in complex Gauss elimination with full
/// pivoting, and the largest entry.
fn shifted_pivot(e: &systems::Eigen, l: [f64; 2]) -> (f64, f64) {
    type C = [f64; 2];
    let mul = |a: C, b: C| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    let abs = |a: C| a[0].hypot(a[1]);
    let n = e.k.len();
    let mass = |i: usize, j: usize| match &e.m {
        Some(m) => m[i][j],
        None => f64::from(u8::from(i == j)),
    };
    let mut a: Vec<Vec<C>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| [e.k[i][j] - l[0] * mass(i, j), -l[1] * mass(i, j)])
                .collect()
        })
        .collect();
    let scale = a.iter().flatten().map(|x| abs(*x)).fold(0.0, f64::max);
    for k in 0..n {
        let all = (k..n).flat_map(|i| (k..n).map(move |j| (i, j)));
        let (p, q) = all
            .max_by(|x, y| abs(a[x.0][x.1]).total_cmp(&abs(a[y.0][y.1])))
            .unwrap();
        a.swap(k, p);
        a.iter_mut().for_each(|r| r.swap(k, q));
        let top = a[k].clone();
        let pivot = top[k];
        if abs(pivot) < 1e-9 * scale || k + 1 == n {
            return (abs(pivot), scale);
        }
        let inv = [
            pivot[0] / abs(pivot).powi(2),
            -pivot[1] / abs(pivot).powi(2),
        ];
        for r in a.iter_mut().skip(k + 1) {
            let f = mul(r[k], inv);
            for (x, t) in r.iter_mut().zip(&top).skip(k) {
                let d = mul(f, *t);
                *x = [x[0] - d[0], x[1] - d[1]];
            }
        }
    }
    (f64::MAX, scale)
}

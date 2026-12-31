use std::sync::Arc;

use fem_ids::codes;
use fem_mesh::{CellTypeId, Mesh, RefCellRegistry, Topology};
use fem_pxf::{DType, PxfBuilder, types};
use fem_runtime::{Runtime, RuntimeConfig, TaskCtx, TaskMode, TaskSpec};
use fem_shm::{Allocator, NoopHook};
use fem_units::Unit;
use serde_json::json;

use crate::*;

fn with_ctx<R: Send + 'static>(cores: usize, f: impl FnOnce(&TaskCtx) -> R + Send + 'static) -> R {
    let rt = Runtime::new(RuntimeConfig::with_cores(cores)).unwrap();
    let spec = TaskSpec {
        id: fem_ids::TaskId(1),
        name: "test",
        mode: TaskMode::Parallel { max_cores: cores },
    };
    rt.submit(spec, move |ctx| Ok(f(ctx))).wait().unwrap()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() * (i + 1) as f64) as usize;
            v.swap(i, j.min(i));
        }
    }
}

fn unit(s: &str) -> Unit {
    Unit::parse(s).unwrap()
}

/// A mesh from points and one block of cells; the point numbering is
/// shuffled by `seed` (0 = as given) to exercise every orientation code.
fn mesh(
    dim: u8,
    points: &[[f64; 3]],
    cell: &str,
    conn: &[i32],
    hanging: bool,
    seed: u64,
) -> Arc<Mesh> {
    let a = Allocator::new(Arc::new(NoopHook));
    let reg = RefCellRegistry::builtin();
    let (_, order, k) = reg.resolve(cell).unwrap();
    let mut perm: Vec<usize> = (0..points.len()).collect();
    if seed != 0 {
        Rng(seed).shuffle(&mut perm);
    }
    // perm[new] = old
    let mut new_of_old = vec![0i32; points.len()];
    for (n, &o) in perm.iter().enumerate() {
        new_of_old[o] = n as i32;
    }
    let pts: Vec<f64> = perm.iter().flat_map(|&o| points[o]).collect();
    let conn: Vec<i32> = conn.iter().map(|&p| new_of_old[p as usize]).collect();
    let meta = json!({
        "dim": dim, "gdim": dim, "node_ordering": "pxf-1",
        "cell_blocks": [{"cell_type": cell, "order": order}],
        "facet_blocks": [], "tag_names": {}, "hanging_faces": hanging,
    });
    let mut b = PxfBuilder::of::<types::Mesh>(&a, meta);
    let p = b
        .array("points", DType::F64, &[points.len(), 3], Some(unit("m")))
        .unwrap();
    let c = b
        .array(
            "blocks/0/connectivity",
            DType::I32,
            &[conn.len() / k, k],
            None,
        )
        .unwrap();
    b.fill_from(p, &pts).unwrap();
    b.fill_from(c, &conn).unwrap();
    Arc::new(Mesh::from_pxf(b.finish().unwrap(), &reg).unwrap())
}

fn grid_points(n: [usize; 3]) -> (Vec<[f64; 3]>, impl Fn(usize, usize, usize) -> i32) {
    let mut pts = vec![];
    for k in 0..=n[2] {
        for j in 0..=n[1] {
            for i in 0..=n[0] {
                pts.push([i as f64, j as f64, k as f64]);
            }
        }
    }
    let id = move |i: usize, j: usize, k: usize| ((k * (n[1] + 1) + j) * (n[0] + 1) + i) as i32;
    (pts, id)
}

fn hex_mesh(n: usize, seed: u64) -> Arc<Mesh> {
    let (pts, id) = grid_points([n, n, n]);
    let mut conn = vec![];
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                for (dk, dj, di) in [
                    (0, 0, 0),
                    (0, 0, 1),
                    (0, 1, 0),
                    (0, 1, 1),
                    (1, 0, 0),
                    (1, 0, 1),
                    (1, 1, 0),
                    (1, 1, 1),
                ] {
                    conn.push(id(i + di, j + dj, k + dk));
                }
            }
        }
    }
    mesh(3, &pts, "hex8", &conn, false, seed)
}

fn vol(p: &[[f64; 3]], t: &[i32]) -> f64 {
    let a = p[t[0] as usize];
    let s = |i: usize| {
        let q = p[t[i] as usize];
        [q[0] - a[0], q[1] - a[1], q[2] - a[2]]
    };
    let (u, v, w) = (s(1), s(2), s(3));
    u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
}

fn tet_mesh(n: usize, seed: u64) -> Arc<Mesh> {
    let (pts, id) = grid_points([n, n, n]);
    let mut conn = vec![];
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let c = |b: usize| id(i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1));
                for t in [
                    [0, 1, 3, 7],
                    [0, 1, 5, 7],
                    [0, 2, 3, 7],
                    [0, 2, 6, 7],
                    [0, 4, 5, 7],
                    [0, 4, 6, 7],
                ] {
                    let mut tt = [c(t[0]), c(t[1]), c(t[2]), c(t[3])];
                    if vol(&pts, &tt) < 0.0 {
                        tt.swap(1, 2);
                    }
                    conn.extend(tt);
                }
            }
        }
    }
    mesh(3, &pts, "tet4", &conn, false, seed)
}

fn wedge_mesh(seed: u64) -> Arc<Mesh> {
    let (pts, id) = grid_points([2, 2, 2]);
    let mut conn = vec![];
    for k in 0..2i32 {
        for j in 0..2 {
            for i in 0..2 {
                let tris = [
                    [id(i, j, 0), id(i + 1, j, 0), id(i, j + 1, 0)],
                    [id(i + 1, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0)],
                ];
                let lift = |p: i32| p + (k * 9);
                for t in tris {
                    conn.extend(t.iter().map(|&p| lift(p)));
                    conn.extend(t.iter().map(|&p| lift(p) + 9));
                }
            }
        }
    }
    mesh(3, &pts, "wedge6", &conn, false, seed)
}

fn space(ctx: &TaskCtx, m: Arc<Mesh>, order: u8, renumber: bool) -> FunctionSpace {
    let cell = m.blocks()[0].refcell().unwrap().clone();
    let el: Arc<dyn Element> = Arc::new(Lagrange::on(cell, order).unwrap());
    FunctionSpace::build(
        ctx,
        Arc::new(Topology::new(m)),
        vec![el],
        Arc::new(DefaultSpace { renumber }),
        unit("m"),
    )
    .unwrap()
}

#[test]
fn lagrange_partition_of_unity_and_polynomial_exactness() {
    let reg = RefCellRegistry::builtin();
    let mut rng = Rng(7);
    let cells = [
        (CellTypeId::LINE, "line"),
        (CellTypeId::TRI, "tri"),
        (CellTypeId::QUAD, "quad"),
        (CellTypeId::TET, "tet"),
        (CellTypeId::HEX, "hex"),
        (CellTypeId::WEDGE, "wedge"),
        (CellTypeId::PYRAMID, "pyramid"),
    ];
    for (id, name) in cells {
        let dim = reg.get(id).dim as usize;
        for k in 1..=4 {
            let el = Lagrange::new(id, k).unwrap();
            // Random points inside the cell.
            let pts: Vec<[f64; 3]> = (0..6)
                .map(|_| {
                    let mut p = [rng.next(), rng.next(), rng.next()];
                    match name {
                        "tri" | "tet" | "pyramid" => {
                            let s: f64 = p[..dim].iter().sum::<f64>() + 0.1;
                            p.iter_mut().for_each(|x| *x /= s.max(1.0));
                        }
                        "wedge" => {
                            let s = p[0] + p[1] + 0.1;
                            p[0] /= s.max(1.0);
                            p[1] /= s.max(1.0);
                        }
                        _ => {}
                    }
                    for x in p.iter_mut().skip(dim) {
                        *x = 0.0;
                    }
                    p
                })
                .collect();
            let mut t = BasisTable::default();
            el.tabulate(&pts, 2, &mut t).unwrap();
            let n = el.ndofs();
            // A polynomial in the space: degree k in x, plus lower terms.
            let f = |p: &[f64; 3]| -> f64 {
                let lin = 1.0 + 0.5 * p[0] - 0.25 * p[1] + 0.75 * p[2];
                lin + p[0].powi(k as i32)
                    + if dim > 1 {
                        p[1].powi(k as i32 - 1) * p[0]
                    } else {
                        0.0
                    }
                    + if dim > 2 {
                        p[2].powi(k as i32 - 1) * p[1]
                    } else {
                        0.0
                    }
            };
            let nodal: Vec<f64> = el.layout().points.iter().map(f).collect();
            for (q, p) in pts.iter().enumerate() {
                let s: f64 = (0..n).map(|i| t.value(q, i)).sum();
                assert!((s - 1.0).abs() < 1e-10, "{name} P{k}: sum {s}");
                for a in 0..dim {
                    let ds: f64 = (0..n).map(|i| t.deriv(q, i, a)).sum();
                    assert!(ds.abs() < 1e-8, "{name} P{k}: d{a} sum {ds}");
                }
                let v: f64 = (0..n).map(|i| t.value(q, i) * nodal[i]).sum();
                assert!((v - f(p)).abs() < 1e-9, "{name} P{k}: {v} vs {}", f(p));
            }
            // Kronecker property at the nodes.
            el.tabulate(&el.layout().points, 0, &mut t).unwrap();
            for a in 0..n {
                for i in 0..n {
                    let want = if a == i { 1.0 } else { 0.0 };
                    assert!((t.value(a, i) - want).abs() < 1e-9, "{name} P{k}");
                }
            }
        }
    }
}

/// The rational pyramid basis (orders 1 to 4): first and second
/// derivatives match central differences, the trace on the base is Q_k and
/// on a triangle P_k (interpolating a function from that trace space
/// leaves it unchanged on the face), and the apex refuses Hessians.
#[test]
fn pyramid_rational_basis() {
    for k in 1..=4u8 {
        let el = Lagrange::new(CellTypeId::PYRAMID, k).unwrap();
        let n = el.ndofs();
        let p0 = [0.21, 0.17, 0.33];
        let h = 1e-5;
        let mut t = BasisTable::default();
        el.tabulate(&[p0], 2, &mut t).unwrap();
        let mut tp = BasisTable::default();
        let mut tm = BasisTable::default();
        for a in 0..3 {
            let (mut xp, mut xm) = (p0, p0);
            xp[a] += h;
            xm[a] -= h;
            el.tabulate(&[xp], 1, &mut tp).unwrap();
            el.tabulate(&[xm], 1, &mut tm).unwrap();
            for i in 0..n {
                let fd = (tp.value(0, i) - tm.value(0, i)) / (2.0 * h);
                assert!((fd - t.deriv(0, i, a)).abs() < 1e-6, "P{k} d{a} of {i}");
                for b in 0..3 {
                    let fd2 = (tp.deriv(0, i, b) - tm.deriv(0, i, b)) / (2.0 * h);
                    let hh = t.hess[(i * 3 + a) * 3 + b];
                    assert!(
                        (fd2 - hh).abs() < 1e-4 * (1.0 + hh.abs()),
                        "P{k} d{a}d{b} of {i}"
                    );
                }
            }
        }
        // Traces: on the base z = 0 a Q_k function, on the face y = 0 a
        // P_k function in (x, z).
        let nodal = |f: &dyn Fn(&[f64; 3]) -> f64| -> Vec<f64> {
            el.layout().points.iter().map(f).collect()
        };
        let kk = k as i32;
        let qk = |p: &[f64; 3]| (p[0] * p[1]).powi(kk) + p[0].powi(kk);
        let pk = |p: &[f64; 3]| p[0].powi(kk - 1) * p[2] + p[2].powi(kk);
        for (f, pt) in [
            (&qk as &dyn Fn(&[f64; 3]) -> f64, [0.37, 0.61, 0.0]),
            (&pk as &dyn Fn(&[f64; 3]) -> f64, [0.23, 0.0, 0.41]),
        ] {
            let u = nodal(f);
            el.tabulate(&[pt], 0, &mut t).unwrap();
            let v: f64 = (0..n).map(|i| t.value(0, i) * u[i]).sum();
            assert!(
                (v - f(&pt)).abs() < 1e-10,
                "P{k} trace at {pt:?}: {v} vs {}",
                f(&pt)
            );
        }
        // The apex: values are the limits; Hessians are refused.
        el.tabulate(&[[0.0, 0.0, 1.0]], 1, &mut t).unwrap();
        let s: f64 = (0..n).map(|i| t.value(0, i)).sum();
        assert!((s - 1.0).abs() < 1e-10);
        assert_eq!(
            el.tabulate(&[[0.0, 0.0, 1.0]], 2, &mut t)
                .unwrap_err()
                .code(),
            codes::SPACE_ELEMENT_CELL
        );
    }
}

/// Every dof's coordinates from every cell that touches it agree: the
/// orientation permutations line up neighbours for every code.
fn assert_shared_dofs_agree(sp: &FunctionSpace) {
    let dm = sp.dofmap();
    let coords = dm.node_coords().unwrap();
    let el = &sp.elements()[0];
    let pts = &el.functionals().unwrap().points;
    let cells: Vec<i32> = (0..dm.num_cells() as i32).collect();
    let mut t = GeomTable::default();
    sp.geometry().eval(0, &cells, pts, &mut t).unwrap();
    for c in 0..dm.num_cells() {
        for (i, &nd) in dm.cell(c).iter().enumerate() {
            let row = (c * pts.len() + i) * 3;
            let x = &t.x[row..row + 3];
            let y = coords[nd as usize];
            let d = (0..3).map(|a| (x[a] - y[a]).abs()).fold(0.0, f64::max);
            assert!(d < 1e-9, "cell {c} local {i} node {nd}: {x:?} vs {y:?}");
        }
    }
}

#[test]
fn dofs_are_shared_across_every_orientation() {
    with_ctx(4, |ctx| {
        for seed in [0, 3, 11, 29] {
            for order in [2, 3, 4] {
                assert_shared_dofs_agree(&space(ctx, hex_mesh(2, seed), order, true));
                assert_shared_dofs_agree(&space(ctx, tet_mesh(1, seed), order, false));
                assert_shared_dofs_agree(&space(ctx, wedge_mesh(seed), order, true));
            }
        }
        // P3 on 8 hexes: (3*2+1)^3 nodes.
        assert_eq!(space(ctx, hex_mesh(2, 5), 3, true).num_dofs(), 343);
    });
}

#[test]
fn numbering_is_the_same_for_any_thread_count() {
    let run = |cores: usize| {
        with_ctx(cores, |ctx| {
            let sp = space(ctx, tet_mesh(2, 17), 3, true);
            sp.dofmap().cell_nodes().to_vec()
        })
    };
    assert_eq!(run(1), run(16));
}

#[test]
fn rcm_keeps_the_space_and_reduces_bandwidth() {
    with_ctx(2, |ctx| {
        let bw = |sp: &FunctionSpace| {
            let dm = sp.dofmap();
            (0..dm.num_cells())
                .map(|c| {
                    let r = dm.cell(c);
                    r.iter().max().unwrap() - r.iter().min().unwrap()
                })
                .max()
                .unwrap()
        };
        let a = space(ctx, hex_mesh(3, 9), 2, false);
        let b = space(ctx, hex_mesh(3, 9), 2, true);
        assert_eq!(a.num_dofs(), b.num_dofs());
        assert!(bw(&b) < bw(&a), "{} vs {}", bw(&b), bw(&a));
        assert_shared_dofs_agree(&b);
    });
}

#[test]
fn interpolation_and_transfer() {
    with_ctx(2, |ctx| {
        let m = hex_mesh(2, 4);
        let p1 = space(ctx, m.clone(), 1, true);
        let p2 = space(ctx, m, 2, true);
        let f = |x: &[f64; 3], out: &mut [f64]| out[0] = 1.0 + 2.0 * x[0] - x[1] + 0.5 * x[2];
        let u1 = p1.interpolate(ctx, &f).unwrap();
        let u2 = p2.transfer(ctx, &p1, &u1).unwrap();
        let want = p2.interpolate(ctx, &f).unwrap();
        for (a, b) in u2.iter().zip(&want) {
            assert!((a - b).abs() < 1e-12);
        }
    });
}

#[test]
fn hanging_nodes_give_a_continuous_field() {
    with_ctx(2, |ctx| {
        let pts = [
            [0., 0., 0.],
            [1., 0., 0.],
            [2., 0., 0.],
            [0., 2., 0.],
            [1., 2., 0.],
            [2., 2., 0.],
            [1., 1., 0.],
            [2., 1., 0.],
        ];
        let conn = [0, 1, 3, 4, 1, 2, 6, 7, 6, 7, 4, 5];
        for order in [1u8, 2, 3] {
            let m = mesh(2, &pts, "quad4", &conn, true, 0);
            let sp = space(ctx, m, order, true);
            let cons = sp.constraints();
            assert!(!cons.is_empty(), "P{order}: hanging constraints");
            let mut rng = Rng(order as u64);
            let mut u: Vec<f64> = (0..sp.num_dofs()).map(|_| rng.next()).collect();
            for k in 0..cons.len() {
                let (d, cols, vals) = cons.row(k);
                u[d as usize] = cols
                    .iter()
                    .zip(vals)
                    .map(|(&c, &w)| w * u[c as usize])
                    .sum();
            }
            let el = &sp.elements()[0];
            let eval = |c: usize, xi: [f64; 3]| {
                let mut t = BasisTable::default();
                el.tabulate(&[xi], 0, &mut t).unwrap();
                sp.cell_nodes(c)
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| t.value(0, i) * u[n as usize])
                    .sum::<f64>()
            };
            for s in 0..=20 {
                let y = 2.0 * s as f64 / 20.0;
                let left = eval(0, [1.0, y / 2.0, 0.0]);
                let right = if y <= 1.0 {
                    eval(1, [0.0, y, 0.0])
                } else {
                    eval(2, [0.0, y - 1.0, 0.0])
                };
                assert!(
                    (left - right).abs() < 1e-12,
                    "P{order} y={y}: {left} vs {right}"
                );
            }
        }
    });
}

#[derive(Debug)]
struct Nurbs;

fn bern2(t: f64) -> ([f64; 3], [f64; 3]) {
    (
        [(1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t), t * t],
        [-2.0 * (1.0 - t), 2.0 - 4.0 * t, 2.0 * t],
    )
}

impl GeometryMap for Nurbs {
    fn gdim(&self) -> u8 {
        2
    }
    fn eval(&self, _b: u16, cells: &[i32], pts: &[[f64; 3]], out: &mut GeomTable) -> Result<()> {
        // Quarter annulus, radii 1..2: angular rational quadratic, radial linear.
        let q = [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let wa = [1.0, std::f64::consts::FRAC_1_SQRT_2, 1.0];
        let r = [1.0, 1.5, 2.0];
        *out = GeomTable {
            ncells: cells.len(),
            npts: pts.len(),
            gdim: 2,
            dim: 2,
            x: vec![],
            j: vec![],
            detj: vec![],
            jinv: vec![0.0; cells.len() * pts.len() * 4],
        };
        for _ in cells {
            for p in pts {
                let (bu, du) = bern2(p[0]);
                let (bv, dv) = bern2(p[1]);
                let (mut w, mut wu, mut wv) = (0.0, 0.0, 0.0);
                let (mut n, mut nu, mut nv) = ([0.0; 2], [0.0; 2], [0.0; 2]);
                for i in 0..3 {
                    for j in 0..3 {
                        let ww = wa[i];
                        let c = [r[j] * q[i][0], r[j] * q[i][1]];
                        w += bu[i] * bv[j] * ww;
                        wu += du[i] * bv[j] * ww;
                        wv += bu[i] * dv[j] * ww;
                        for a in 0..2 {
                            n[a] += bu[i] * bv[j] * ww * c[a];
                            nu[a] += du[i] * bv[j] * ww * c[a];
                            nv[a] += bu[i] * dv[j] * ww * c[a];
                        }
                    }
                }
                let x = [n[0] / w, n[1] / w];
                let jm = [
                    (nu[0] - x[0] * wu) / w,
                    (nv[0] - x[0] * wv) / w,
                    (nu[1] - x[1] * wu) / w,
                    (nv[1] - x[1] * wv) / w,
                ];
                out.x.extend(x);
                out.j.extend(jm);
                out.detj.push(jm[0] * jm[3] - jm[1] * jm[2]);
            }
        }
        Ok(())
    }
}

/// A stand-in for a function_space module: one Bezier cell, identity
/// extraction, NURBS weights and its own geometry map.
struct NurbsSpace;

impl SpaceBuilder for NurbsSpace {
    fn name(&self) -> &str {
        "test.nurbs_space"
    }
    fn build(&self, ctx: &TaskCtx, topo: &Topology, elems: &BlockElements) -> Result<SpaceParts> {
        let mut parts = DefaultSpace { renumber: false }.build(ctx, topo, elems)?;
        let eye: Vec<f64> = (0..9).map(|k| if k % 4 == 0 { 1.0 } else { 0.0 }).collect();
        parts.extraction = Some(Extraction::Tensor {
            sizes: vec![3, 3],
            per_dir: vec![eye.clone(), eye],
            span_of_cell: vec![[0, 0, 0]],
        });
        parts.weights = Some(vec![1.0; 9]);
        parts.geometry = Some(Arc::new(Nurbs));
        Ok(parts)
    }
}

fn gauss(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 0.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                let dx = p1 / dp;
                x -= dx;
                if dx.abs() < 1e-16 {
                    break;
                }
            }
            ((x + 1.0) / 2.0, 1.0 / ((1.0 - x * x) * dp * dp))
        })
        .collect()
}

#[test]
fn nurbs_quarter_annulus_area_is_exact() {
    with_ctx(1, |ctx| {
        let pts = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]];
        let m = mesh(2, &pts, "quad4", &[0, 1, 2, 3], false, 0);
        let el: Arc<dyn Element> = Arc::new(Lagrange::new(CellTypeId::QUAD, 2).unwrap());
        let sp = FunctionSpace::build(
            ctx,
            Arc::new(Topology::new(m)),
            vec![el],
            Arc::new(NurbsSpace),
            unit("m"),
        )
        .unwrap();
        assert_eq!(sp.builder(), "test.nurbs_space");
        assert_eq!(sp.extraction().unwrap().cell_matrix(0).unwrap().len(), 81);
        let g = gauss(24);
        let mut qp = vec![];
        let mut qw = vec![];
        for &(x, wx) in &g {
            for &(y, wy) in &g {
                qp.push([x, y, 0.0]);
                qw.push(wx * wy);
            }
        }
        let mut t = GeomTable::default();
        sp.geometry().eval(0, &[0], &qp, &mut t).unwrap();
        let area: f64 = t.detj.iter().zip(&qw).map(|(d, w)| d.abs() * w).sum();
        let want = 0.75 * std::f64::consts::PI;
        assert!((area - want).abs() < 1e-13, "{area} vs {want}");
        assert_eq!(
            sp.interpolate(ctx, &|_x, o| o[0] = 0.0).unwrap_err().code(),
            codes::SPACE_NO_FUNCTIONALS
        );
    });
}

/// A copy of `dm` with other cell nodes or node count (for check tests).
fn rebuilt(topo: &Topology, dm: &DofMap, nodes: &[i32], num_nodes: usize) -> DofMap {
    DofMap::from_vecs(
        topo.allocator().0,
        false,
        dm.offsets(),
        nodes,
        num_nodes,
        dm.block_size(),
        dm.node_coords().filter(|x| x.len() == num_nodes),
        Some(unit("m")),
    )
    .unwrap()
}

#[test]
fn checks_catch_bad_parts() {
    with_ctx(1, |ctx| {
        let m = hex_mesh(1, 0);
        let topo = Arc::new(Topology::new(m));
        let el: Arc<dyn Element> = Arc::new(Lagrange::new(CellTypeId::HEX, 1).unwrap());
        let elems: BlockElements = vec![el];
        let good = || DefaultSpace::default().build(ctx, &topo, &elems).unwrap();
        let u = unit("m");

        let mut p = good();
        let mut nodes = p.dofmap.cell_nodes().to_vec();
        nodes[0] = 99;
        p.dofmap = rebuilt(&topo, &p.dofmap, &nodes, p.dofmap.num_nodes());
        let e = check(ctx, &topo, &elems, &p, &u, "t").unwrap_err();
        assert_eq!(e.code(), codes::SPACE_DOF_RANGE);

        let mut p = good();
        let nodes = p.dofmap.cell_nodes().to_vec();
        p.dofmap = rebuilt(&topo, &p.dofmap, &nodes, p.dofmap.num_nodes() + 1);
        assert_eq!(
            check(ctx, &topo, &elems, &p, &u, "t").unwrap_err().code(),
            codes::SPACE_DOF_UNUSED
        );

        let mut p = good();
        p.constraints.push(0, &[(1, 1.0)], None);
        p.constraints.push(1, &[(2, 1.0)], None);
        p.constraints.push(2, &[(0, 0.5), (3, 0.5)], None);
        let e = check(ctx, &topo, &elems, &p, &u, "t").unwrap_err();
        assert_eq!(e.code(), codes::SPACE_CONSTRAINT_CYCLE);
        let mut p = good();
        p.constraints.push(0, &[(1, 1.0)], None);
        p.constraints.push(1, &[(2, 1.0)], None);
        check(ctx, &topo, &elems, &p, &u, "t").unwrap();

        let mut p = good();
        p.extraction = Some(Extraction::Table {
            n: 8,
            m: 7,
            unique: vec![0.0; 56],
            of_cell: vec![0],
        });
        assert_eq!(
            check(ctx, &topo, &elems, &p, &u, "t").unwrap_err().code(),
            codes::SPACE_EXTRACTION_SHAPE
        );

        let mut p = good();
        p.unit = Some(unit("s"));
        assert_eq!(
            check(ctx, &topo, &elems, &p, &u, "t").unwrap_err().code(),
            codes::SPACE_UNITS
        );

        // A tri element on a hex block.
        let tri: Arc<dyn Element> = Arc::new(Lagrange::new(CellTypeId::TRI, 1).unwrap());
        let e = DefaultSpace::default()
            .build(ctx, &topo, &vec![tri])
            .unwrap_err();
        assert_eq!(e.code(), codes::SPACE_ELEMENT_CELL);
    });
}

#[test]
fn blocked_vector_space_and_pxf_output() {
    with_ctx(1, |ctx| {
        let m = hex_mesh(1, 0);
        let el: Arc<dyn Element> = Arc::new(Lagrange::new(CellTypeId::HEX, 1).unwrap().blocked(3));
        let sp = FunctionSpace::build(
            ctx,
            Arc::new(Topology::new(m)),
            vec![el],
            Arc::new(DefaultSpace::default()),
            unit("m"),
        )
        .unwrap();
        assert_eq!(sp.num_dofs(), 24);
        let d = sp.dofmap().cell_dofs(0);
        assert_eq!(d.len(), 24);
        assert_eq!(d[1] - d[0], 1, "interleaved");
        let u = sp
            .interpolate(ctx, &|x, o| {
                o[0] = x[0];
                o[1] = x[1];
                o[2] = x[2];
            })
            .unwrap();
        let coords = sp.dofmap().node_coords().unwrap();
        for (n, x) in coords.iter().enumerate() {
            assert_eq!(&u[n * 3..n * 3 + 3], x);
        }
        let a = Allocator::new(Arc::new(NoopHook));
        let obj = sp.dofmap().to_pxf(&a, unit("m")).unwrap();
        obj.check::<types::DofMap>().unwrap();
        assert_eq!(obj.meta()["block_size"], 3);
    });
}

#[test]
fn dofmap_lives_in_segments_and_the_space_gets_one_id() {
    with_ctx(2, |ctx| {
        let sp = space(ctx, hex_mesh(2, 1), 2, true);
        let dm = sp.dofmap();
        // The pxf object reuses the map's segments: no copy (LLD 9, D-121).
        let obj = dm
            .to_pxf(&Allocator::new(Arc::new(NoopHook)), unit("m"))
            .unwrap();
        let (_, tgt) = dm.cells().arrays();
        let cd = obj.array("cell_nodes").unwrap();
        assert_eq!(cd.segment().id(), tgt.segment().id());
        assert!(cd.segment().is_sealed());
        let coords = obj.array("node_coords").unwrap();
        assert_eq!(
            coords.segment().id(),
            dm.node_coords_array().unwrap().segment().id()
        );
        // The id is set once by the planner after the store put.
        assert_eq!(sp.id(), None);
        sp.assign_id(fem_ids::ObjectId(7)).unwrap();
        sp.assign_id(fem_ids::ObjectId(7)).unwrap();
        assert_eq!(
            sp.assign_id(fem_ids::ObjectId(8)),
            Err(fem_ids::ObjectId(7))
        );
        assert_eq!(sp.id(), Some(fem_ids::ObjectId(7)));
    });
}

#[test]
fn constraint_chains_and_rhs() {
    let mut c = Constraints::new();
    c.push(4, &[(1, 0.5), (2, 0.5)], Some(1.0));
    c.push(5, &[(4, 1.0)], None);
    assert_eq!(c.len(), 2);
    assert_eq!(c.rhs.as_ref().unwrap(), &vec![1.0, 0.0]);
    c.check(6, "t").unwrap();
    assert_eq!(c.check(5, "t").unwrap_err().code(), codes::SPACE_DOF_RANGE);
}

#[test]
fn tensor_extraction_is_a_kronecker_product() {
    // 2 directions, sizes 2: A (x) and B (y); cell matrix = B (x) A with x fastest.
    let a = vec![1.0, 2.0, 3.0, 4.0];
    let b = vec![0.0, 1.0, 1.0, 0.0];
    let x = Extraction::Tensor {
        sizes: vec![2, 2],
        per_dir: vec![a.clone(), b.clone()],
        span_of_cell: vec![[0, 0, 0]],
    };
    let m = x.cell_matrix(0).unwrap();
    for (iy, jy) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        for (ix, jx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let r = iy * 2 + ix;
            let c = jy * 2 + jx;
            assert_eq!(m[r * 4 + c], b[iy * 2 + jy] * a[ix * 2 + jx]);
        }
    }
    x.check(1, 4, 4, "t").unwrap();
}

/// Applies the constraints to a random vector (rows never chain here).
fn constrained_random(sp: &FunctionSpace, seed: u64) -> Vec<f64> {
    let cons = sp.constraints();
    let mut rng = Rng(seed);
    let mut u: Vec<f64> = (0..sp.num_dofs()).map(|_| rng.next()).collect();
    for k in 0..cons.len() {
        let (d, cols, vals) = cons.row(k);
        u[d as usize] = cols
            .iter()
            .zip(vals)
            .map(|(&c, &w)| w * u[c as usize])
            .sum();
    }
    u
}

/// The field in cell `c` at physical point `x`, by inverting the affine
/// map through the cell's first vertices (the test cells are affine).
fn field_at(sp: &FunctionSpace, u: &[f64], c: usize, x: [f64; 3]) -> f64 {
    let el = &sp.elements()[0];
    let rc = el.refcell().clone();
    let mesh = sp.mesh();
    let r = mesh.points().read().unwrap();
    let pts = r.as_slice::<f64>().unwrap();
    let mut verts = Vec::new();
    mesh.for_each_cell(|_, i, v| {
        if i == c {
            verts = v.to_vec();
        }
    })
    .unwrap();
    let p = |i: usize| {
        let q = verts[i] as usize * 3;
        [pts[q], pts[q + 1], pts[q + 2]]
    };
    // Reference axes: vertex 0 to the vertices at unit reference steps.
    let mut axes = [[0.0; 3]; 3];
    let rv = &rc.vertices;
    for (a, axis) in axes.iter_mut().enumerate() {
        let i = (0..rv.len())
            .find(|&i| (0..3).all(|k| (rv[i][k] - if k == a { 1.0 } else { 0.0 }).abs() < 1e-12))
            .unwrap();
        *axis = [p(i)[0] - p(0)[0], p(i)[1] - p(0)[1], p(i)[2] - p(0)[2]];
    }
    // Solve x - p0 = J xi.
    let b = [x[0] - p(0)[0], x[1] - p(0)[1], x[2] - p(0)[2]];
    let m = |r: usize, col: usize| axes[col][r];
    let det = m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1))
        - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
        + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
    let mut xi = [0.0; 3];
    for (col, x) in xi.iter_mut().enumerate() {
        let mut mm = [[0.0; 3]; 3];
        for (r, row) in mm.iter_mut().enumerate() {
            for (k, v) in row.iter_mut().enumerate() {
                *v = if k == col { b[r] } else { m(r, k) };
            }
        }
        *x = (mm[0][0] * (mm[1][1] * mm[2][2] - mm[1][2] * mm[2][1])
            - mm[0][1] * (mm[1][0] * mm[2][2] - mm[1][2] * mm[2][0])
            + mm[0][2] * (mm[1][0] * mm[2][1] - mm[1][1] * mm[2][0]))
            / det;
    }
    let mut t = BasisTable::default();
    el.tabulate(&[xi], 0, &mut t).unwrap();
    sp.cell_nodes(c)
        .iter()
        .enumerate()
        .map(|(i, &n)| t.value(0, i) * u[n as usize])
        .sum()
}

/// D-078 in 3D: one coarse hex next to four fine ones (2:1 across the face
/// x = 2), and one coarse tet under four fine ones (2:1 across z = 0). The
/// constrained field is continuous across the hanging face for orders 1
/// to 3 and any point numbering (every orientation code).
#[test]
fn hanging_faces_give_a_continuous_field_in_3d() {
    // Hexes.
    let mut pts: Vec<[f64; 3]> = vec![];
    for k in [0.0, 2.0] {
        for j in [0.0, 2.0] {
            pts.push([0.0, j, k]);
        }
    }
    for x in [2.0, 3.0] {
        for k in 0..3 {
            for j in 0..3 {
                pts.push([x, j as f64, k as f64]);
            }
        }
    }
    let at = |x: f64, y: f64, z: f64| -> i32 {
        pts.iter()
            .position(|p| p[0] == x && p[1] == y && p[2] == z)
            .unwrap() as i32
    };
    let mut conn = vec![];
    for v in 0..8 {
        let (i, j, k) = (v & 1, (v >> 1) & 1, v >> 2);
        conn.push(at(2.0 * i as f64, 2.0 * j as f64, 2.0 * k as f64));
    }
    for (j0, k0) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        for v in 0..8 {
            let (i, j, k) = (v & 1, (v >> 1) & 1, v >> 2);
            conn.push(at(2.0 + i as f64, (j0 + j) as f64, (k0 + k) as f64));
        }
    }
    // Tets: the coarse one below z = 0, four fine ones above sharing an apex.
    let tpts: Vec<[f64; 3]> = vec![
        [0., 0., 0.],
        [2., 0., 0.],
        [0., 2., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0.4, 0.4, -2.],
        [0.4, 0.4, 1.],
    ];
    let pos_tet = |t: [i32; 4]| -> [i32; 4] {
        let p = |i: i32| tpts[i as usize];
        let s = |a: [f64; 3], b: [f64; 3]| [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let (u, v, w) = (
            s(p(t[0]), p(t[1])),
            s(p(t[0]), p(t[2])),
            s(p(t[0]), p(t[3])),
        );
        let det = u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0]);
        if det > 0.0 {
            t
        } else {
            [t[1], t[0], t[2], t[3]]
        }
    };
    let mut tconn = vec![];
    for t in [
        [0, 1, 2, 6],
        [0, 3, 5, 7],
        [3, 1, 4, 7],
        [5, 4, 2, 7],
        [3, 4, 5, 7],
    ] {
        tconn.extend(pos_tet(t));
    }

    with_ctx(2, move |ctx| {
        for seed in [0u64, 3, 11] {
            // Hexes: compare the coarse cell 0 with the fine cell holding (y, z).
            let m = mesh(3, &pts, "hex8", &conn, true, seed);
            let topo = Topology::new(m.clone());
            let hf = topo.hanging_faces(ctx).unwrap();
            assert_eq!(hf.len(), 1, "one hanging quad face");
            assert_eq!(hf[0].children.len(), 4);
            assert_eq!(hf[0].vertices.len(), 5, "four midpoints and the centre");
            for order in 1..=3u8 {
                let sp = space(ctx, m.clone(), order, true);
                let u = constrained_random(&sp, seed + order as u64);
                for s in 0..=8 {
                    for t in 0..=8 {
                        let (y, z) = (2.0 * s as f64 / 8.0, 2.0 * t as f64 / 8.0);
                        let fine = 1 + usize::from(y > 1.0) + 2 * usize::from(z > 1.0);
                        let a = field_at(&sp, &u, 0, [2.0, y, z]);
                        let b = field_at(&sp, &u, fine, [2.0, y, z]);
                        assert!(
                            (a - b).abs() < 1e-10,
                            "hex P{order} seed {seed} ({y}, {z}): {a} vs {b}"
                        );
                    }
                }
            }
            // Tets.
            let m = mesh(3, &tpts, "tet4", &tconn, true, seed);
            let topo = Topology::new(m.clone());
            let hf = topo.hanging_faces(ctx).unwrap();
            assert_eq!(hf.len(), 1, "one hanging triangle face");
            assert_eq!(hf[0].vertices.len(), 3);
            for order in 1..=3u8 {
                let sp = space(ctx, m.clone(), order, true);
                let u = constrained_random(&sp, seed + 7 * order as u64);
                for s in 0..=6 {
                    for t in 0..=6 - s {
                        let (x, y) = (2.0 * s as f64 / 6.0, 2.0 * t as f64 / 6.0);
                        // The fine tet whose base triangle holds (x, y).
                        let fine = if x >= 1.0 {
                            2
                        } else if y >= 1.0 {
                            3
                        } else if x + y <= 1.0 {
                            1
                        } else {
                            4
                        };
                        let a = field_at(&sp, &u, 0, [x, y, 0.0]);
                        let b = field_at(&sp, &u, fine, [x, y, 0.0]);
                        assert!(
                            (a - b).abs() < 1e-10,
                            "tet P{order} seed {seed} ({x}, {y}): {a} vs {b}"
                        );
                    }
                }
            }
        }
    });
}

/// Small cells far from the origin: their coordinates have few digits left
/// for the place in a cell.
#[test]
fn transfer_finds_the_cells_far_from_the_origin() {
    with_ctx(1, |ctx| {
        for (at, h) in [(1000.1, 1.0 / 60.0), (1e6, 0.01), (1e-7, 1e-9)] {
            let quads = |n: usize| {
                let (h, k) = (2.0 * h / n as f64, n + 1);
                let x = |i: usize| at + h * i as f64;
                let pts: Vec<[f64; 3]> = (0..k * k).map(|i| [x(i % k), x(i / k), 0.0]).collect();
                let c = |i: usize| [0, 1, k, k + 1].map(|d| (i % n + k * (i / n) + d) as i32);
                let conn: Vec<i32> = (0..n * n).flat_map(c).collect();
                mesh(2, &pts, "quad4", &conn, false, 0)
            };
            let coarse = space(ctx, quads(1), 1, false);
            let fine = space(ctx, quads(2), 1, false);
            let f = |x: &[f64; 3], o: &mut [f64]| o[0] = (x[0] - at) / h - 2.0 * (x[1] - at) / h;
            let u = coarse.interpolate(ctx, &f).unwrap();
            let map = CellMap {
                kind: CellMapKind::Refine,
                parent: vec![0; 4],
            };
            let v = fine.transfer_mapped(ctx, &coarse, &u, &map).unwrap();
            for (a, b) in v.iter().zip(fine.interpolate(ctx, &f).unwrap()) {
                assert!((a - b).abs() < 1e-5, "at {at}: {a} vs {b}");
            }
        }
    });
}

/// A point a little outside takes the field of its cell, continued; the
/// strict transfer refuses it.
#[test]
fn transfer_near_reaches_a_boundary_that_moved() {
    with_ctx(1, |ctx| {
        let quad = |top: f64| {
            let pts = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, top, 0.0]];
            mesh(2, &pts, "quad4", &[0, 1, 2, 3], false, 0)
        };
        let old = space(ctx, quad(1.0), 1, false);
        let new = space(ctx, quad(1.2), 1, false);
        let f = |x: &[f64; 3], o: &mut [f64]| o[0] = 1.0 + 2.0 * x[1];
        let u = old.interpolate(ctx, &f).unwrap();
        let map = CellMap {
            kind: CellMapKind::Refine,
            parent: vec![0],
        };
        assert!(new.transfer_mapped(ctx, &old, &u, &map).is_err());
        assert!(new.transfer_near(ctx, &old, &u, &map, 0.1).is_err());
        let v = new.transfer_near(ctx, &old, &u, &map, 0.5).unwrap();
        for (a, b) in v.iter().zip(new.interpolate(ctx, &f).unwrap()) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    });
}

/// One hex on [0,2]^3 and its eight children (the 2x2x2 grid).
fn coarse_and_fine(seed: u64) -> (Arc<Mesh>, Arc<Mesh>) {
    let (pts, id) = grid_points([1, 1, 1]);
    let pts: Vec<[f64; 3]> = pts.iter().map(|p| p.map(|v| 2.0 * v)).collect();
    let conn: Vec<i32> = (0..8)
        .map(|i| id(i & 1, (i >> 1) & 1, (i >> 2) & 1))
        .collect();
    (mesh(3, &pts, "hex8", &conn, false, 0), hex_mesh(2, seed))
}

#[test]
fn transfer_through_a_cell_map_refines_and_coarsens_exactly() {
    with_ctx(2, |ctx| {
        let f = |x: &[f64; 3], o: &mut [f64]| o[0] = 1.0 + x[0] * x[0] - 0.5 * x[1] * x[2] + x[2];
        for seed in [0, 5, 13] {
            let (cm, fm) = coarse_and_fine(seed);
            let coarse = space(ctx, cm, 2, true);
            let fine = space(ctx, fm, 2, true);
            let uc = coarse.interpolate(ctx, &f).unwrap();
            let want = fine.interpolate(ctx, &f).unwrap();
            let refine = CellMap {
                kind: CellMapKind::Refine,
                parent: vec![0; 8],
            };
            let uf = fine.transfer_mapped(ctx, &coarse, &uc, &refine).unwrap();
            for (a, b) in uf.iter().zip(&want) {
                assert!((a - b).abs() < 1e-11, "seed {seed}: {a} vs {b}");
            }
            let coarsen = CellMap {
                kind: CellMapKind::Coarsen,
                parent: vec![0; 8],
            };
            let back = coarse.transfer_mapped(ctx, &fine, &uf, &coarsen).unwrap();
            for (a, b) in back.iter().zip(&uc) {
                assert!((a - b).abs() < 1e-11, "seed {seed}: {a} vs {b}");
            }
            // Different meshes need the map; a wrong map is refused.
            assert_eq!(
                fine.transfer(ctx, &coarse, &uc).unwrap_err().code(),
                codes::SPACE_CELL_MAP
            );
            let short = CellMap {
                kind: CellMapKind::Refine,
                parent: vec![0; 7],
            };
            assert_eq!(
                fine.transfer_mapped(ctx, &coarse, &uc, &short)
                    .unwrap_err()
                    .code(),
                codes::SPACE_CELL_MAP
            );
        }
        // A point outside every mapped cell: map the fine mesh onto a
        // coarse cell that does not contain it.
        let (cm, _) = coarse_and_fine(0);
        let small = space(ctx, hex_mesh(1, 0), 1, false);
        let coarse = space(ctx, cm, 1, false);
        let u = coarse.interpolate(ctx, &f).unwrap();
        let e = small
            .transfer_mapped(
                ctx,
                &coarse,
                &u,
                &CellMap {
                    kind: CellMapKind::Refine,
                    parent: vec![0],
                },
            )
            .unwrap();
        assert_eq!(e.len(), 8, "[0,1]^3 lies inside [0,2]^3");
        let big = space(ctx, hex_mesh(2, 0), 1, false);
        let e = small
            .transfer_mapped(
                ctx,
                &big,
                &big.interpolate(ctx, &f).unwrap(),
                &CellMap {
                    kind: CellMapKind::Refine,
                    parent: vec![7],
                },
            )
            .unwrap_err();
        assert_eq!(e.code(), codes::SPACE_CELL_MAP);
        assert!(
            e.to_string().contains("lies in none of the old cells"),
            "{e}"
        );
    });
}

/// The basis on polygons (D-021): one at its vertex and zero at the others,
/// linear along the sides, exact for linear functions; its derivatives are
/// those of the values.
#[test]
fn polygons_have_a_nodal_basis() {
    let reg = RefCellRegistry::builtin();
    for n in [3, 4, 5, 6, 9] {
        let cell = reg.get(reg.resolve(&format!("polygon{n}")).unwrap().0);
        let el = crate::Polygonal::on(cell.clone(), 1).unwrap();
        assert!(crate::Polygonal::on(cell.clone(), 2).is_err());
        let mut t = BasisTable::default();
        el.tabulate(&cell.vertices, 0, &mut t).unwrap();
        for q in 0..n {
            for i in 0..n {
                let want = f64::from(u8::from(q == i));
                assert!((t.value(q, i) - want).abs() < 1e-13, "{n}: {q} {i}");
            }
        }
        // A third along side 0, and a point inside with neighbours.
        let (a, b) = (cell.vertices[0], cell.vertices[1]);
        let side = [0, 1, 2].map(|d| (2.0 * a[d] + b[d]) / 3.0);
        let e = 1e-5;
        let x = [0.21, -0.13, 0.0];
        let pts = [
            side,
            x,
            [x[0] + e, x[1], 0.0],
            [x[0] - e, x[1], 0.0],
            [x[0], x[1] + e, 0.0],
            [x[0], x[1] - e, 0.0],
        ];
        el.tabulate(&pts, 2, &mut t).unwrap();
        for i in 0..n {
            let want = [2.0 / 3.0, 1.0 / 3.0].get(i).copied().unwrap_or(0.0);
            assert!((t.value(0, i) - want).abs() < 1e-13);
            for a in 0..2 {
                let (p, m) = (2 + 2 * a, 3 + 2 * a);
                let d = (t.value(p, i) - t.value(m, i)) / (2.0 * e);
                assert!((d - t.deriv(1, i, a)).abs() < 1e-8);
                for b in 0..2 {
                    let d = (t.deriv(p, i, b) - t.deriv(m, i, b)) / (2.0 * e);
                    assert!((d - t.second(1, i, b, a)).abs() < 1e-8);
                }
            }
        }
        for (q, p) in pts.iter().enumerate() {
            for (d, x) in p.iter().enumerate().take(2) {
                let s: f64 = (0..n).map(|i| t.value(q, i) * cell.vertices[i][d]).sum();
                assert!((s - x).abs() < 1e-13);
            }
        }
    }
}

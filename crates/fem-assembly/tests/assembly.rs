#![allow(clippy::result_large_err, clippy::needless_range_loop)]

use std::sync::Arc;

use fem_assembly::*;
use fem_form::{
    CellBatch, KernelNeeds, LocalKernel, LocalOut, MeasureKind, OutKind, RefKernel, Symbols,
    parse_form,
};
use fem_ids::codes;
use fem_mesh::{Mesh, RefCellRegistry, Topology};
use fem_pxf::{DType, PxfBuilder, types};
use fem_runtime::{Runtime, RuntimeConfig, TaskCtx, TaskMode, TaskSpec};
use fem_shm::{Allocator, NoopHook};
use fem_space::{Constraints, DefaultSpace, Element, FunctionSpace, Lagrange};
use fem_units::Unit;
use serde_json::json;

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
}

/// Unit square of nx x ny quads; boundary lines tagged 1 left, 2 right,
/// 3 bottom, 4 top. `jitter` moves interior points; `seed` shuffles the
/// point numbering.
fn square(nx: usize, ny: usize, jitter: f64, seed: u64) -> Arc<Mesh> {
    let a = Allocator::new(Arc::new(NoopHook));
    let reg = RefCellRegistry::builtin();
    let id = |i: usize, j: usize| (j * (nx + 1) + i) as i32;
    let mut rng = Rng(seed.max(1));
    let mut pts = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            let (mut x, mut y) = (i as f64 / nx as f64, j as f64 / ny as f64);
            if i > 0 && i < nx && j > 0 && j < ny {
                x += jitter * (rng.next() - 0.5) / nx as f64;
                y += jitter * (rng.next() - 0.5) / ny as f64;
            }
            pts.push([x, y, 0.0]);
        }
    }
    let n = pts.len();
    let mut perm: Vec<usize> = (0..n).collect();
    if seed != 0 {
        for i in (1..n).rev() {
            let j = (rng.next() * (i + 1) as f64) as usize;
            perm.swap(i, j.min(i));
        }
    }
    let mut new_of = vec![0i32; n];
    for (k, &o) in perm.iter().enumerate() {
        new_of[o] = k as i32;
    }
    let m = |p: i32| new_of[p as usize];
    let mut conn = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            conn.extend([id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j + 1)].map(m));
        }
    }
    let (mut fconn, mut ftags) = (Vec::new(), Vec::new());
    for j in 0..ny {
        fconn.extend([m(id(0, j)), m(id(0, j + 1))]);
        ftags.push(1);
        fconn.extend([m(id(nx, j)), m(id(nx, j + 1))]);
        ftags.push(2);
    }
    for i in 0..nx {
        fconn.extend([m(id(i, 0)), m(id(i + 1, 0))]);
        ftags.push(3);
        fconn.extend([m(id(i, ny)), m(id(i + 1, ny))]);
        ftags.push(4);
    }
    let meta = json!({
        "dim": 2, "gdim": 2, "node_ordering": "pxf-1",
        "cell_blocks": [{"cell_type": "quad4", "order": 1}],
        "facet_blocks": [{"cell_type": "line2"}],
        "tag_names": {"1": "left", "2": "right", "3": "bottom", "4": "top"},
    });
    let mut b = PxfBuilder::of::<types::Mesh>(&a, meta);
    let p = b
        .array(
            "points",
            DType::F64,
            &[n, 3],
            Some(Unit::parse("m").unwrap()),
        )
        .unwrap();
    let c = b
        .array("blocks/0/connectivity", DType::I32, &[nx * ny, 4], None)
        .unwrap();
    let fc = b
        .array("facets/0/connectivity", DType::I32, &[ftags.len(), 2], None)
        .unwrap();
    let ft = b
        .array("facets/0/tags", DType::I32, &[ftags.len()], None)
        .unwrap();
    let flat: Vec<f64> = perm.iter().flat_map(|&o| pts[o]).collect();
    b.fill_from(p, &flat).unwrap();
    b.fill_from(c, &conn).unwrap();
    b.fill_from(fc, &fconn).unwrap();
    b.fill_from(ft, &ftags).unwrap();
    Arc::new(Mesh::from_pxf(b.finish().unwrap(), &reg).unwrap())
}

fn space(ctx: &TaskCtx, m: Arc<Mesh>, order: u8) -> FunctionSpace {
    let cell = m.blocks()[0].refcell().unwrap().clone();
    let el: Arc<dyn Element> = Arc::new(Lagrange::on(cell, order).unwrap());
    FunctionSpace::build(
        ctx,
        Arc::new(Topology::new(m)),
        vec![el],
        Arc::new(DefaultSpace { renumber: false }),
        Unit::ONE,
    )
    .unwrap()
}

fn symbols() -> Symbols {
    let mut s = Symbols::new(2, 2);
    s.length_unit = Unit::ONE;
    s.trial("u", 1, Unit::ONE)
        .test("v", "u")
        .coefficient("f", 1, Unit::ONE)
        .coefficient("c", 2, Unit::ONE);
    s
}

fn kernel(src: &str, out: OutKind) -> RefKernel {
    let f = parse_form(src, &symbols()).unwrap();
    RefKernel::new(&f, &[0], out).unwrap()
}

fn integral<'a>(
    k: &'a dyn LocalKernel,
    sp: &'a FunctionSpace,
    coeffs: &'a [CoeffSource<'a>],
    scale: f64,
) -> Integral<'a> {
    Integral {
        kernel: k,
        compiled: &[],
        test: sp,
        trial: Some(sp),
        coeffs,
        scale,
        time: 0.0,
        degree: None,
        place: Default::default(),
        rules: None,
    }
}

/// Dense LU with partial pivoting.
fn solve(a: &CsrMatrix, b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut m = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            m[r * n + c] = a.get(r, c);
        }
    }
    let mut x = b.to_vec();
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| m[i * n + k].abs().total_cmp(&m[j * n + k].abs()))
            .unwrap();
        for c in 0..n {
            m.swap(k * n + c, p * n + c);
        }
        x.swap(k, p);
        for i in k + 1..n {
            let f = m[i * n + k] / m[k * n + k];
            for c in k..n {
                m[i * n + c] -= f * m[k * n + c];
            }
            x[i] -= f * x[k];
        }
    }
    for k in (0..n).rev() {
        let s: f64 = (k + 1..n).map(|c| m[k * n + c] * x[c]).sum();
        x[k] = (x[k] - s) / m[k * n + k];
    }
    x
}

fn dirichlet(sp: &FunctionSpace, on: impl Fn([f64; 3]) -> Option<f64>) -> Constraints {
    let mut c = Constraints::new();
    for (d, &x) in sp.dofmap().dof_coords().unwrap().iter().enumerate() {
        if let Some(g) = on(x) {
            c.push(d as i32, &[], Some(g));
        }
    }
    c
}

/// Poisson -lap u = 1, u = 0 left and right: Q1 is nodally exact, u = x(1-x)/2.
fn poisson(cores: usize, jitter: f64, seed: u64) -> (CsrMatrix, Vec<f64>, Vec<[f64; 3]>) {
    with_ctx(cores, move |ctx| {
        let sp = space(ctx, square(8, 6, jitter, seed), 1);
        let bc = dirichlet(&sp, |x| (x[0] < 1e-12 || x[0] > 1.0 - 1e-12).then_some(0.0));
        let plan = AssemblyPlan::new(ctx, &sp, MeasureKind::Dx, &[], Some(&bc), 7).unwrap();
        assert!(plan.colours.len() > 1);
        let pat = Arc::new(sparsity(&sp, &sp, &[&plan], Some(&bc)).unwrap());
        let ka = kernel("inner(grad(u), grad(v))*dx", OutKind::Matrix);
        let kb = kernel("f*v*dx", OutKind::Vector);
        let one = [1.0];
        let cf = [CoeffSource::Constant(&one)];
        let (a, b) = assemble_system(
            ctx,
            &pat,
            &[(&plan, integral(&ka, &sp, &[], 1.0))],
            &[(&plan, integral(&kb, &sp, &cf, 1.0))],
            Some(&bc),
        )
        .unwrap();
        (a, b, sp.dofmap().dof_coords().unwrap().to_vec())
    })
}

#[test]
fn poisson_is_exact_and_bit_identical_across_threads() {
    let (a, b, x) = poisson(1, 0.0, 0);
    let u = solve(&a, &b);
    for (ui, xi) in u.iter().zip(&x) {
        let want = xi[0] * (1.0 - xi[0]) / 2.0;
        assert!((ui - want).abs() < 1e-12, "{ui} vs {want} at {xi:?}");
    }
    // A distorted mesh with shuffled numbering, 1, 2 and 16 threads.
    let r1 = poisson(1, 0.4, 7);
    for cores in [2, 16] {
        let r = poisson(cores, 0.4, 7);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&r.0.data), bits(&r1.0.data), "{cores} threads");
        assert_eq!(bits(&r.1), bits(&r1.1), "{cores} threads");
        assert_eq!(r.0.pattern, r1.0.pattern);
    }
}

#[test]
fn combination_action_and_scalar() {
    with_ctx(4, |ctx| {
        let sp = space(ctx, square(5, 4, 0.3, 3), 2);
        let plan = AssemblyPlan::new(ctx, &sp, MeasureKind::Dx, &[], None, 0).unwrap();
        let pat = Arc::new(sparsity(&sp, &sp, &[&plan], None).unwrap());
        let kk = kernel("inner(grad(u), grad(v))*dx", OutKind::Matrix);
        let km = kernel("u*v*dx", OutKind::Matrix);
        let k = assemble_matrix(ctx, &pat, &[(&plan, integral(&kk, &sp, &[], 1.0))], None).unwrap();
        let m = assemble_matrix(ctx, &pat, &[(&plan, integral(&km, &sp, &[], 1.0))], None).unwrap();
        let c = assemble_combination(
            ctx,
            &pat,
            &[
                (&plan, integral(&kk, &sp, &[], 2.0)),
                (&plan, integral(&km, &sp, &[], -3.0)),
            ],
            None,
        )
        .unwrap();
        for i in 0..c.data.len() {
            assert!((c.data[i] - (2.0 * k.data[i] - 3.0 * m.data[i])).abs() < 1e-12);
        }
        // Area from the mass matrix; the stiffness kills constants.
        let ones = vec![1.0; sp.num_dofs()];
        let area: f64 = m.matvec(&ones).iter().sum();
        assert!((area - 1.0).abs() < 1e-12, "{area}");
        assert!(k.matvec(&ones).iter().all(|v| v.abs() < 1e-11));

        // Matrix-free action, with Dirichlet and a master constraint.
        let mut bc = dirichlet(&sp, |x| (x[1] < 1e-12).then_some(0.5));
        bc.push(40, &[(41, 0.5), (42, 0.5)], Some(0.1));
        bc.push(41, &[(43, 2.0)], None); // a chain: 40 -> 41 -> 43
        let plan = AssemblyPlan::new(ctx, &sp, MeasureKind::Dx, &[], Some(&bc), 5).unwrap();
        let pat = Arc::new(sparsity(&sp, &sp, &[&plan], Some(&bc)).unwrap());
        let a = assemble_matrix(
            ctx,
            &pat,
            &[(&plan, integral(&kk, &sp, &[], 1.0))],
            Some(&bc),
        )
        .unwrap();
        let x: Vec<f64> = (0..sp.num_dofs())
            .map(|i| (i as f64 * 0.37).sin())
            .collect();
        let y = apply_action(ctx, &[(&plan, integral(&kk, &sp, &[], 1.0))], &x, Some(&bc)).unwrap();
        for (p, q) in y.iter().zip(a.matvec(&x)) {
            assert!((p - q).abs() < 1e-12, "{p} vs {q}");
        }

        // A scalar kernel: the area again.
        let area = assemble_scalar(
            ctx,
            &[(
                &AssemblyPlan::new(ctx, &sp, MeasureKind::Dx, &[], None, 3).unwrap(),
                Integral {
                    kernel: &Area::new(),
                    compiled: &[],
                    test: &sp,
                    trial: None,
                    coeffs: &[],
                    scale: 1.0,
                    time: 0.0,
                    degree: None,
                    place: Default::default(),
                    rules: None,
                },
            )],
        )
        .unwrap();
        assert!((area - 1.0).abs() < 1e-13);
    });
}

/// `T^T K T u_f = T^T (b - K g)` by hand, against folding during assembly.
#[test]
fn folded_constraints_match_the_reduced_system() {
    with_ctx(2, |ctx| {
        let sp = space(ctx, square(4, 3, 0.2, 5), 1);
        let n = sp.num_dofs();
        let mut bc = dirichlet(&sp, |x| (x[0] < 1e-12).then_some(x[1] * 0.3 + 0.2));
        let free_dofs: Vec<usize> = (0..n).filter(|&d| !bc.rows.contains(&(d as i32))).collect();
        let (s1, s2, m1, m2) = (free_dofs[2], free_dofs[5], free_dofs[3], free_dofs[7]);
        bc.push(
            s1 as i32,
            &[(m1 as i32, 0.25), (m2 as i32, 0.75)],
            Some(0.05),
        );
        bc.push(s2 as i32, &[(s1 as i32, -1.0)], None);
        let plan = AssemblyPlan::new(ctx, &sp, MeasureKind::Dx, &[], Some(&bc), 4).unwrap();
        let pat = Arc::new(sparsity(&sp, &sp, &[&plan], Some(&bc)).unwrap());
        let kb = kernel("f*v*dx", OutKind::Vector);
        let fx = |x: &[f64], _t: f64, out: &mut [f64]| out[0] = 1.0 + x[0] * x[1];
        let cf = [CoeffSource::Function { size: 1, f: &fx }];
        let ka2 = parse_form("inner(grad(u), grad(v))*dx + u*v*dx", &symbols()).unwrap();
        let ka = RefKernel::new(&ka2, &[0, 1], OutKind::Matrix).unwrap();
        let (a, b) = assemble_system(
            ctx,
            &pat,
            &[(&plan, integral(&ka, &sp, &[], 1.0))],
            &[(&plan, integral(&kb, &sp, &cf, 1.0))],
            Some(&bc),
        )
        .unwrap();
        let mut u = solve(&a, &b);
        distribute(&bc, &mut u).unwrap();

        // Unconstrained K and b, then T by hand.
        let plan0 = AssemblyPlan::new(ctx, &sp, MeasureKind::Dx, &[], None, 0).unwrap();
        let pat0 = Arc::new(sparsity(&sp, &sp, &[&plan0], None).unwrap());
        let (k, f) = assemble_system(
            ctx,
            &pat0,
            &[(&plan0, integral(&ka, &sp, &[], 1.0))],
            &[(&plan0, integral(&kb, &sp, &cf, 1.0))],
            None,
        )
        .unwrap();
        let free: Vec<usize> = (0..n).filter(|&d| !bc.rows.contains(&(d as i32))).collect();
        let col = |d: usize| free.iter().position(|&x| x == d);
        // u = T u_f + g
        let nf = free.len();
        let mut t = vec![0.0; n * nf];
        let mut g = vec![0.0; n];
        for &d in &free {
            t[d * nf + col(d).unwrap()] = 1.0;
        }
        let row = |d: usize| bc.rows.iter().position(|&r| r as usize == d).unwrap();
        let mut resolve: Vec<Option<(Vec<f64>, f64)>> = vec![None; n];
        fn res(
            d: usize,
            bc: &Constraints,
            row: &dyn Fn(usize) -> usize,
            col: &dyn Fn(usize) -> Option<usize>,
            nf: usize,
            memo: &mut Vec<Option<(Vec<f64>, f64)>>,
        ) -> (Vec<f64>, f64) {
            if let Some(c) = col(d) {
                let mut v = vec![0.0; nf];
                v[c] = 1.0;
                return (v, 0.0);
            }
            if let Some(r) = &memo[d] {
                return r.clone();
            }
            let (_, cols, vals) = bc.row(row(d));
            let mut v = vec![0.0; nf];
            let mut g = bc.rhs.as_ref().unwrap()[row(d)];
            for (&m, &a) in cols.iter().zip(vals) {
                let (vm, gm) = res(m as usize, bc, row, col, nf, memo);
                for i in 0..nf {
                    v[i] += a * vm[i];
                }
                g += a * gm;
            }
            memo[d] = Some((v.clone(), g));
            (v, g)
        }
        for &d in &bc.rows {
            let (v, gd) = res(d as usize, &bc, &row, &col, nf, &mut resolve);
            t[d as usize * nf..(d as usize + 1) * nf].copy_from_slice(&v);
            g[d as usize] = gd;
        }
        let kg = k.matvec(&g);
        let mut kr = vec![0.0; nf * nf];
        let mut br = vec![0.0; nf];
        for i in 0..nf {
            for r in 0..n {
                let tri = t[r * nf + i];
                if tri == 0.0 {
                    continue;
                }
                br[i] += tri * (f[r] - kg[r]);
                for c in 0..n {
                    let kc = k.get(r, c);
                    if kc == 0.0 {
                        continue;
                    }
                    for j in 0..nf {
                        kr[i * nf + j] += tri * kc * t[c * nf + j];
                    }
                }
            }
        }
        // Solve densely.
        let mut ip = vec![0i64];
        let mut ix = vec![];
        for _ in 0..nf {
            ix.extend(0..nf as i32);
            ip.push(ix.len() as i64);
        }
        let dense = CsrMatrix {
            pattern: Arc::new(Pattern {
                rows: nf,
                cols: nf,
                indptr: ip,
                indices: ix,
                key: fem_ids::Hash256([0; 32]),
            }),
            data: kr,
        };
        let uf = solve(&dense, &br);
        for d in 0..n {
            let want: f64 = (0..nf).map(|j| t[d * nf + j] * uf[j]).sum::<f64>() + g[d];
            assert!((u[d] - want).abs() < 1e-11, "dof {d}: {} vs {want}", u[d]);
        }
        // The split form drops constrained rows and columns.
        let red = reduced_system(&a, Some(&b), &bc).unwrap();
        assert_eq!(red.free.len(), nf);
        let ur = solve(&red.kff, &red.rhs);
        for (i, &d) in red.free.iter().enumerate() {
            assert!((ur[i] - u[d as usize]).abs() < 1e-11);
        }
    });
}

#[test]
fn boundary_and_interior_facets() {
    with_ctx(3, |ctx| {
        let sp = space(ctx, square(4, 2, 0.0, 11), 1);
        let kv = kernel("f*v*ds", OutKind::Vector);
        let one = [1.0];
        let cf = [CoeffSource::Constant(&one)];
        let sum = |tags: &[i32], k: &dyn LocalKernel, c: &[CoeffSource<'_>]| -> f64 {
            let p = AssemblyPlan::new(ctx, &sp, MeasureKind::Ds, tags, None, 0).unwrap();
            let b = assemble_vector(ctx, &[(&p, integral(k, &sp, c, 1.0))], None).unwrap();
            b.iter().sum()
        };
        assert!((sum(&[], &kv, &cf) - 4.0).abs() < 1e-13);
        assert!((sum(&[1], &kv, &cf) - 1.0).abs() < 1e-13);
        assert!((sum(&[3, 4], &kv, &cf) - 2.0).abs() < 1e-13);
        // Outward normals: c . n with c = (1, 0).
        let kn = kernel("dot(c, n)*v*ds", OutKind::Vector);
        let cx = [1.0, 0.0];
        let cc = [CoeffSource::Constant(&cx)];
        assert!((sum(&[2], &kn, &cc) - 1.0).abs() < 1e-13);
        assert!((sum(&[1], &kn, &cc) + 1.0).abs() < 1e-13);
        assert!(sum(&[], &kn, &cc).abs() < 1e-13);

        // Interior facets: total length 3 + 1, and no jump of a continuous field.
        let pi = AssemblyPlan::new(ctx, &sp, MeasureKind::DS, &[], None, 2).unwrap();
        assert_eq!(pi.len(), 3 * 2 + 4);
        let ka = kernel("avg(v)*dS", OutKind::Vector);
        let b = assemble_vector(ctx, &[(&pi, integral(&ka, &sp, &[], 1.0))], None).unwrap();
        assert!((b.iter().sum::<f64>() - 4.0).abs() < 1e-13);
        let kj = kernel("jump(u)*jump(v)*dS", OutKind::Matrix);
        let pat = Arc::new(sparsity(&sp, &sp, &[&pi], None).unwrap());
        let a = assemble_matrix(ctx, &pat, &[(&pi, integral(&kj, &sp, &[], 1.0))], None).unwrap();
        assert!(
            a.data.iter().all(|v| v.abs() < 1e-13),
            "continuous spaces have no jumps"
        );
        // A discontinuous field (one cell's indicator through a field
        // coefficient on a DG-like vector) still sees no jump in v here,
        // so check a coefficient jump instead.
        let kf = kernel("jump(f)*avg(v)*dS", OutKind::Vector);
        let lin: Vec<f64> = sp
            .dofmap()
            .dof_coords()
            .unwrap()
            .iter()
            .map(|x| 1.0 + 2.0 * x[0] + 3.0 * x[1])
            .collect();
        let fc = [CoeffSource::Field {
            space: &sp,
            values: &lin,
        }];
        let b = assemble_vector(ctx, &[(&pi, integral(&kf, &sp, &fc, 1.0))], None).unwrap();
        assert!(b.iter().all(|v| v.abs() < 1e-13));
        let kf = kernel("avg(f)*avg(v)*dS", OutKind::Vector);
        let b = assemble_vector(ctx, &[(&pi, integral(&kf, &sp, &fc, 1.0))], None).unwrap();
        // int over interior edges of 1 + 2x + 3y: x = 1/4, 1/2, 3/4 (y in [0,1]) and y = 1/2.
        let want = (1.0 + 0.5 + 1.5) + (1.0 + 1.0 + 1.5) + (1.0 + 1.5 + 1.5) + (1.0 + 1.0 + 1.5);
        assert!(
            (b.iter().sum::<f64>() - want).abs() < 1e-12,
            "{}",
            b.iter().sum::<f64>()
        );
    });
}

#[test]
fn errors_are_reported() {
    with_ctx(2, |ctx| {
        let sp = space(ctx, square(3, 3, 0.0, 0), 1);
        // Measure mismatch: a dx kernel on a ds plan.
        let p = AssemblyPlan::new(ctx, &sp, MeasureKind::Ds, &[], None, 0).unwrap();
        let km = kernel("u*v*dx", OutKind::Matrix);
        let pat = Arc::new(sparsity(&sp, &sp, &[&p], None).unwrap());
        let e =
            assemble_matrix(ctx, &pat, &[(&p, integral(&km, &sp, &[], 1.0))], None).unwrap_err();
        assert_eq!(e.code(), codes::ASSEMBLY_SPACE_MISMATCH);
        // A pattern from boundary facets misses interior couplings.
        let px = AssemblyPlan::new(ctx, &sp, MeasureKind::Dx, &[], None, 0).unwrap();
        let e =
            assemble_matrix(ctx, &pat, &[(&px, integral(&km, &sp, &[], 1.0))], None).unwrap_err();
        assert_eq!(e.code(), codes::ASSEMBLY_PATTERN_MISS);
        // Non-finite values are caught.
        let kb = kernel("f*v*dx", OutKind::Vector);
        let nan = [f64::NAN];
        let e = assemble_vector(
            ctx,
            &[(&px, integral(&kb, &sp, &[CoeffSource::Constant(&nan)], 1.0))],
            None,
        )
        .unwrap_err();
        assert_eq!(e.code(), codes::ASSEMBLY_NONFINITE);
    });
}

/// Area of each cell: a hand-written scalar kernel.
struct Area(KernelNeeds);
impl Area {
    fn new() -> Area {
        Area(KernelNeeds {
            measure: MeasureKind::Dx,
            out: OutKind::Scalar,
            fields: vec![],
            test: None,
            trial: None,
            basis_derivs: false,
            coefficients: vec![],
            geom: Default::default(),
            qp_state: None,
            ext_ops: vec![],
        })
    }
}
impl LocalKernel for Area {
    fn needs(&self) -> &KernelNeeds {
        &self.0
    }
    fn eval(&self, b: &CellBatch, out: LocalOut) -> fem_form::Result<()> {
        let LocalOut::Scalar(o) = out else {
            unreachable!()
        };
        for c in 0..b.n_cells {
            o[c] = (0..b.n_qp)
                .map(|q| b.qweights[q] * b.geom.detj[c * b.n_qp + q])
                .sum();
        }
        Ok(())
    }
}

/// A quad9 whose corners are fine, folded over by its middle nodes.
#[test]
fn a_curved_cell_that_folds_over_is_an_error() {
    with_ctx(1, |ctx| {
        let build = |x: f64| {
            let a = Allocator::new(Arc::new(NoopHook));
            let meta = json!({"dim": 2, "gdim": 2, "node_ordering": "pxf-1",
                "cell_blocks": [{"cell_type": "quad9", "order": 2}]});
            let mut b = PxfBuilder::of::<types::Mesh>(&a, meta);
            let m = Some(Unit::parse("m").unwrap());
            let p = b.array("points", DType::F64, &[9, 3], m).unwrap();
            let c = b.array("blocks/0/connectivity", DType::I32, &[1, 9], None);
            let mut pts: Vec<f64> = (0..9)
                .flat_map(|i| [(i % 3) as f64 * 0.5, (i / 3) as f64 * 0.5, 0.0])
                .collect();
            pts[4 * 3] = x;
            b.fill_from(p, &pts).unwrap();
            let cell = c.and_then(|c| b.fill_from(c, &(0..9).collect::<Vec<i32>>()));
            cell.unwrap();
            let reg = RefCellRegistry::builtin();
            Arc::new(Mesh::from_pxf(b.finish().unwrap(), &reg).unwrap())
        };
        let mass = |m: Arc<Mesh>| {
            let sp = space(ctx, m, 1);
            let p = AssemblyPlan::new(ctx, &sp, MeasureKind::Dx, &[], None, 4).unwrap();
            let k = kernel("u*v*dx", OutKind::Matrix);
            let pat = Arc::new(sparsity(&sp, &sp, &[&p], None).unwrap());
            assemble_matrix(ctx, &pat, &[(&p, integral(&k, &sp, &[], 1.0))], None)
        };
        mass(build(0.6)).unwrap();
        let e = mass(build(1.3)).unwrap_err();
        assert_eq!(e.code(), codes::MESH_INVERTED_CELL, "{e}");
        assert!(e.to_string().contains("block 0, cell 0"), "{e}");
    });
}

/// Linear elasticity in 2D: `C(eps(u)) : eps(v)` with two components.
fn elasticity(ctx: &TaskCtx, sp: &FunctionSpace, block: usize) -> CsrMatrix {
    let mut s = Symbols::new(2, 2);
    s.length_unit = Unit::ONE;
    s.trial("u", 2, Unit::ONE)
        .test("v", "u")
        .coefficient("mu", 1, Unit::ONE)
        .coefficient("lmbda", 1, Unit::ONE);
    let f = "2*mu*inner(sym(grad(u)), sym(grad(v)))*dx + lmbda*div(u)*div(v)*dx";
    let f = parse_form(f, &s).unwrap();
    let k = RefKernel::new(&f, &[0, 1], OutKind::Matrix).unwrap();
    let mu = |x: &[f64], _t: f64, out: &mut [f64]| out[0] = 1.0 + x[0];
    let cf: Vec<CoeffSource> = k
        .needs()
        .coefficients
        .iter()
        .map(|c| match c.name.as_str() {
            "mu" => CoeffSource::Function { size: 1, f: &mu },
            _ => CoeffSource::Constant(&[0.7]),
        })
        .collect();
    let plan = AssemblyPlan::new(ctx, sp, MeasureKind::Dx, &[], None, block).unwrap();
    let pat = Arc::new(sparsity(sp, sp, &[&plan], None).unwrap());
    assemble_matrix(ctx, &pat, &[(&plan, integral(&k, sp, &cf, 1.0))], None).unwrap()
}

/// The matrix of a vector equation: symmetric, zero on rigid motions, and
/// the same bits on 1, 2 and 16 threads as serially.
#[test]
fn elasticity_is_bit_identical_across_threads() {
    let on = |cores: usize| {
        with_ctx(cores, |ctx| {
            let m = square(9, 7, 0.4, 13);
            let cell = m.blocks()[0].refcell().unwrap().clone();
            let el: Arc<dyn Element> = Arc::new(Lagrange::on(cell, 2).unwrap().blocked(2));
            let sp = FunctionSpace::build(
                ctx,
                Arc::new(Topology::new(m)),
                vec![el],
                Arc::new(DefaultSpace { renumber: true }),
                Unit::ONE,
            )
            .unwrap();
            let x = sp.dofmap().dof_coords().unwrap().to_vec();
            (elasticity(ctx, &sp, 5), x, sp.num_dofs())
        })
    };
    let (serial, x, n) = on(1);
    for r in 0..n {
        for c in 0..r {
            assert!((serial.get(r, c) - serial.get(c, r)).abs() < 1e-12);
        }
    }
    // Two shifts and a turn.
    let node = |d: usize| x[d * x.len() / n];
    for mode in [
        |_: [f64; 3], c: usize| if c == 0 { 1.0 } else { 0.0 },
        |_: [f64; 3], c: usize| if c == 1 { 1.0 } else { 0.0 },
        |x: [f64; 3], c: usize| if c == 0 { -x[1] } else { x[0] },
    ] {
        let u: Vec<f64> = (0..n).map(|d| mode(node(d), d % 2)).collect();
        assert!(serial.matvec(&u).iter().all(|f| f.abs() < 1e-11));
    }
    let bits = |a: &CsrMatrix| a.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for cores in [1, 2, 16] {
        let (a, _, _) = on(cores);
        assert_eq!(a.pattern, serial.pattern, "{cores} threads");
        assert_eq!(bits(&a), bits(&serial), "{cores} threads");
    }
}

/// A coarse cell beside two fine ones: with the constraints of the hanging
/// node, a solution in the space comes out exactly, linear for order 1 and
/// quadratic for order 2.
#[test]
fn a_solve_with_hanging_nodes_is_exact() {
    let a = Allocator::new(Arc::new(NoopHook));
    let meta = json!({
        "dim": 2, "gdim": 2, "node_ordering": "pxf-1", "hanging_faces": true,
        "cell_blocks": [{"cell_type": "quad4", "order": 1}],
    });
    let mut b = PxfBuilder::of::<types::Mesh>(&a, meta);
    let unit = Some(Unit::parse("m").unwrap());
    let p = b.array("points", DType::F64, &[14, 3], unit).unwrap();
    let c = b
        .array("blocks/0/connectivity", DType::I32, &[7, 4], None)
        .unwrap();
    // Three coarse cells around one that is cut in four.
    let pts = [
        [0., 0.],
        [1., 0.],
        [2., 0.], // y = 0
        [0., 1.],
        [1., 1.],
        [1.5, 1.],
        [2., 1.], // y = 1, 5 hangs
        [1., 1.5],
        [1.5, 1.5],
        [2., 1.5], // y = 1.5, 7 hangs
        [0., 2.],
        [1., 2.],
        [1.5, 2.],
        [2., 2.], // y = 2
    ];
    let flat: Vec<f64> = pts.iter().flat_map(|x| [x[0], x[1], 0.0]).collect();
    b.fill_from(p, &flat).unwrap();
    #[rustfmt::skip]
    b.fill_from(c, &[
        0, 1, 3, 4,  1, 2, 4, 6,  3, 4, 10, 11,
        4, 5, 7, 8,  5, 6, 8, 9,  7, 8, 11, 12,  8, 9, 12, 13,
    ]).unwrap();
    let m = Arc::new(Mesh::from_pxf(b.finish().unwrap(), &RefCellRegistry::builtin()).unwrap());
    with_ctx(2, move |ctx| {
        // (order, the solution, its -laplacian)
        type Exact = fn([f64; 3]) -> f64;
        let linear: Exact = |x| 0.3 + 2.0 * x[0] - x[1];
        let square: Exact = |x| x[0] * x[0] - 3.0 * x[1] * x[1] + x[0] * x[1];
        for (order, exact, load) in [(1, linear, 0.0), (2, square, 4.0)] {
            let sp = space(ctx, m.clone(), order);
            let mut bc = sp.constraints().clone();
            let hanging = bc.len();
            assert!(hanging >= 2, "order {order}: {hanging} hanging rows");
            let x = sp.dofmap().dof_coords().unwrap();
            for (d, x) in x.iter().enumerate() {
                let on = |v: f64| v < 1e-12 || v > 2.0 - 1e-12;
                if on(x[0]) || on(x[1]) {
                    bc.push(d as i32, &[], Some(exact(*x)));
                }
            }
            let plan = AssemblyPlan::new(ctx, &sp, MeasureKind::Dx, &[], Some(&bc), 0).unwrap();
            let pat = Arc::new(sparsity(&sp, &sp, &[&plan], Some(&bc)).unwrap());
            let ka = kernel("inner(grad(u), grad(v))*dx", OutKind::Matrix);
            let kb = kernel("f*v*dx", OutKind::Vector);
            let load = [load];
            let cf = [CoeffSource::Constant(&load)];
            let (a, b) = assemble_system(
                ctx,
                &pat,
                &[(&plan, integral(&ka, &sp, &[], 1.0))],
                &[(&plan, integral(&kb, &sp, &cf, 1.0))],
                Some(&bc),
            )
            .unwrap();
            let mut u = solve(&a, &b);
            distribute(&bc, &mut u).unwrap();
            for (u, x) in u.iter().zip(x) {
                assert!((u - exact(*x)).abs() < 1e-12, "order {order} at {x:?}: {u}");
            }
        }
    });
}

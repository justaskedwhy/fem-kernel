//! `function_space/1`: the global numbering and what comes with it.

use std::sync::Arc;

use fem_fixtures::MESHES;
use fem_host::space::ModuleSpace;
use fem_ids::{Category, codes};
use fem_mesh::Mesh;
use fem_schema::ErrorObject;
use fem_space::{Element, FunctionSpace, GeomTable};
use fem_units::Unit;

use super::Suite;
use super::mesh_transform::lagrange;
use crate::ctx::{
    Ctx, R, Rig, Stop, contract, difference, ensure, innermost, kernel_mesh, largest, skip, within,
};
use crate::geo::{Point, Trace, field, inside, jump, numbers, space, straight};
use crate::{Level, Test, always, problems};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.function_space.001",
        purpose: "The numbering passes the kernel's checks: ids in range, all used, shared dofs agree",
        level: Level::Basic,
        needs: always,
        expects: codes::SPACE_SHARE_MISMATCH,
        causes: "num_dofs counts components, or two cells give the dof of a shared vertex, edge or face different numbers.",
        run: valid,
    },
    Test {
        id: "conform.function_space.002",
        purpose: "A problem solves in the space, its constraints merged with the boundary conditions",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "A constraint of the space on a dof whose master is constrained to the slave, or node_coords that are not the points of the dofs.",
        run: solves,
    },
    Test {
        id: "conform.function_space.003",
        purpose: "Interpolating a linear function gives that function",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Values of splines are not their coefficients: the module's own interpolate must solve for them.",
        run: interpolates,
    },
    Test {
        id: "conform.function_space.004",
        purpose: "A field moved to a richer space on the same mesh and back is unchanged",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "transfer mixes up the two dof maps it gets, from and to.",
        run: transfers,
    },
    Test {
        id: "conform.function_space.005",
        purpose: "Fields are continuous, also across hanging faces",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "No constraint for a node on the edge of a larger cell, or weights that do not sum to one.",
        run: continuous,
    },
    Test {
        id: "conform.function_space.006",
        purpose: "The Jacobian of the module's geometry matches finite differences of its points",
        level: Level::Strict,
        needs: geometry,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The Jacobian is stored by columns: it is dx_i/dxi_a with i first.",
        run: jacobian,
    },
    Test {
        id: "conform.function_space.007",
        purpose: "Extraction turns the element functions into a global basis: independent functions that sum to one",
        level: Level::Strict,
        needs: extraction,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The extraction matrix is transposed: rows are dofs, columns element functions.",
        run: extracts,
    },
    super::perf("conform.function_space.008"),
];

fn geometry(cx: &Ctx) -> Result<(), String> {
    let ok = cx.can("provides_geometry");
    ok.then_some(()).ok_or("provides_geometry is false".into())
}

fn extraction(cx: &Ctx) -> Result<(), String> {
    match cx.capability("extraction").as_str() {
        Some("none") | None => Err("extraction is none".into()),
        _ => Ok(()),
    }
}

/// A space the module built, with the kernel it runs in.
struct Made {
    name: String,
    rig: Arc<Rig>,
    space: Arc<FunctionSpace>,
    order: u8,
}

fn build(rig: &Rig, mesh: &Arc<Mesh>, order: u8, components: usize) -> R<Arc<FunctionSpace>> {
    let b = ModuleSpace::new(rig.host.clone(), rig.id, components, Unit::ONE);
    space(rig, mesh, lagrange(mesh, order, components)?, Arc::new(b))
}

/// The spaces of the cases' problems; else of the fixture meshes the module
/// takes, at least one.
fn spaces(cx: &mut Ctx) -> R<Vec<Made>> {
    let mut out: Vec<Made> = Vec::new();
    let mut refused = None;
    for case in cx.cases.clone() {
        if case.problem.is_some() {
            let mut p = cx.problem(&case)?;
            problems::fill(&mut p, "function_space", &cx.reference(), &case.params, "");
            let made = Arc::new(cx.prepared(&p)?);
            let sys = made.engine.system()?;
            for f in &sys.fields {
                out.push(Made {
                    name: f.def.name.clone(),
                    rig: made.clone(),
                    space: f.space.clone(),
                    order: f.def.degree,
                });
            }
            continue;
        }
        let rig = Arc::new(cx.rig(&case.params)?);
        for m in MESHES.iter().filter(|m| m.cells != ["polygon"]) {
            let mesh = kernel_mesh(&m.object(&cx.alloc)?)?;
            for (order, components) in [(1, 1), (1, 2), (2, 1)] {
                match build(&rig, &mesh, order, components) {
                    Ok(space) => out.push(Made {
                        name: format!("{} with order {order}", m.name),
                        rig: rig.clone(),
                        space,
                        order,
                    }),
                    Err(Stop::Fail(e)) if refuses(&e) => refused = Some(e),
                    Err(e) => return Err(e),
                }
            }
        }
    }
    match (out.is_empty(), refused) {
        (true, Some(e)) => Err(Stop::Fail(e)),
        _ => Ok(out),
    }
}

/// The module says that the mesh or the element is not for it.
fn refuses(e: &ErrorObject) -> bool {
    let k = innermost(e).category();
    matches!(k, Category::Unsupported | Category::InvalidParams)
        || innermost(e).code.as_str() == codes::MODULE_NOT_IMPLEMENTED.0
}

fn done(cx: &mut Ctx, all: Vec<Made>) {
    let mut rigs: Vec<Arc<Rig>> = all.into_iter().map(|m| m.rig).collect();
    rigs.dedup_by(|a, b| Arc::ptr_eq(a, b));
    for r in rigs {
        if let Ok(r) = Arc::try_unwrap(r) {
            cx.done(r);
        }
    }
}

fn sample(cx: &mut Ctx) -> R {
    let all = spaces(cx)?;
    done(cx, all);
    Ok(())
}

fn valid(cx: &mut Ctx) -> R {
    // The checks are part of making a space.
    sample(cx)
}

fn solves(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-9, 1e-7);
    for case in cx.cases.clone() {
        if case.problem.is_some() {
            let mut p = cx.problem(&case)?;
            problems::fill(&mut p, "function_space", &cx.reference(), &case.params, "");
            cx.run(&p)?;
            continue;
        }
        let mut p = problems::solution("linear_2d", "tri", 4, 1);
        problems::fill(&mut p, "function_space", &cx.reference(), &case.params, "");
        let off = match cx.measure(&p, "error.l2") {
            Err(Stop::Fail(e)) if refuses(&e) => {
                return skip(format!(
                    "linear triangles are refused: {}",
                    innermost(&e).message
                ));
            }
            r => r?,
        };
        within(off, tol, || "the error of a linear solution".into())?;
    }
    Ok(())
}

fn affine(x: &Point, out: &mut [f64]) {
    for (k, o) in out.iter_mut().enumerate() {
        *o = (1.0 + k as f64) * (0.5 + 2.0 * x[0] - 3.0 * x[1] + 1.5 * x[2]);
    }
}

fn interpolate(rig: &Rig, s: &Arc<FunctionSpace>) -> R<Option<Vec<f64>>> {
    let s = s.clone();
    rig.par(move |ctx| match s.interpolate(ctx, &affine) {
        Ok(u) => Ok(Some(u)),
        Err(e) if e.code() == codes::SPACE_NO_FUNCTIONALS => Ok(None),
        Err(e) => Err(ErrorObject::new(e.code(), e.to_string())),
    })
}

/// Largest difference between a field and the affine function, at a few
/// points of every cell.
fn off_affine(s: &FunctionSpace, u: &[f64]) -> R<f64> {
    let starts = s.mesh().block_starts();
    let bs = s.dofmap().block_size();
    let mut worst = 0.0f64;
    for (b, el) in s.elements().iter().enumerate() {
        let pts = inside(&el.refcell().vertices);
        for c in starts[b]..starts[b + 1] {
            let v = field(s, c, &pts, u)?;
            let mut t = GeomTable::default();
            s.geometry()
                .eval(b as u16, &[(c - starts[b]) as i32], &pts, &mut t)?;
            for q in 0..pts.len() {
                let mut x = [0.0; 3];
                x[..t.gdim].copy_from_slice(&t.x[q * t.gdim..][..t.gdim]);
                let mut want = vec![0.0; bs];
                affine(&x, &mut want);
                let d: Vec<f64> = want.iter().zip(&v[q * bs..]).map(|(a, b)| a - b).collect();
                worst = worst.max(largest(&d));
            }
        }
    }
    Ok(worst)
}

fn interpolates(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10, 1e-8);
    let all = spaces(cx)?;
    let mut seen = 0;
    for m in &all {
        let Some(u) = interpolate(&m.rig, &m.space)? else {
            continue;
        };
        // On curved cells an affine function is in the space too: their
        // map is of the order of the space or lower. Not so on the wire of
        // straight pieces in a space of lower order.
        if m.order < 2 && !straight(m.space.mesh()) {
            continue;
        }
        seen += 1;
        within(off_affine(&m.space, &u)?, tol, || {
            format!("{}: an affine function interpolated", m.name)
        })?;
    }
    done(cx, all);
    match seen {
        0 => skip("the spaces have no interpolation of their own and no point values"),
        _ => Ok(()),
    }
}

fn transfers(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10, 1e-8);
    let all = spaces(cx)?;
    let mut seen = 0;
    for m in all.iter().filter(|m| m.order == 1) {
        let bs = m.space.dofmap().block_size();
        let mesh = m.space.mesh();
        let rich = match build(&m.rig, mesh, 2, bs) {
            Ok(s) => s,
            Err(Stop::Fail(e)) if refuses(&e) => continue,
            Err(e) => return Err(e),
        };
        let u = conforming(&m.space, numbers(m.space.num_dofs()));
        let (poor, given) = (m.space.clone(), u.clone());
        let back = m.rig.par(move |ctx| {
            let there = rich.transfer(ctx, &poor, &given);
            match there.and_then(|v| poor.transfer(ctx, &rich, &v)) {
                Ok(v) => Ok(Some(v)),
                Err(e) if e.code() == codes::SPACE_NO_FUNCTIONALS => Ok(None),
                Err(e) => Err(ErrorObject::new(e.code(), e.to_string())),
            }
        })?;
        let Some(back) = back else { continue };
        seen += 1;
        within(difference(&back, &u), tol, || {
            format!("{}: a field moved to order 2 and back", m.name)
        })?;
    }
    done(cx, all);
    match seen {
        0 => skip("the module has no two nested spaces on a test mesh"),
        _ => Ok(()),
    }
}

/// `u` with the values that the constraints of the space give.
fn conforming(s: &FunctionSpace, mut u: Vec<f64>) -> Vec<f64> {
    let c = s.constraints();
    let rows: Vec<_> = (0..c.len()).map(|k| c.row(k)).collect();
    // Masters come before their slaves only after enough rounds.
    for _ in 0..4 {
        for (dof, masters, w) in &rows {
            u[*dof as usize] = masters
                .iter()
                .zip(*w)
                .map(|(m, w)| w * u[*m as usize])
                .sum();
        }
    }
    u
}

fn continuous(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10, 1e-8);
    let all = spaces(cx)?;
    let mut seen = 0;
    for m in &all {
        let h1 = |e: &Arc<dyn Element>| e.spec().continuity == "H1";
        if !m.space.elements().iter().all(h1) {
            continue;
        }
        let u = conforming(&m.space, numbers(m.space.num_dofs()));
        seen += 1;
        let jump = jump(&m.space, &u, Trace::Full)?;
        within(jump.off, tol, || {
            format!("{}: a jump between two cells: {}", m.name, jump.at)
        })?;
    }
    done(cx, all);
    match seen {
        0 => skip("no space with continuous elements"),
        _ => Ok(()),
    }
}

fn jacobian(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-6, 1e-5);
    const H: f64 = 1e-5;
    let all = spaces(cx)?;
    for m in &all {
        for (b, el) in m.space.elements().iter().enumerate() {
            let pts = inside(&el.refcell().vertices);
            let cells: Vec<i32> = (0..m.space.mesh().blocks()[b].len().min(8) as i32).collect();
            let at = |pts: &[Point]| -> R<GeomTable> {
                let mut t = GeomTable::default();
                m.space.geometry().eval(b as u16, &cells, pts, &mut t)?;
                Ok(t)
            };
            let t = at(&pts)?;
            let scale = largest(&t.j).max(f64::MIN_POSITIVE);
            for a in 0..t.dim {
                let moved = |h: f64| {
                    let mut p = pts.clone();
                    p.iter_mut().for_each(|x| x[a] += h);
                    at(&p)
                };
                let (up, down) = (moved(H)?, moved(-H)?);
                for k in 0..t.x.len() {
                    let fd = (up.x[k] - down.x[k]) / (2.0 * H);
                    within((t.j[k * t.dim + a] - fd).abs() / scale, tol, || {
                        format!("{}: dx/dxi along axis {a}", m.name)
                    })?;
                }
            }
        }
    }
    done(cx, all);
    Ok(())
}

/// The largest space whose global basis is written out.
const WRITTEN_OUT: usize = 600;

/// Every dof has a function of its own: the values of all global functions
/// at the points of a rule on every cell have full rank.
fn independent(m: &Made) -> R {
    let s = &m.space;
    let (n, bs) = (s.dofmap().num_nodes(), s.dofmap().block_size());
    if n * bs > WRITTEN_OUT {
        return Ok(());
    }
    // The Gram matrix of those values, scaled to a unit diagonal, by the
    // functions of the first component.
    let mut gram = vec![0.0; n * n];
    let starts = s.mesh().block_starts();
    for (b, el) in s.elements().iter().enumerate() {
        let degree = (2 * m.order + 2).max(4);
        let Some(rule) = fem_quadrature::rule(&el.refcell().name, degree) else {
            return Ok(());
        };
        for c in starts[b]..starts[b + 1] {
            let mut on: Vec<usize> = s.dofmap().cell(c).iter().map(|d| *d as usize).collect();
            on.sort_unstable();
            on.dedup();
            let mut rows = Vec::with_capacity(on.len());
            for &d in &on {
                let mut e = vec![0.0; n * bs];
                e[d * bs] = 1.0;
                let v = field(s, c, &rule.points, &e)?;
                rows.push(v.into_iter().step_by(bs).collect::<Vec<f64>>());
            }
            for (i, x) in on.iter().zip(&rows) {
                for (j, y) in on.iter().zip(&rows) {
                    gram[i * n + j] += x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
                }
            }
        }
    }
    let size: Vec<f64> = (0..n).map(|i| gram[i * n + i].sqrt()).collect();
    if let Some(d) = size.iter().position(|v| *v <= 1e-12) {
        let m = format!(
            "{}: the global function of dof {d} is zero everywhere",
            m.name
        );
        return contract(m);
    }
    // Cholesky; a function made of those before it leaves nothing.
    for i in 0..n {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|k| gram[i * n + k] * gram[j * n + k]).sum();
            let a = match i == j {
                true => 1.0,
                false => gram[j * n + i] / (size[i] * size[j]),
            } - dot;
            if i == j {
                ensure(a > 1e-10, || {
                    format!(
                        "{}: the global function of dof {i} is a combination of those before it",
                        m.name
                    )
                })?;
                gram[i * n + i] = a.sqrt();
            } else {
                gram[i * n + j] = a / gram[j * n + j];
            }
        }
    }
    Ok(())
}

fn extracts(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10, 1e-8);
    let all = spaces(cx)?;
    for m in &all {
        independent(m)?;
        // One in every dof is the function one: B-splines, NURBS and
        // Lagrange functions sum to one.
        let ones = vec![1.0; m.space.num_dofs()];
        let starts = m.space.mesh().block_starts();
        for (b, el) in m.space.elements().iter().enumerate() {
            let pts = inside(&el.refcell().vertices);
            for c in starts[b]..starts[b + 1] {
                let v = field(&m.space, c, &pts, &ones)?;
                let d: Vec<f64> = v.iter().map(|x| x - 1.0).collect();
                within(largest(&d), tol, || {
                    format!("{}: the sum of the basis on cell {c}", m.name)
                })?;
            }
        }
    }
    done(cx, all);
    Ok(())
}

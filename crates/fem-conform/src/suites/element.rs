//! `element/1`: reference basis functions.

use std::sync::Arc;

use fem_fixtures::MESHES;
use fem_host::CallSpec;
use fem_host::plugs::{ModuleElement, array};
use fem_ids::codes;
use fem_mesh::{RefCell, RefCellRegistry};
use fem_quadrature::rule;
use fem_space::{BasisTable, DefaultSpace, Element, MapKind};
use serde_json::{Value, json};

use super::Suite;
use crate::ctx::{Ctx, R, Rig, contract, ensure, fail, kernel_mesh, largest, skip, within};
use crate::geo::{Point, Trace, condition, inside, jump, numbers, space};
use crate::{Level, Test, always};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.element.001",
        purpose: "describe agrees with the manifest and with the size of the table",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "dofs_per_entity counts all dofs of a kind of entity and not those of one, or another family, mapping or continuity than in [capabilities], or an order that was not asked for.",
        run: describe,
    },
    Test {
        id: "conform.element.002",
        purpose: "Tables have the shape (points, dofs, components), derivatives (points, dofs, dim, components)",
        level: Level::Basic,
        needs: always,
        expects: codes::HOST_PORT_TYPE,
        causes: "Points and dofs swapped, or a component axis missing.",
        run: shapes,
    },
    Test {
        id: "conform.element.003",
        purpose: "Every way to see a shared edge or face reorders its dofs without losing one",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "face_perms that leaves out or repeats a dof, or two dofs of a face at one point.",
        run: permutations,
    },
    Test {
        id: "conform.element.004",
        purpose: "The basis functions are independent: the dual matrix has a condition number below 1e8",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Two dofs at one point, or functions of too low a degree for their number.",
        run: unisolvent,
    },
    Test {
        id: "conform.element.005",
        purpose: "Polynomials up to the order of the element are in its space",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "A wrong coefficient in one basis function, which also breaks the sum of one.",
        run: polynomials,
    },
    Test {
        id: "conform.element.006",
        purpose: "Derivatives match finite differences of the values",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "A sign or factor lost in a derivative, or the axes of the derivative swapped.",
        run: derivatives,
    },
    Test {
        id: "conform.element.007",
        purpose: "Fields are continuous across the facets of every test mesh in every orientation",
        level: Level::Strict,
        needs: continuous,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "The dofs of an edge are not in order from its first vertex to its second, or a function does not vanish on facets it does not belong to.",
        run: traces,
    },
    super::perf("conform.element.008"),
    Test {
        id: "conform.element.009",
        purpose: "evaluate gives the values that follow from the table",
        level: Level::Strict,
        needs: evaluates,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Functions and points swapped in the answer, or the dofs taken in another order than in tabulate.",
        run: evaluated,
    },
    Test {
        id: "conform.element.010",
        purpose: "Each function of a nodal element is 1 at the point of its own dof and 0 at those of the others",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "ref_dof_points in another order than the functions of the table, a to_pxf1 that is the other way round, or functions that are not nodal: then leave ref_dof_points out.",
        run: nodal,
    },
];

fn nodal(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10, 1e-8);
    let mut seen = false;
    each(cx, &mut |_, _, cell, el| {
        let Some(f) = el.functionals() else {
            return Ok(());
        };
        if !el.spec().value_shape.is_empty() {
            return Ok(());
        }
        seen = true;
        let t = table(el, &f.points, 0)?;
        for (j, x) in f.points.iter().enumerate() {
            for i in 0..t.ndofs {
                let want = if i == j { 1.0 } else { 0.0 };
                within((t.value(j, i) - want).abs(), tol, || {
                    format!(
                        "function {i} at the point {:?} of dof {j}, where it has to be {want} (order {} on {}, dofs in pxf-1)",
                        &x[..cell.dim as usize],
                        el.spec().order,
                        cell.name
                    )
                })?;
            }
        }
        Ok(())
    })?;
    match seen {
        true => Ok(()),
        false => skip("no order has points for its dofs"),
    }
}

fn evaluates(cx: &Ctx) -> Result<(), String> {
    match cx.capability("evaluate") == true {
        true => Ok(()),
        false => Err("the module has no evaluate".into()),
    }
}

fn evaluated(cx: &mut Ctx) -> R {
    each(cx, &mut |_, _, cell, el| {
        let (n, pts) = (el.ndofs(), inside(&cell.vertices));
        let t = table(el, &pts, 0)?;
        // Two functions at once.
        let dofs: Vec<f64> = (0..2 * n).map(|i| 1.0 + (i * i % 7) as f64).collect();
        let v = el.evaluate(&dofs, &pts)?.unwrap_or_default();
        for (f, own) in dofs.chunks_exact(n).enumerate() {
            for q in 0..pts.len() {
                let want: f64 = own.iter().zip(0..).map(|(u, i)| u * t.value(q, i)).sum();
                let got = v[f * pts.len() + q];
                within((got - want).abs(), 1e-9 * (1.0 + want.abs()), || {
                    format!("function {f} at point {q} of {}", cell.name)
                })?;
            }
        }
        Ok(())
    })
}

fn continuous(cx: &Ctx) -> Result<(), String> {
    match cx.capability("continuity").as_str() {
        Some("L2") => Err("L2 elements are not continuous".into()),
        Some("H1") | None => Ok(()),
        Some(c) => Err(format!(
            "{c} elements have signs on shared dofs, which spaces of the kernel lack (docs/deferred.md)"
        )),
    }
}

/// The declared cells the kernel knows with orders 1 to the highest.
fn asked(cx: &Ctx) -> R<Vec<(Arc<RefCell>, u8)>> {
    let reg = RefCellRegistry::builtin();
    let most = cx.capability("max_order").as_u64().unwrap_or(1).min(8) as u8;
    let cells = cx.list("cell_types");
    let cells = cells.iter().filter_map(|c| reg.resolve(c).ok());
    let cells = cells.map(|(id, ..)| reg.get(id).clone());
    let v: Vec<_> = cells
        .flat_map(|c| (1..=most).map(move |p| (c.clone(), p)))
        .collect();
    match v.is_empty() {
        true => skip("no declared cell type is one the kernel knows"),
        false => Ok(v),
    }
}

fn rig(cx: &mut Ctx) -> R<Rig> {
    let params = cx.cases[0].params.clone();
    cx.rig(&params)
}

fn each(cx: &mut Ctx, f: &mut dyn FnMut(&mut Ctx, &Rig, &RefCell, &ModuleElement) -> R) -> R {
    let rig = rig(cx)?;
    for (cell, order) in asked(cx)? {
        let el = ModuleElement::new(rig.host.clone(), rig.id, cell.clone(), order)?;
        f(cx, &rig, &cell, &el)?;
    }
    cx.done(rig);
    Ok(())
}

fn table(el: &dyn Element, pts: &[Point], nderiv: u8) -> R<BasisTable> {
    let mut t = BasisTable::default();
    el.tabulate(pts, nderiv, &mut t)?;
    Ok(t)
}

fn sample(cx: &mut Ctx) -> R {
    each(cx, &mut |_, _, cell, el| {
        if el.spec().order <= 2 {
            table(el, &inside(&cell.vertices), 1)?;
        }
        Ok(())
    })
}

fn describe(cx: &mut Ctx) -> R {
    let families = cx.list("families");
    let text = |v: Value| v.as_str().unwrap_or_default().to_string();
    let continuity = text(cx.capability("continuity"));
    let mapping = text(cx.capability("mapping"));
    each(cx, &mut |_, _, cell, el| {
        let s = el.spec();
        let of = format!("{} order {} on {}", s.family, s.order, cell.name);
        ensure(families.is_empty() || families.contains(&s.family), || {
            format!(
                "describe says family {}, the manifest {}",
                s.family,
                families.join(", ")
            )
        })?;
        ensure(s.continuity == continuity, || {
            format!("{of} is {}, the manifest says {continuity}", s.continuity)
        })?;
        ensure(s.mapping.as_str() == mapping, || {
            format!(
                "{of} maps by {}, the manifest says {mapping}",
                s.mapping.as_str()
            )
        })?;
        ensure(el.ndofs() > 0, || format!("{of} has no dofs"))?;
        // The table has as many functions as the entities have dofs: the
        // kernel's reader fails otherwise.
        table(el, &inside(&cell.vertices), 0).map(drop)
    })
}

fn shapes(cx: &mut Ctx) -> R {
    each(cx, &mut |_, rig, cell, el| {
        let (s, d) = (el.spec(), cell.dim as usize);
        let m = s.value_shape.iter().product::<usize>().max(1);
        let all = inside(&cell.vertices);
        for (n, nderiv) in [(1, 0), (3, 1)] {
            let pts: Vec<f64> = all[..n].iter().flat_map(|p| p[..d].to_vec()).collect();
            let spec = CallSpec::run("tabulate")
                .param("cell_type", json!(cell.name))
                .param("order", json!(s.order))
                .param("nderiv", json!(nderiv))
                .input("points", Arc::new(array(rig.alloc(), &[n, d], &pts)?));
            let t = rig.output(spec, "table")?;
            let nd = el.ndofs();
            // A scalar may leave out the axis of one component.
            let fits = |have: &[usize], want: &[usize]| {
                have == want || (m == 1 && have == &want[..want.len() - 1])
            };
            let v = t.array("values")?;
            let ok = fits(v.shape(), &[n, nd, m]);
            let of = format!("order {} on {}", s.order, cell.name);
            if !ok {
                let msg = format!("values {:?} for {of}, want {:?}", v.shape(), [n, nd, m]);
                return fail(codes::HOST_PORT_TYPE, msg);
            }
            match t.get("derivs") {
                Some(a) if nderiv > 0 && !fits(a.shape(), &[n, nd, d, m]) => {
                    let want = [n, nd, d, m];
                    let msg = format!("derivs {:?} for {of}, want {want:?}", a.shape());
                    return fail(codes::HOST_PORT_TYPE, msg);
                }
                None if nderiv > 0 => {
                    return fail(codes::HOST_PORT_TYPE, format!("no derivs for {of}"));
                }
                _ => {}
            }
        }
        Ok(())
    })
}

fn permutations(cx: &mut Ctx) -> R {
    each(cx, &mut |_, _, cell, el| {
        for dim in 1..cell.dim {
            for e in 0..cell.count(dim) {
                let mut own = el.entity_dofs(dim, e).to_vec();
                own.sort_unstable();
                let codes = if dim == 1 { 2 } else { 8 };
                for code in 0..codes {
                    let mut p = el.entity_perm(dim, e, code).to_vec();
                    p.sort_unstable();
                    ensure(p == own, || {
                        format!(
                            "entity {e} of dimension {dim} on {} with code {code}",
                            cell.name
                        )
                    })?;
                }
            }
        }
        Ok(())
    })
}

/// Points and weights exact for products of two basis functions.
fn points(cell: &RefCell, order: u8) -> R<(Vec<Point>, Vec<f64>)> {
    match rule(cell.shape(), 2 * order + 2) {
        Some(r) => Ok((r.points, r.weights)),
        None => contract(format!("no rule on {}", cell.name)),
    }
}

/// Inner products of the basis functions, and with other functions given
/// by their values at the points.
fn gram(t: &BasisTable, w: &[f64]) -> Vec<Vec<f64>> {
    let (n, m) = (t.ndofs, t.ncomp);
    let mut g = vec![vec![0.0; n]; n];
    for (q, w) in w.iter().enumerate() {
        for (i, g) in g.iter_mut().enumerate() {
            for (j, g) in g.iter_mut().enumerate() {
                *g += (0..m)
                    .map(|c| w * t.values[(q * n + i) * m + c] * t.values[(q * n + j) * m + c])
                    .sum::<f64>();
            }
        }
    }
    g
}

/// The same with functions of length one.
fn scaled(mut g: Vec<Vec<f64>>) -> (Vec<Vec<f64>>, Vec<f64>) {
    let s: Vec<f64> = (0..g.len()).map(|i| g[i][i].sqrt()).collect();
    for (i, row) in g.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v /= s[i] * s[j];
        }
    }
    (g, s)
}

fn unisolvent(cx: &mut Ctx) -> R {
    let most = cx.tol(1e8, 1e10);
    each(cx, &mut |_, _, cell, el| {
        let of = format!("order {} on {}", el.spec().order, cell.name);
        let c = match el.functionals() {
            Some(f) if el.spec().value_shape.is_empty() => {
                let t = table(el, &f.points, 0)?;
                let row = |q| (0..t.ndofs).map(|i| t.value(q, i)).collect();
                condition(&(0..t.npts).map(row).collect::<Vec<_>>())
            }
            // The matrix of inner products squares the condition number.
            _ => {
                let (p, w) = points(cell, el.spec().order)?;
                condition(&scaled(gram(&table(el, &p, 0)?, &w)).0).sqrt()
            }
        };
        within(c, most, || {
            format!("the condition of the dual matrix of {of}")
        })
    })
}

fn polynomials(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-9, 1e-7);
    each(cx, &mut |_, _, cell, el| {
        let s = el.spec();
        // Spaces for fluxes and fields of order k have all polynomials of
        // degree k - 1.
        let full = s.mapping == MapKind::Identity;
        let degree = i32::from(if full {
            s.order
        } else {
            s.order.saturating_sub(1)
        });
        let (p, w) = points(cell, s.order)?;
        let t = table(el, &p, 0)?;
        let (g, len) = scaled(gram(&t, &w));
        let g = crate::ctx::csr(&g);
        let on = |axis: u8, most: i32| if cell.dim > axis { most } else { 0 };
        for i in 0..=degree {
            for j in 0..=on(1, degree - i) {
                for k in 0..=on(2, degree - i - j) {
                    let f: Vec<f64> = p
                        .iter()
                        .map(|x| x[0].powi(i) * x[1].powi(j) * x[2].powi(k))
                        .collect();
                    for c in 0..t.ncomp {
                        let b: Vec<f64> = (0..t.ndofs)
                            .map(|n| {
                                let at = |q: usize| t.values[(q * t.ndofs + n) * t.ncomp + c];
                                (0..p.len()).map(|q| w[q] * at(q) * f[q]).sum::<f64>() / len[n]
                            })
                            .collect();
                        let u = crate::native::direct(&g, &b)?;
                        let off: Vec<f64> = (0..p.len())
                            .flat_map(|q| {
                                let (t, u, len) = (&t, &u, &len);
                                let want = f[q];
                                (0..t.ncomp).map(move |a| {
                                    let v: f64 = (0..t.ndofs)
                                        .map(|n| {
                                            u[n] / len[n]
                                                * t.values[(q * t.ndofs + n) * t.ncomp + a]
                                        })
                                        .sum();
                                    v - if a == c { want } else { 0.0 }
                                })
                            })
                            .collect();
                        within(largest(&off), tol, || {
                            format!("x^{i} y^{j} z^{k} in order {} on {}", s.order, cell.name)
                        })?;
                    }
                }
            }
        }
        Ok(())
    })
}

fn derivatives(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-6, 1e-5);
    const H: f64 = 1e-5;
    each(cx, &mut |_, _, cell, el| {
        let pts = inside(&cell.vertices);
        let t = table(el, &pts, 1)?;
        let scale = largest(&t.derivs).max(1.0);
        for a in 0..t.dim {
            let moved = |h: f64| {
                let mut p = pts.clone();
                p.iter_mut().for_each(|x| x[a] += h);
                table(el, &p, 0)
            };
            let (up, down) = (moved(H)?, moved(-H)?);
            for q in 0..t.npts {
                for i in 0..t.ndofs {
                    for c in 0..t.ncomp {
                        let at = (q * t.ndofs + i) * t.ncomp + c;
                        let fd = (up.values[at] - down.values[at]) / (2.0 * H);
                        let d = t.derivs[((q * t.ndofs + i) * t.dim + a) * t.ncomp + c];
                        within((d - fd).abs() / scale, tol, || {
                            format!(
                                "the derivative of function {i} of order {} on {} along axis {a}",
                                el.spec().order,
                                cell.name
                            )
                        })?;
                    }
                }
            }
        }
        Ok(())
    })
}

fn traces(cx: &mut Ctx) -> R {
    let tol = cx.tol(1e-10, 1e-8);
    let Some(trace) = cx.capability("continuity").as_str().and_then(Trace::of) else {
        return skip("L2 elements are not continuous");
    };
    let cells = asked(cx)?;
    let rig = rig(cx)?;
    let most = cells.iter().map(|(_, p)| *p).max().unwrap_or(1);
    let mut seen = 0;
    let fits = MESHES.iter().filter(|m| {
        let has = |c: &str| cells.iter().any(|(r, _)| r.shape() == c);
        !m.hanging && m.cells.iter().all(|c| has(c))
    });
    for m in fits {
        let raw = m.raw(&cx.alloc)?;
        let mut elements = Vec::new();
        let first = kernel_mesh(&raw.object(&cx.alloc)?)?;
        for order in 1..=most {
            let one = |b: &fem_mesh::CellBlock| {
                let cell = b.refcell().cloned();
                let Some(cell) = cell else {
                    return contract("a polygon without an element");
                };
                let e = ModuleElement::new(rig.host.clone(), rig.id, cell, order)?;
                Ok(Arc::new(e) as Arc<dyn Element>)
            };
            elements.push(first.blocks().iter().map(one).collect::<R<Vec<_>>>()?);
        }
        for turn in 0..raw.orientations() {
            let mesh = kernel_mesh(&raw.oriented(turn).object(&cx.alloc)?)?;
            for e in &elements {
                let s = space(&rig, &mesh, e.clone(), Arc::new(DefaultSpace::default()))?;
                let off = jump(&s, &numbers(s.num_dofs()), trace)?;
                within(off.off, tol, || {
                    format!(
                        "a jump between two cells of {} in orientation {turn}, order {}: {}",
                        m.name,
                        e[0].spec().order,
                        off.at
                    )
                })?;
                seen += 1;
            }
        }
    }
    cx.done(rig);
    match seen {
        0 => skip("no test mesh has only cells of the element"),
        _ => Ok(()),
    }
}

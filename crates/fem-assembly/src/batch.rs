//! Filling a [`CellBatch`] for one block of work and calling the kernel.
//!
//! Reference points: the kernel's default rule (Gauss, collapsed Gauss on
//! simplices) of the integral's degree. Facet points are mapped into the
//! cell through the facet's vertices (`xi = sum_k psi_k(s) X_k`); the '-'
//! side of an interior facet uses the same facet points with its own
//! vertex positions, matched by global vertex, so both sides see the same
//! physical points.

use fem_form::{
    BasisView, CellBatch, CoefSource, CoefView, GeomView, LocalOut, MeasureKind, OutKind, SideView,
};
use fem_space::{BasisTable, Element, FunctionSpace, GeomTable};

use crate::plan::{Work, facet_vertices, refcell_of};
use crate::{AssemblyError, Integral, Result};

/// A coefficient given as a function `f(x, t, out)`.
pub type PointFn = dyn Fn(&[f64], f64, &mut [f64]) + Sync;

/// Values of one coefficient the kernel reads.
#[derive(Clone, Copy)]
pub enum CoeffSource<'a> {
    /// The same value at every point (`size` numbers).
    Constant(&'a [f64]),
    /// A finite element function: dof values over a space.
    Field {
        /// Its space.
        space: &'a FunctionSpace,
        /// Dof values (`space.num_dofs()`).
        values: &'a [f64],
    },
    /// `f(x, t, out)` at physical points (no gradient).
    Function {
        /// Numbers per point.
        size: usize,
        /// The function.
        f: &'a PointFn,
    },
}

impl std::fmt::Debug for CoeffSource<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CoeffSource::Constant(v) => f.debug_tuple("Constant").field(v).finish(),
            CoeffSource::Field { space, .. } => {
                f.debug_struct("Field").field("space", space).finish()
            }
            CoeffSource::Function { size, .. } => {
                f.debug_struct("Function").field("size", size).finish()
            }
        }
    }
}

impl CoeffSource<'_> {
    /// Polynomial degree the coefficient counts with in the default
    /// quadrature degree. A function counts one above the test functions,
    /// so sampling it costs no order of convergence.
    fn order(&self, block: usize, test: u8) -> u8 {
        match self {
            CoeffSource::Field { space, .. } => {
                space.elements().get(block).map_or(0, |e| e.spec().order)
            }
            CoeffSource::Function { .. } => test + 1,
            CoeffSource::Constant(_) => 0,
        }
    }
}

fn mismatch(msg: impl Into<String>) -> AssemblyError {
    AssemblyError::SpaceMismatch(msg.into())
}

/// Reference points of one side.
struct Side {
    block: u16,
    cells: Vec<i32>,
    local_cells: Vec<i32>,
    pts: Vec<[f64; 3]>,
}

/// Facet shape functions on the facet's own reference cell, by vertex
/// count: values and derivatives along the facet's axes.
fn facet_psi(nverts: usize, fd: u8, s: &[f64; 3]) -> Result<(Vec<f64>, Vec<[f64; 2]>)> {
    let (a, b) = (s[0], s[1]);
    Ok(match (fd, nverts) {
        (0, 1) => (vec![1.0], vec![[0.0; 2]]),
        (1, 2) => (vec![1.0 - a, a], vec![[-1.0, 0.0], [1.0, 0.0]]),
        (2, 3) => (
            vec![1.0 - a - b, a, b],
            vec![[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]],
        ),
        (2, 4) => (
            vec![(1.0 - a) * (1.0 - b), a * (1.0 - b), (1.0 - a) * b, a * b],
            vec![
                [-(1.0 - b), -(1.0 - a)],
                [1.0 - b, -a],
                [-b, 1.0 - a],
                [b, a],
            ],
        ),
        _ => {
            return Err(mismatch(format!(
                "no facet rule for a {fd}-dimensional facet with {nverts} vertices"
            )));
        }
    })
}

fn facet_name(fd: u8, nverts: usize) -> &'static str {
    match (fd, nverts) {
        (0, _) => "point",
        (1, _) => "line",
        (2, 3) => "tri",
        _ => "quad",
    }
}

/// Facet data on the '+' side: cell reference points, reference tangents
/// per point and the reference outward normal.
struct FacetRef {
    pts: Vec<[f64; 3]>,
    tangents: Vec<[[f64; 3]; 2]>,
    normal: [f64; 3],
    facet_pts: Vec<[f64; 3]>,
    weights: Vec<f64>,
}

fn facet_ref(rc: &fem_mesh::RefCell, f: u8, degree: u8, by: &Integral<'_>) -> Result<FacetRef> {
    let fd = rc.dim.saturating_sub(1);
    let verts = facet_vertices(rc, f);
    let x: Vec<[f64; 3]> = verts.iter().map(|&v| rc.vertices[v as usize]).collect();
    let r = by.rule(facet_name(fd, x.len()), degree)?;
    let mut pts = Vec::with_capacity(r.len());
    let mut tangents = Vec::with_capacity(r.len());
    for s in &r.points {
        let (psi, dpsi) = facet_psi(x.len(), fd, s)?;
        let mut p = [0.0; 3];
        let mut t = [[0.0; 3]; 2];
        for k in 0..x.len() {
            for a in 0..3 {
                p[a] += psi[k] * x[k][a];
                t[0][a] += dpsi[k][0] * x[k][a];
                t[1][a] += dpsi[k][1] * x[k][a];
            }
        }
        pts.push(p);
        tangents.push(t);
    }
    // Reference normal: perpendicular to the tangents, away from the centroid.
    let t = tangents.first().copied().unwrap_or([[0.0; 3]; 2]);
    let mut n = match rc.dim {
        1 => [1.0, 0.0, 0.0],
        2 => [t[0][1], -t[0][0], 0.0],
        _ => [
            t[0][1] * t[1][2] - t[0][2] * t[1][1],
            t[0][2] * t[1][0] - t[0][0] * t[1][2],
            t[0][0] * t[1][1] - t[0][1] * t[1][0],
        ],
    };
    let nv = rc.vertices.len() as f64;
    let mut cen = [0.0; 3];
    for v in &rc.vertices {
        for a in 0..3 {
            cen[a] += v[a] / nv;
        }
    }
    let out: f64 = (0..3).map(|a| n[a] * (x[0][a] - cen[a])).sum();
    if out < 0.0 {
        n = [-n[0], -n[1], -n[2]];
    }
    Ok(FacetRef {
        pts,
        tangents,
        normal: n,
        facet_pts: r.points,
        weights: r.weights,
    })
}

fn local_cells(space: &FunctionSpace, block: u16, cells: &[i32]) -> Vec<i32> {
    let start = space.mesh().block_starts()[block as usize] as i32;
    cells.iter().map(|&c| c - start).collect()
}

fn tabulate(el: &dyn Element, pts: &[[f64; 3]], nderiv: u8) -> Result<BasisTable> {
    let mut t = BasisTable::default();
    el.tabulate(pts, nderiv, &mut t)?;
    if t.ncomp != 1 {
        return Err(mismatch(format!(
            "element {} has {}-component basis functions; assembly takes scalar bases (blocked)",
            el.spec().family,
            t.ncomp
        )));
    }
    Ok(t)
}

fn geom(space: &FunctionSpace, side: &Side) -> Result<GeomTable> {
    let mut g = GeomTable::default();
    space
        .geometry()
        .eval(side.block, &side.local_cells, &side.pts, &mut g)?;
    Ok(g)
}

/// Max distance between the vertices of each cell.
fn sizes(space: &FunctionSpace, side: &Side) -> Result<Vec<f64>> {
    let rc = refcell_of(space.topology(), side.block)?;
    let mut g = GeomTable::default();
    space
        .geometry()
        .eval(side.block, &side.local_cells, &rc.vertices, &mut g)?;
    let (nv, gd) = (rc.vertices.len(), g.gdim);
    Ok((0..side.cells.len())
        .map(|c| {
            let mut h: f64 = 0.0;
            for i in 0..nv {
                for j in i + 1..nv {
                    let d: f64 = (0..gd)
                        .map(|k| (g.x[(c * nv + i) * gd + k] - g.x[(c * nv + j) * gd + k]).powi(2))
                        .sum();
                    h = h.max(d.sqrt());
                }
            }
            h
        })
        .collect())
}

/// Coefficient values (and gradients) at the points of one side.
fn coef_values(
    src: &CoeffSource<'_>,
    need: &fem_form::CoefNeed,
    side: &Side,
    g: &GeomTable,
    time: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let size = need.shape.size();
    let (nc, nq, gd, dim) = (side.cells.len(), side.pts.len(), g.gdim, g.dim);
    let mut vals = vec![0.0; nc * nq * size];
    let mut grads = if need.grad {
        vec![0.0; nc * nq * size * gd]
    } else {
        Vec::new()
    };
    match src {
        CoeffSource::Constant(v) => {
            if v.len() != size {
                return Err(mismatch(format!(
                    "coefficient {} needs {size} numbers, got {}",
                    need.name,
                    v.len()
                )));
            }
            for p in vals.chunks_exact_mut(size) {
                p.copy_from_slice(v);
            }
        }
        CoeffSource::Function { size: s, f } => {
            if *s != size {
                return Err(mismatch(format!(
                    "coefficient {} needs {size} numbers, function gives {s}",
                    need.name
                )));
            }
            if need.grad {
                return Err(mismatch(format!(
                    "the gradient of coefficient {} needs a field, not a function",
                    need.name
                )));
            }
            for (p, out) in vals.chunks_exact_mut(size).enumerate() {
                f(&g.x[p * gd..(p + 1) * gd], time, out);
            }
        }
        CoeffSource::Field { space, values } => {
            let el = &space.elements()[side.block as usize];
            let bs = el.block_size();
            if bs != size {
                return Err(mismatch(format!(
                    "coefficient {} has {size} numbers per point, its space {bs}",
                    need.name
                )));
            }
            let t = tabulate(el.as_ref(), &side.pts, u8::from(need.grad))?;
            let m = t.ndofs;
            for (c, &cell) in side.cells.iter().enumerate() {
                let dofs = space.dofmap().cell_dofs(cell as usize);
                // Element-basis coefficients: U_b = C^T U_cell (D-043).
                let ub = element_coeffs(space, cell, &dofs, values, m, bs)?;
                for q in 0..nq {
                    let p = c * nq + q;
                    for a in 0..m {
                        let n = t.values[q * m + a];
                        for s in 0..bs {
                            vals[p * size + s] += n * ub[a * bs + s];
                        }
                        if need.grad {
                            for r in 0..dim {
                                let dn = t.derivs[(q * m + a) * dim + r];
                                if dn == 0.0 {
                                    continue;
                                }
                                for i in 0..gd {
                                    let dx = dn * g.jinv[(p * dim + r) * gd + i];
                                    for s in 0..bs {
                                        grads[(p * size + s) * gd + i] += dx * ub[a * bs + s];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let _ = matches!(need.source, CoefSource::Coef);
    Ok((vals, grads))
}

/// Coefficients of the element basis on one cell: the cell's dof values,
/// through the transpose of the extraction when there is one.
fn element_coeffs(
    space: &FunctionSpace,
    cell: i32,
    dofs: &[i32],
    values: &[f64],
    m: usize,
    bs: usize,
) -> Result<Vec<f64>> {
    let u: Vec<f64> = dofs.iter().map(|&d| values[d as usize]).collect();
    match space
        .extraction()
        .and_then(|e| e.cell_matrix(cell as usize))
    {
        None => {
            if u.len() != m * bs {
                return Err(mismatch(format!(
                    "cell {cell} has {} dofs, its element {}",
                    u.len(),
                    m * bs
                )));
            }
            Ok(u)
        }
        Some(cm) => {
            let n = dofs.len() / bs;
            let mut ub = vec![0.0; m * bs];
            for i in 0..n {
                for j in 0..m {
                    let c = cm[i * m + j];
                    for s in 0..bs {
                        ub[j * bs + s] += c * u[i * bs + s];
                    }
                }
            }
            Ok(ub)
        }
    }
}

/// `C_b = C (x) I_bs` of a cell, or `None` without extraction.
fn extraction(space: &FunctionSpace, cell: i32, bs: usize) -> Option<(Vec<f64>, usize, usize)> {
    let e = space.extraction()?;
    let (n, m) = e.shape()?;
    let c = e.cell_matrix(cell as usize)?;
    let (rn, rm) = (n * bs, m * bs);
    let mut out = vec![0.0; rn * rm];
    for i in 0..n {
        for j in 0..m {
            for s in 0..bs {
                out[(i * bs + s) * rm + j * bs + s] = c[i * m + j];
            }
        }
    }
    Some((out, rn, rm))
}

/// Block-diagonal extraction over the sides of one item, or `None`.
fn side_extraction(
    space: &FunctionSpace,
    cells: &[i32],
    bs: usize,
    sizes: &[usize],
) -> Option<(Vec<f64>, usize, usize)> {
    let parts: Vec<_> = cells.iter().map(|&c| extraction(space, c, bs)).collect();
    if parts.iter().all(Option::is_none) {
        return None;
    }
    let dims: Vec<(usize, usize)> = parts
        .iter()
        .zip(sizes)
        .map(|(p, &m)| p.as_ref().map_or((m, m), |(_, r, c)| (*r, *c)))
        .collect();
    let (rn, rm) = dims.iter().fold((0, 0), |(a, b), &(r, c)| (a + r, b + c));
    let mut out = vec![0.0; rn * rm];
    let (mut r0, mut c0) = (0, 0);
    for (p, &(r, c)) in parts.iter().zip(&dims) {
        for i in 0..r {
            for j in 0..c {
                out[(r0 + i) * rm + c0 + j] = match p {
                    Some((m, _, _)) => m[i * c + j],
                    None => f64::from(u8::from(i == j)),
                };
            }
        }
        r0 += r;
        c0 += c;
    }
    Some((out, rn, rm))
}

/// Evaluates `integral` on one block of work and hands each item's local
/// result (in space dofs, after extraction) to `sink(rows, cols, local,
/// scale)`.
pub(crate) fn eval(
    work: &Work,
    integral: &Integral<'_>,
    mut sink: impl FnMut(&[i32], &[i32], &[f64], f64) -> Result<()>,
) -> Result<()> {
    let needs = integral.kernel.needs();
    if needs.measure != work.measure {
        return Err(mismatch(format!(
            "kernel integrates over {:?}, plan over {:?}",
            needs.measure, work.measure
        )));
    }
    let test = integral.test;
    let trial = integral.trial.unwrap_or(test);
    let b = work.block as usize;
    let topo = test.topology();
    let rc = refcell_of(topo, work.block)?;
    let ptest = test.elements()[b].spec().order;
    let ptrial = if needs.out == OutKind::Matrix {
        trial.elements()[b].spec().order
    } else {
        0
    };
    let pcoef = integral
        .coeffs
        .iter()
        .map(|c| c.order(b, ptest))
        .max()
        .unwrap_or(0);
    let degree = integral.degree.unwrap_or(ptest + ptrial + pcoef);

    // Reference points of both sides.
    let (plus, minus, weights, fref) = match work.measure {
        MeasureKind::Dx => {
            let r = integral.rule(&rc.name, degree)?;
            let side = Side {
                block: work.block,
                cells: work.cells.clone(),
                local_cells: local_cells(test, work.block, &work.cells),
                pts: r.points,
            };
            (side, None, r.weights, None)
        }
        MeasureKind::Ds | MeasureKind::DS => {
            let f = facet_ref(rc, work.facet, degree, integral)?;
            let plus = Side {
                block: work.block,
                cells: work.cells.clone(),
                local_cells: local_cells(test, work.block, &work.cells),
                pts: f.pts.clone(),
            };
            let minus = match &work.minus {
                None => None,
                Some(m) => {
                    let rm = refcell_of(topo, m.block)?;
                    let fv = facet_vertices(rm, m.facet);
                    let fd = rc.dim.saturating_sub(1);
                    let xm: Vec<[f64; 3]> = m
                        .corr
                        .iter()
                        .map(|&k| rm.vertices[fv[k as usize] as usize])
                        .collect();
                    let mut pts = Vec::with_capacity(f.facet_pts.len());
                    for s in &f.facet_pts {
                        let (psi, _) = facet_psi(xm.len(), fd, s)?;
                        let mut p = [0.0; 3];
                        for k in 0..xm.len() {
                            for a in 0..3 {
                                p[a] += psi[k] * xm[k][a];
                            }
                        }
                        pts.push(p);
                    }
                    Some(Side {
                        block: m.block,
                        cells: m.cells.clone(),
                        local_cells: local_cells(test, m.block, &m.cells),
                        pts,
                    })
                }
            };
            let w = f.weights.clone();
            (plus, minus, w, Some(f))
        }
    };
    let (nc, nq) = (plus.cells.len(), plus.pts.len());

    // Geometry.
    let g = geom(test, &plus)?;
    let gm = minus.as_ref().map(|m| geom(test, m)).transpose()?;
    let (gd, dim) = (g.gdim, g.dim);
    let mut measure = g.detj.iter().map(|d| d.abs()).collect::<Vec<_>>();
    let mut normal = Vec::new();
    if let Some(f) = &fref {
        let fd = dim.saturating_sub(1);
        for c in 0..nc {
            for q in 0..nq {
                let p = c * nq + q;
                let jac = |i: usize, a: usize| g.j[(p * gd + i) * dim + a];
                let mut t = [[0.0; 3]; 2];
                for (b2, tb) in t.iter_mut().enumerate().take(fd) {
                    for (i, ti) in tb.iter_mut().enumerate().take(gd) {
                        *ti = (0..dim).map(|a| jac(i, a) * f.tangents[q][b2][a]).sum();
                    }
                }
                let dot = |u: &[f64; 3], v: &[f64; 3]| (0..3).map(|k| u[k] * v[k]).sum::<f64>();
                measure[p] = match fd {
                    0 => 1.0,
                    1 => dot(&t[0], &t[0]).sqrt(),
                    _ => (dot(&t[0], &t[0]) * dot(&t[1], &t[1]) - dot(&t[0], &t[1]).powi(2))
                        .max(0.0)
                        .sqrt(),
                };
                if needs.geom.normal {
                    let mut n = [0.0; 3];
                    for (i, ni) in n.iter_mut().enumerate().take(gd) {
                        *ni = (0..dim)
                            .map(|r| g.jinv[(p * dim + r) * gd + i] * f.normal[r])
                            .sum();
                    }
                    let len = dot(&n, &n).sqrt();
                    normal.extend(n[..gd].iter().map(|v| v / len));
                }
            }
        }
    }
    let h = if needs.geom.h {
        sizes(test, &plus)?
    } else {
        Vec::new()
    };
    let hm = match (&minus, needs.geom.h) {
        (Some(m), true) => sizes(test, m)?,
        _ => Vec::new(),
    };

    // Basis of each field.
    let nderiv = u8::from(needs.basis_derivs);
    let field_el = |i: usize, block: u16| -> Result<&std::sync::Arc<dyn Element>> {
        if Some(i) == needs.test {
            Ok(&test.elements()[block as usize])
        } else if Some(i) == needs.trial {
            Ok(&trial.elements()[block as usize])
        } else {
            Err(mismatch(format!(
                "no space for field {} in this integral",
                needs.fields[i]
            )))
        }
    };
    let tables = |side: &Side| -> Result<Vec<(BasisTable, usize)>> {
        (0..needs.fields.len())
            .map(|i| {
                let el = field_el(i, side.block)?;
                Ok((tabulate(el.as_ref(), &side.pts, nderiv)?, el.block_size()))
            })
            .collect()
    };
    let tp = tables(&plus)?;
    let tm = minus.as_ref().map(&tables).transpose()?;
    let bp = views(&tp);
    let bm = tm.as_deref().map(views);

    // Coefficients.
    if integral.coeffs.len() != needs.coefficients.len() {
        return Err(mismatch(format!(
            "kernel reads {} coefficients, {} given",
            needs.coefficients.len(),
            integral.coeffs.len()
        )));
    }
    let cp: Vec<(Vec<f64>, Vec<f64>)> = needs
        .coefficients
        .iter()
        .zip(integral.coeffs)
        .map(|(n, s)| coef_values(s, n, &plus, &g, integral.time))
        .collect::<Result<_>>()?;
    let cm: Option<Vec<(Vec<f64>, Vec<f64>)>> = match (&minus, &gm) {
        (Some(m), Some(gmv)) => {
            // The '-' side shares x with '+'.
            let mut gx = gmv.clone();
            gx.x.clone_from(&g.x);
            Some(
                needs
                    .coefficients
                    .iter()
                    .zip(integral.coeffs)
                    .map(|(n, s)| coef_values(s, n, m, &gx, integral.time))
                    .collect::<Result<_>>()?,
            )
        }
        _ => None,
    };
    let cvp: Vec<CoefView<'_>> = cp
        .iter()
        .map(|(v, g)| CoefView {
            values: v,
            grads: g,
        })
        .collect();
    let cvm: Option<Vec<CoefView<'_>>> = cm.as_ref().map(|c| {
        c.iter()
            .map(|(v, g)| CoefView {
                values: v,
                grads: g,
            })
            .collect()
    });

    let batch = CellBatch {
        n_cells: nc,
        n_qp: nq,
        qweights: &weights,
        basis: &bp,
        geom: GeomView {
            gdim: gd,
            dim,
            x: &g.x,
            detj: &measure,
            jinv: &g.jinv,
            normal: &normal,
            h: &h,
        },
        coeffs: &cvp,
        time: integral.time,
        minus: match (&bm, &gm, &cvm) {
            (Some(b), Some(gmv), Some(c)) => Some(SideView {
                basis: b,
                jinv: &gmv.jinv,
                coeffs: c,
                h: &hm,
            }),
            _ => None,
        },
        qp_state: None,
    };
    let len = needs
        .out_len(&batch)
        .map_err(|e| kernel_err(&work.cells, e))?;
    let mut out = vec![0.0; len];
    let lo = match needs.out {
        OutKind::Matrix => LocalOut::Matrix(&mut out),
        OutKind::Vector => LocalOut::Vector(&mut out),
        OutKind::Scalar => LocalOut::Scalar(&mut out),
    };
    integral
        .kernel
        .eval(&batch, lo)
        .map_err(|e| kernel_err(&work.cells, e))?;
    let per = len / nc.max(1);
    if let Some(i) = out.iter().position(|v| !v.is_finite()) {
        return Err(AssemblyError::NonFinite {
            cell: work.cells[i / per.max(1)],
        });
    }

    // Scatter, item by item, in space dofs.
    let side_sizes =
        |space: &FunctionSpace, field: Option<usize>, t: &[(BasisTable, usize)]| -> Vec<usize> {
            let _ = space;
            field.map_or(vec![1], |i| vec![t[i].0.ndofs * t[i].1])
        };
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    for k in 0..nc {
        let local = &out[k * per..(k + 1) * per];
        let mut cells = vec![work.cells[k]];
        if let Some(m) = &work.minus {
            cells.push(m.cells[k]);
        }
        rows.clear();
        cols.clear();
        if needs.out != OutKind::Scalar {
            for &c in &cells {
                rows.extend(
                    test.dofmap()
                        .cell_dofs(c as usize)
                        .into_iter()
                        .map(|d| d + integral.place.row),
                );
            }
        }
        if needs.out == OutKind::Matrix {
            for &c in &cells {
                cols.extend(
                    trial
                        .dofmap()
                        .cell_dofs(c as usize)
                        .into_iter()
                        .map(|d| d + integral.place.col),
                );
            }
        }
        let mut sz_r = side_sizes(test, needs.test, &tp);
        let mut sz_c = side_sizes(trial, needs.trial, &tp);
        if let Some(t) = &tm {
            sz_r.extend(side_sizes(test, needs.test, t));
            sz_c.extend(side_sizes(trial, needs.trial, t));
        }
        let er = if needs.out == OutKind::Scalar {
            None
        } else {
            side_extraction(test, &cells, test.dofmap().block_size(), &sz_r)
        };
        let ec = if needs.out == OutKind::Matrix {
            side_extraction(trial, &cells, trial.dofmap().block_size(), &sz_c)
        } else {
            None
        };
        let local: std::borrow::Cow<'_, [f64]> = match needs.out {
            OutKind::Scalar => local.into(),
            OutKind::Vector => match &er {
                None => local.into(),
                Some((c, rn, rm)) => {
                    let v: Vec<f64> = (0..*rn)
                        .map(|i| (0..*rm).map(|j| c[i * rm + j] * local[j]).sum())
                        .collect();
                    v.into()
                }
            },
            OutKind::Matrix => {
                let mut m = local.to_vec();
                let (mut r, c) = (sz_r.iter().sum::<usize>(), sz_c.iter().sum::<usize>());
                if let Some((e, rn, rm)) = &er {
                    let mut t = vec![0.0; rn * c];
                    for i in 0..*rn {
                        for a in 0..*rm {
                            let w = e[i * rm + a];
                            if w != 0.0 {
                                for j in 0..c {
                                    t[i * c + j] += w * m[a * c + j];
                                }
                            }
                        }
                    }
                    m = t;
                    r = *rn;
                }
                if let Some((e, cn, cm)) = &ec {
                    let mut t = vec![0.0; r * cn];
                    for i in 0..r {
                        for j in 0..*cn {
                            t[i * cn + j] = (0..*cm).map(|a| m[i * c + a] * e[j * cm + a]).sum();
                        }
                    }
                    m = t;
                }
                m.into()
            }
        };
        if needs.out != OutKind::Scalar && local.len() != rows.len() * cols.len().max(1) {
            return Err(mismatch(format!(
                "cell {} has {} x {} dofs, the kernel wrote {} numbers",
                work.cells[k],
                rows.len(),
                cols.len(),
                local.len()
            )));
        }
        sink(&rows, &cols, &local, integral.scale)?;
    }
    Ok(())
}

fn views(t: &[(BasisTable, usize)]) -> Vec<BasisView<'_>> {
    t.iter()
        .map(|(t, bs)| BasisView {
            ndofs: t.ndofs,
            block: *bs,
            dim: t.dim,
            values: &t.values,
            derivs: &t.derivs,
        })
        .collect()
}

fn kernel_err(cells: &[i32], e: fem_form::FormError) -> AssemblyError {
    AssemblyError::Kernel {
        cells: cells.iter().take(8).copied().collect(),
        msg: e.to_string(),
    }
}

//! Assembled systems and how two of them are compared: with a module and
//! with the reference evaluator in its place.

use std::collections::BTreeMap;

use fem_assembly::CsrMatrix;
use fem_exec::system::{At, Op, System};
use fem_ids::codes;
use fem_schema::ErrorObject;
use fem_shm::{Backing, SegmentSpec};
use fem_space::FunctionSpace;
use toml::{Table, Value};

use crate::ctx::{R, Rig, contract, difference, largest, skip, within};
use crate::geo::numbers;
use crate::problems;

/// What a problem assembles to at one state.
#[derive(Debug, Default)]
pub struct Assembled {
    /// Matrices without boundary conditions, by what they are.
    pub matrices: BTreeMap<String, CsrMatrix>,
    /// Vectors.
    pub vectors: BTreeMap<String, Vec<f64>>,
}

/// The equations alone: no boundary conditions, which would hide rows, and
/// no checks of the result.
pub fn bare(problem: &Table) -> Table {
    let mut p = problem.clone();
    for k in ["bc", "constraint", "expect", "convergence", "output"] {
        p.remove(k);
    }
    p
}

/// A state near one half, with small slopes: safe for logarithms and for
/// the determinant of a deformation. The closer the nodes are, the smaller
/// its steps, so that a fine mesh does not make the slopes larger.
pub fn state(n: usize) -> Vec<f64> {
    let step = 0.005 * (100.0 / n.max(100) as f64).sqrt();
    numbers(n).iter().map(|x| 0.5 + step * x).collect()
}

/// Gives every qp_state field numbers between 1 and 2.
pub fn fill_points(rig: &Rig, sys: &System) -> R {
    for f in &sys.points {
        let v: Vec<f64> = numbers(f.len).iter().map(|x| 1.5 + 0.5 * x).collect();
        let spec = SegmentSpec {
            bytes: 8 * v.len(),
            backing: Backing::Heap,
        };
        let s = rig.alloc().alloc(spec);
        let s = s.map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        fem_exec::engine::Engine::write_slot(&s, &v)?;
        f.set(s);
    }
    Ok(())
}

/// The operators of the system of `rig` at time `t` and state `u`: of a
/// stationary problem the residual and its Jacobian; of a time problem the
/// matrices M and C, and K u - F with its derivative. How the equation is
/// split between K and F is the writer's choice.
pub fn assemble(rig: &Rig, t: f64, u: &[f64]) -> R<Assembled> {
    let sys = rig.engine.system()?;
    fill_points(rig, &sys)?;
    let u = u.to_vec();
    rig.par(move |ctx| {
        let mut out = Assembled::default();
        let at = At::state(t, &u);
        if !sys.forms.transient() {
            let j = sys.raw_matrix(ctx, &[(1.0, &sys.jacobian)], at)?;
            out.matrices.insert("the Jacobian".into(), j);
            let r = sys.vector(ctx, &sys.residual, at)?;
            out.vectors.insert("the residual".into(), r);
            return Ok(out);
        }
        for (name, op) in sys.named.iter().filter(|(n, _)| *n != "K") {
            let m = sys.raw_matrix(ctx, &[(1.0, op)], at)?;
            out.matrices.insert(name.clone(), m);
        }
        let k = sys.named.get("K");
        let mut terms: Vec<(f64, &Op)> = k.map(|k| (1.0, k)).into_iter().collect();
        let mut v = match terms.is_empty() {
            true => vec![0.0; sys.n()],
            false => sys.action(ctx, &terms, &u, at)?,
        };
        if let Some(f) = &sys.rhs {
            let f = sys.vector(ctx, f, at)?;
            v.iter_mut().zip(f).for_each(|(v, f)| *v -= f);
        }
        terms.extend(sys.rhs_jacobian.as_ref().map(|j| (-1.0, j)));
        let j = sys.raw_matrix(ctx, &terms, at)?;
        out.matrices.insert("the derivative of K u - F".into(), j);
        out.vectors.insert("K u - F".into(), v);
        Ok(out)
    })
}

/// The entries of a matrix by row and column.
fn entries(a: &CsrMatrix) -> BTreeMap<(usize, i32), f64> {
    let p = &a.pattern;
    let of = |r: usize| p.indptr[r] as usize..p.indptr[r + 1] as usize;
    let all = (0..p.rows).flat_map(|r| of(r).map(move |k| ((r, p.indices[k]), a.data[k])));
    all.collect()
}

/// Largest difference between two matrices, relative to the largest entry.
pub fn apart(a: &CsrMatrix, b: &CsrMatrix) -> f64 {
    let (mut x, y) = (entries(a), entries(b));
    let scale = largest(&b.data)
        .max(largest(&a.data))
        .max(f64::MIN_POSITIVE);
    for (k, v) in y {
        *x.entry(k).or_default() -= v;
    }
    largest(&x.into_values().collect::<Vec<_>>()) / scale
}

/// The largest difference between a matrix and its transpose, relative.
pub fn skewness(a: &CsrMatrix) -> f64 {
    let e = entries(a);
    let scale = largest(&a.data).max(f64::MIN_POSITIVE);
    let d = e.iter().map(|((i, j), v)| {
        let other = e.get(&(*j as usize, *i as i32)).copied();
        (v - other.unwrap_or(0.0)).abs()
    });
    d.fold(0.0, f64::max) / scale
}

/// Compares every operator of `a` with the one of `b`.
pub fn same(a: &Assembled, b: &Assembled, tol: f64, what: &str) -> R {
    let names = |x: &Assembled| x.matrices.keys().cloned().collect::<Vec<_>>();
    if names(a) != names(b) {
        return contract(format!(
            "{what}: the matrices {:?}, expected {:?}",
            names(a),
            names(b)
        ));
    }
    for (n, m) in &a.matrices {
        let r = &b.matrices[n];
        if m.pattern.rows != r.pattern.rows {
            return contract(format!(
                "{what}: {} unknowns, expected {}",
                m.pattern.rows, r.pattern.rows
            ));
        }
        within(apart(m, r), tol, || format!("{what}: {n}"))?;
    }
    for (n, v) in &a.vectors {
        // Terms may cancel: what a small vector is, the matrix says.
        let size = a.matrices.values().map(|m| largest(&m.data));
        let scale = size.fold(largest(&b.vectors[n]), f64::max);
        let off = difference(v, &b.vectors[n]);
        within(off / scale.max(f64::MIN_POSITIVE), tol, || {
            format!("{what}: {n}")
        })?;
    }
    Ok(())
}

/// The dofs that no facet of the boundary touches.
pub fn interior(space: &FunctionSpace) -> R<Vec<bool>> {
    let mesh = space.mesh();
    let g = crate::geo::Geo::new(mesh)?;
    let mut boundary = vec![false; g.points.len()];
    for (_, sides) in g.facets().iter().filter(|(_, s)| s.len() == 1) {
        for &(c, f) in sides {
            for v in g.facet_vertices(&g.cells[c], f) {
                boundary[v as usize] = true;
            }
        }
    }
    let edge: Vec<_> = (0..boundary.len())
        .filter(|&i| boundary[i])
        .map(|i| g.points[i])
        .collect();
    let Some(at) = space.dofmap().node_coords() else {
        return skip("the dofs have no points");
    };
    let bs = space.dofmap().block_size();
    // A dof on a boundary facet lies between its vertices, so within half
    // a cell of one; the test meshes are finer than that.
    let near = |x: &[f64; 3]| edge.iter().any(|p| crate::geo::distance(p, x) < 1e-9);
    let sides = |x: &[f64; 3]| (0..2).any(|a| x[a].abs() < 1e-9 || (x[a] - 1.0).abs() < 1e-9);
    let one = |x: &[f64; 3]| !near(x) && !sides(x);
    Ok(at.iter().flat_map(|x| vec![one(x); bs]).collect())
}

/// Puts the unit square (or cube) with moved inner points in place of the
/// problem's mesh.
pub fn distorted(p: &mut Table, dim: u8) {
    let (cell, n) = if dim == 3 { ("tet", 2) } else { ("tri", 4) };
    problems::mesh(p, cell, n, true);
    for k in ["geometry", "mesh", "mesh_transform"] {
        p.remove(k);
    }
}

/// The units and coefficients that a slot leaves as they are.
pub fn weak_form(p: &Table) -> Option<&Value> {
    p.get("equations")?.get("weak_form")
}

/// An error that says what the module does not take.
pub fn refusal(e: &ErrorObject) -> bool {
    let e = crate::ctx::innermost(e);
    e.category() == fem_ids::Category::Unsupported
        || e.code.as_str() == codes::MODULE_NOT_IMPLEMENTED.0
        || e.code.as_str() == codes::FORM_UNSUPPORTED.0
}

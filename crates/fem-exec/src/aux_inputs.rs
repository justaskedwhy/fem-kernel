//! Auxiliary inputs of a linear solver (D-025): where the dofs are, the
//! near null space and the fields' blocks. A linalg module gets the ones
//! its manifest names in `aux_ports`.

use std::sync::Arc;

use fem_pxf::types::{Array, FieldSplit};
use fem_pxf::{DType, PxfBuilder, PxfObject};
use fem_schema::ErrorObject;
use fem_shm::Allocator;
use fem_units::Unit;
use serde_json::json;

use crate::system::{FieldSpace, System};

type Res<T> = Result<T, ErrorObject>;

fn pxf(e: fem_pxf::PxfError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

/// A dense table, one row per dof.
fn table(
    alloc: &Allocator,
    name: &str,
    cols: usize,
    unit: Unit,
    data: &[f64],
) -> Res<Arc<PxfObject>> {
    let mut b = PxfBuilder::of::<Array>(alloc, json!({ "name": name })).shared();
    let shape = [data.len() / cols, cols];
    let s = b
        .array("values", DType::F64, &shape, Some(unit))
        .map_err(pxf)?;
    b.fill_from(s, data).map_err(pxf)?;
    b.finish().map(Arc::new).map_err(pxf)
}

/// The points of a field's nodes, where its space has them.
fn points(f: &FieldSpace) -> Option<&[[f64; 3]]> {
    f.space.dofmap().node_coords()
}

/// `dof_coords`: the point of every dof, `(n, 3)`. `None` when a space has
/// no nodes.
fn dof_coords(sys: &System, alloc: &Allocator) -> Res<Option<Arc<PxfObject>>> {
    let mut all = Vec::with_capacity(3 * sys.n());
    for f in &sys.fields {
        let Some(x) = points(f) else {
            return Ok(None);
        };
        for p in x {
            for _ in 0..f.def.ncomp {
                all.extend(p);
            }
        }
    }
    table(alloc, "dof_coords", 3, sys.mesh.length_unit(), &all).map(Some)
}

/// The planes a body can turn in.
fn planes(dim: usize) -> &'static [(usize, usize)] {
    match dim {
        2 => &[(0, 1)],
        3 => &[(1, 2), (2, 0), (0, 1)],
        _ => &[],
    }
}

/// `near_nullspace`, `(n, k)`: for a field with one component per
/// direction the rigid-body modes, for any other field one constant per
/// component. Every field has columns of its own. Rotations are about the
/// middle of the nodes and scaled to at most 1.
fn near_nullspace(sys: &System, alloc: &Allocator) -> Res<Arc<PxfObject>> {
    let dim = usize::from(sys.mesh.gdim);
    let turns = |f: &FieldSpace| match points(f) {
        Some(_) if f.def.ncomp == dim => planes(dim),
        _ => &[],
    };
    let k: usize = sys
        .fields
        .iter()
        .map(|f| f.def.ncomp + turns(f).len())
        .sum();
    let mut all = vec![0.0; sys.n() * k];
    let mut first = 0;
    for f in &sys.fields {
        let nc = f.def.ncomp;
        for d in f.range() {
            all[d * k + first + (d - f.start) % nc] = 1.0;
        }
        first += nc;
        let turns = turns(f);
        if let Some(x) = points(f).filter(|x| !turns.is_empty() && !x.is_empty()) {
            let mut lo = x[0];
            let mut hi = x[0];
            for p in x {
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
            let half = (0..3).map(|a| 0.5 * (hi[a] - lo[a])).fold(0.0, f64::max);
            let scale = if half > 0.0 { 1.0 / half } else { 1.0 };
            for (n, p) in x.iter().enumerate() {
                let at = |a: usize| scale * (p[a] - 0.5 * (lo[a] + hi[a]));
                for (j, &(a, b)) in turns.iter().enumerate() {
                    let row = |c: usize| (f.start + n * nc + c) * k + first + j;
                    all[row(a)] = -at(b);
                    all[row(b)] = at(a);
                }
            }
        }
        first += turns.len();
    }
    table(alloc, "near_nullspace", k, Unit::ONE, &all)
}

/// `field_split`: the range and block size of every field.
fn field_split(sys: &System, alloc: &Allocator) -> Res<Arc<PxfObject>> {
    let meta = json!({ "fields": split(sys) });
    PxfBuilder::of::<FieldSplit>(alloc, meta)
        .finish()
        .map(Arc::new)
        .map_err(pxf)
}

/// The fields' ranges, as `FieldSplit` and `TimeSystem` list them.
pub fn split(sys: &System) -> Vec<serde_json::Value> {
    let one = |x: &FieldSpace| {
        json!({"field": x.def.name, "start": x.start, "size": x.space.num_dofs(),
               "block_size": x.def.ncomp, "units": x.def.unit.canonical()})
    };
    sys.fields.iter().map(one).collect()
}

/// The input `port` for matrices of `sys`; `None` when the space cannot
/// give it.
pub fn build(sys: &System, alloc: &Allocator, port: &str) -> Res<Option<Arc<PxfObject>>> {
    match port {
        "dof_coords" => dof_coords(sys, alloc),
        "near_nullspace" => near_nullspace(sys, alloc).map(Some),
        "field_split" => field_split(sys, alloc).map(Some),
        _ => Ok(None),
    }
}

//! What postprocessors and writers get: `Solution` objects of single
//! fields, and `Field` objects with values at the mesh nodes.

use std::sync::Arc;

use fem_ids::codes;
use fem_mesh::CellBlock;
use fem_pxf::{DType, PxfBuilder, PxfObject};
use fem_schema::ErrorObject;
use fem_shm::Allocator;
use fem_space::{BasisTable, EVALUATE_CELLS};
use fem_units::Unit;
use serde_json::json;

use crate::engine::Res;
use crate::system::FieldSpace;

fn pxf(e: fem_pxf::PxfError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

fn space(e: fem_space::SpaceError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string()).with_stage("write")
}

/// The values of one field at one output time (`Solution/1.0`).
pub fn solution(a: &Allocator, u: &[f64], unit: Unit, t: f64, step: u64) -> Res<Arc<PxfObject>> {
    let meta = json!({"time": t, "step": step});
    let mut b = PxfBuilder::of::<fem_pxf::types::Solution>(a, meta);
    let s = b
        .array("values", DType::F64, &[u.len()], Some(unit))
        .map_err(pxf)?;
    b.fill_from(s, u).map_err(pxf)?;
    Ok(Arc::new(b.finish().map_err(pxf)?))
}

/// The field at the mesh nodes, components last. Where cells disagree at a
/// node (discontinuous elements) it is their mean.
pub fn node_values(f: &FieldSpace, u: &[f64]) -> Res<Vec<f64>> {
    let mesh = f.space.mesh();
    let nc = f.def.ncomp;
    let mut sum = vec![0.0; mesh.num_points() * nc];
    let mut count = vec![0u32; mesh.num_points()];
    let starts = mesh.block_starts();
    let err = |e: fem_pxf::PxfError| ErrorObject::new(e.code(), e.to_string());
    for (b, blk) in mesh.blocks().iter().enumerate() {
        let CellBlock::Fixed {
            refcell,
            order,
            conn,
            ..
        } = blk
        else {
            continue;
        };
        // Basis values at the block's mesh nodes.
        let points = refcell.layout(*order).map(|l| l.points.clone());
        let points = points.unwrap_or_default();
        if f.space.elements()[b].evaluates() {
            let conn: Vec<i32> = conn.to_vec().map_err(err)?;
            let cells: Vec<i32> = (starts[b] as i32..starts[b + 1] as i32).collect();
            let nodes = conn.chunks(EVALUATE_CELLS * points.len().max(1));
            for (part, nodes) in cells.chunks(EVALUATE_CELLS).zip(nodes) {
                let v = f.space.evaluate(b as u16, part, u, &points);
                let v = v.map_err(space)?.unwrap_or_default();
                for (&p, v) in nodes.iter().zip(v.chunks_exact(nc)) {
                    let p = p as usize;
                    count[p] += 1;
                    let own = &mut sum[p * nc..][..nc];
                    own.iter_mut().zip(v).for_each(|(s, v)| *s += v);
                }
            }
            continue;
        }
        let mut t = BasisTable::default();
        f.space.elements()[b]
            .tabulate(&points, 0, &mut t)
            .map_err(space)?;
        let conn: Vec<i32> = conn.to_vec().map_err(err)?;
        let cells: Vec<i32> = (starts[b] as i32..starts[b + 1] as i32).collect();
        let mut on = f.space.extractor(b as u16, &cells);
        for (c, nodes) in conn.chunks_exact(t.npts.max(1)).enumerate() {
            let d = on.coefficients(c, u).map_err(space)?;
            for (q, &p) in nodes.iter().enumerate() {
                let p = p as usize;
                count[p] += 1;
                for i in 0..t.ndofs {
                    let n = t.value(q, i);
                    for s in 0..nc {
                        sum[p * nc + s] += n * d[i * nc + s];
                    }
                }
            }
        }
    }
    for (v, n) in sum.chunks_exact_mut(nc).zip(&count) {
        v.iter_mut().for_each(|x| *x /= f64::from((*n).max(1)));
    }
    if sum.iter().any(|v| !v.is_finite()) {
        return Err(ErrorObject::new(
            codes::ASSEMBLY_NONFINITE,
            format!("the values of {} are not finite", f.def.name),
        ));
    }
    Ok(sum)
}

/// [`node_values`] as a `Field/1.0` object.
pub fn node_field(a: &Allocator, f: &FieldSpace, u: &[f64]) -> Res<PxfObject> {
    let v = node_values(f, u)?;
    let nc = f.def.ncomp;
    let meta = json!({"location": "node", "name": f.def.name, "units": f.def.unit.canonical()});
    let mut b = PxfBuilder::of::<fem_pxf::types::Field>(a, meta);
    let shape = [v.len() / nc, nc];
    let shape = if nc == 1 { &shape[..1] } else { &shape[..] };
    let s = b
        .array("values", DType::F64, shape, Some(f.def.unit))
        .map_err(pxf)?;
    b.fill_from(s, &v).map_err(pxf)?;
    b.finish().map_err(pxf)
}

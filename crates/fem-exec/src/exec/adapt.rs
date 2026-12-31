//! `[adapt]`: solve, estimate, refine, and again. The indicator of a
//! postprocessor goes to the mesh transform, and what the transform says
//! of its mesh (the parent map, constraints between nodes) is used on the
//! next one: the solution moves there as the first guess of its solve.

use fem_pxf::types::Field;
use fem_pxf::{DType, PxfBuilder};
use fem_space::{CellMap, FunctionSpace};

use super::*;
use crate::system::FieldSpace;

/// How far outside of its old cell, in sizes of a cell, a new point may lie:
/// a transform may move the points of a curved boundary out to it.
const MOVED: f64 = 0.5;

/// An error per cell, and that of the whole.
struct Estimate {
    cells: Vec<f64>,
    total: f64,
    unit: Unit,
}

/// What is known of the current mesh and of the step to it.
#[derive(Default)]
pub(super) struct Adapting {
    estimate: Option<Estimate>,
    /// The spaces before the last step, the solution on them, and which old
    /// cell each new one lies in.
    moved: Option<(Vec<Arc<FunctionSpace>>, Vec<f64>, CellMap)>,
    /// The state the solve would start from without `moved`.
    pub(super) plain: Option<Vec<f64>>,
    /// Rows between the nodes of the current mesh, from its transform.
    pub(super) constraints: Option<Arc<PxfObject>>,
    /// The last step left the mesh as it was.
    same: bool,
    /// Cells, dofs and estimate of every mesh.
    meshes: Vec<Value>,
}

impl Adapting {
    /// A level begins. Its first box still needs the estimate of the one
    /// before; after that it is of no use.
    pub fn begin(&mut self) {
        self.same = false;
    }
}

fn wrong(p: &SlotUse, m: String) -> ErrorObject {
    ErrorObject::new(codes::HOST_PORT_TYPE, format!("{}: {m}", p.record.label()))
        .with_module(p.record.id.as_str())
        .with_stage("postprocess")
}

impl Run {
    /// No finer level follows this one, whose outputs are the run's.
    pub(super) fn last_level(&self) -> bool {
        let Some(a) = &self.adapt else {
            return self.level + 1 == self.level_count();
        };
        let e = self.adapting.estimate.as_ref();
        let cells = self.stats.get("cells").and_then(Value::as_u64);
        self.level + 1 >= a.levels
            || self.adapting.same
            || cells.is_some_and(|c| c >= a.max_cells as u64)
            || e.is_some_and(|e| a.tolerance.is_some_and(|t| e.total <= t))
    }

    /// The indicator of a postprocessor, checked, as a field with a value
    /// per cell for the output. The one `[adapt]` asks for is noted.
    pub(super) fn indicator(
        &mut self,
        p: &SlotUse,
        f: &FieldSpace,
        o: &Arc<PxfObject>,
    ) -> Res<Arc<PxfObject>> {
        let bad = |m: String| self.host.save_bad("indicator", o, wrong(p, m));
        let a = o.array("values").map_err(pxf_err)?;
        let v: Vec<f64> = a.to_vec().map_err(pxf_err)?;
        let n = f.space.mesh().num_cells();
        if v.len() != n {
            return Err(bad(format!("{} indicators for {n} cells", v.len())));
        }
        if let Some(k) = v.iter().position(|x| !(x.is_finite() && *x >= 0.0)) {
            return Err(bad(format!("the indicator of cell {k} is {}", v[k])));
        }
        let unit = a.unit().unwrap_or(Unit::ONE);
        let total = o.meta()["total"].as_f64();
        let total = total.unwrap_or_else(|| v.iter().map(|x| x * x).sum::<f64>().sqrt());
        let field = self.cell_field(&v, unit)?;
        let ours = |a: &fem_plan::expect::Adapt| a.slot == p.slot && a.field == f.def.name;
        if self.adapt.as_ref().is_some_and(ours) {
            // Several outputs of one mesh: it must be good for all of them.
            let e = self.adapting.estimate.get_or_insert(Estimate {
                cells: vec![0.0; n],
                total: 0.0,
                unit,
            });
            e.total = e.total.max(total);
            for (e, v) in e.cells.iter_mut().zip(&v) {
                *e = e.max(*v);
            }
        }
        Ok(field)
    }

    fn cell_field(&self, v: &[f64], unit: Unit) -> Res<Arc<PxfObject>> {
        let meta = json!({"location": "cell", "name": "indicator"});
        let alloc = self.eng.alloc_of("mesh");
        let mut b = PxfBuilder::of::<Field>(&alloc, meta);
        let s = b.array("values", DType::F64, &[v.len()], Some(unit));
        b.fill_from(s.map_err(pxf_err)?, v).map_err(pxf_err)?;
        Ok(Arc::new(b.finish().map_err(pxf_err)?))
    }

    /// The estimate for the mesh transform, if this is the step of
    /// `[adapt]`.
    pub(super) fn error_field(&self) -> Res<Option<Arc<PxfObject>>> {
        match &self.adapting.estimate {
            Some(e) => self.cell_field(&e.cells, e.unit).map(Some),
            None => Ok(None),
        }
    }

    /// Keeps what a transform says of its mesh besides the mesh: the parent
    /// map, with the number each new cell has in it when that is another
    /// one, and the constraints.
    pub(super) fn refined(
        &mut self,
        old: &PxfObject,
        new: &PxfObject,
        parent: Option<(&Arc<PxfObject>, Option<&[usize]>)>,
        constraints: Option<&Arc<PxfObject>>,
    ) -> Res<()> {
        self.adapting.constraints = constraints.cloned();
        if self.adapting.estimate.take().is_none() {
            return Ok(());
        }
        let cells = fem_host::negotiate::cells;
        self.adapting.same = cells(old) == cells(new);
        let (Some((p, order)), Some((u, _))) = (parent, &self.last) else {
            return Ok(());
        };
        let map = CellMap::from_pxf(p).map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        let map = match order {
            Some(from) => map.reordered(from),
            None => map,
        };
        let sys = self.eng.system()?;
        let spaces = sys.fields.iter().map(|f| f.space.clone()).collect();
        self.adapting.moved = Some((spaces, u.clone(), map));
        Ok(())
    }

    /// The solution on the mesh before, moved to this one.
    pub(super) fn moved_state(&mut self, sys: &Arc<System>, t: f64) -> Res<Option<Vec<f64>>> {
        let Some((spaces, old, map)) = self.adapting.moved.take() else {
            return Ok(None);
        };
        let s = sys.clone();
        let moved = self.eng.par("transfer", move |ctx| {
            let mut u = vec![0.0; s.n()];
            let mut first = 0;
            for (f, from) in s.fields.iter().zip(&spaces) {
                let n = from.num_dofs();
                let v = &old[first..first + n];
                let v = f.space.transfer_near(ctx, from, v, &map, MOVED);
                let v = v.map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
                u[f.range()].copy_from_slice(&v);
                first += n;
            }
            Ok(u)
        });
        match moved {
            Ok(u) => sys.apply_constraints(&u, t, 0, false).map(Some),
            // It is only a first guess: without it the solve starts from the
            // initial values, as on the first mesh.
            Err(e) if e.code.as_str() == codes::SPACE_CELL_MAP.as_str() => {
                let m = format!(
                    "the solve on this mesh starts from the initial values, because the solution on the last mesh could not be moved to it: {}",
                    e.message
                );
                let w = ErrorObject::new(warnings::ADAPT_FIRST_GUESS, m);
                self.host.warn(w.with_stage("mesh_transform").with_hint("the answer is the same when the solver converges, after more iterations; a nonlinear problem may not converge"));
                Ok(None)
            }
            // An element without points of its own.
            Err(e) => {
                tracing::info!(target: "plan", "the solution is not moved to the new mesh: {}", e.message);
                Ok(None)
            }
        }
    }

    /// A line of the report for the mesh just solved on.
    pub(super) fn note_mesh(&mut self, cells: usize, dofs: usize) {
        if self.adapt.is_none() {
            return;
        }
        let e = self.adapting.estimate.as_ref().map(|e| e.total);
        tracing::info!(target: "plan", cells, dofs, estimate = e, "adapted mesh solved");
        let row = json!({"cells": cells, "dofs": dofs, "estimate": e});
        self.adapting.meshes.push(row);
        self.stats.insert("adapt", json!(self.adapting.meshes));
    }

    /// Says so when the meshes ran out before the error was small enough.
    pub(super) fn end_adapt(&mut self) {
        let wanted = self.adapt.as_ref().and_then(|a| a.tolerance);
        let found = self.adapting.estimate.as_ref().map(|e| e.total);
        if let (Some(t), Some(e)) = (wanted, found) {
            if e > t {
                let m = format!(
                    "the error estimate is {e:.3e} after {} meshes, above the tolerance {t:.3e}",
                    self.adapting.meshes.len()
                );
                let w = ErrorObject::new(warnings::ADAPT_TOLERANCE, m);
                self.host.warn(w.with_stage("mesh_transform"));
            }
        }
    }
}

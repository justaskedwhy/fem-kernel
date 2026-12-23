//! Modules that replace several stages in place (D-014). The kernel sees
//! what goes in and what comes out, and checks that.

use super::build::{mesh_output, not_yet};
use super::*;
use crate::conditions::Conditions;
use crate::sched::Work;
use crate::system::{FieldSpace, Operators};
use fem_mesh::CellBlock;
use fem_plan::resolve::SpanUse;

fn blame(s: &SpanUse, code: fem_ids::ErrorCode, m: String) -> ErrorObject {
    ErrorObject::new(code, m)
        .with_stage(s.slot.stage)
        .with_module(s.slot.record.id.as_str())
}

/// The dof of every component at every mesh node, for a field that
/// interpolates between the mesh nodes; `usize::MAX` where no cell is.
fn node_dofs(f: &FieldSpace) -> Res<Vec<usize>> {
    let mesh = f.space.mesh();
    let nc = f.def.ncomp;
    let mut at = vec![usize::MAX; mesh.num_points() * nc];
    let starts = mesh.block_starts();
    for (b, blk) in mesh.blocks().iter().enumerate() {
        let CellBlock::Fixed { conn, .. } = blk else {
            continue;
        };
        let conn: Vec<i32> = conn.to_vec().map_err(pxf_err)?;
        let width = conn.len() / (starts[b + 1] - starts[b]).max(1);
        for (c, nodes) in conn.chunks(width.max(1)).enumerate() {
            // Element functions and mesh nodes are in the same order
            // (D-017).
            let dofs = f.space.dofmap().cell_dofs(starts[b] + c);
            for (i, &p) in nodes.iter().enumerate() {
                for s in 0..nc {
                    at[p as usize * nc + s] = f.start + dofs[i * nc + s] as usize;
                }
            }
        }
    }
    Ok(at)
}

/// The values of one field from the module's object, checked.
fn nodal(s: &SpanUse, f: &FieldSpace, o: &PxfObject, units: bool) -> Res<Vec<f64>> {
    let name = &f.def.name;
    let unit = o.get("values").and_then(|a| a.unit()).unwrap_or(Unit::ONE);
    if units && unit != f.def.unit {
        let (got, want) = (unit.canonical(), f.def.unit.canonical());
        let m = format!("the solution {name} is in {got}, the field in {want}");
        return Err(blame(s, codes::UNITS_MISMATCH, m));
    }
    let v = fem_assembly::vector_from_pxf(o).map_err(asm_err)?;
    let want = f.space.mesh().num_points() * f.def.ncomp;
    if v.len() != want {
        let m = format!(
            "the solution {name} has {} values; one per mesh node and component are {want}",
            v.len()
        );
        return Err(blame(s, codes::HOST_PORT_TYPE, m));
    }
    Ok(v)
}

impl Run {
    /// Calls the module and takes over the mesh and the solution.
    pub(super) fn span(&mut self, s: &SpanUse) -> Res<Flow> {
        let u = &s.slot;
        if s.replaces("solve") {
            // Nothing of an earlier level is left for the services.
            *self.eng.sys.write().unwrap_or_else(|e| e.into_inner()) = None;
        }
        let id = self.slot_instance(u)?;
        let problem = serde_json::to_value(&self.problem.doc)
            .map_err(|e| ErrorObject::new(codes::PLAN_JSON, e.to_string()))?;
        let mut spec = CallSpec::run("run")
            .param("problem", problem)
            .param("level", json!(self.level));
        let mesh = self.mesh.take();
        if let Some(m) = &mesh {
            spec = spec.input("mesh", m.clone());
        }
        spec.stage = Some(fem_ids::StageId::new(u.stage));
        let out = self.host.call(id, spec)?;
        self.mesh = match s.replaces("mesh") || s.replaces("mesh_transform") {
            true => Some(self.own_ordering(mesh_output(&out, u, u.stage)?, u)?),
            false => mesh,
        };
        self.solved.clear();
        let fields = self.forms.fields.iter().filter(|_| s.replaces("solve"));
        for (k, f) in fields.enumerate() {
            let port = item("solution", k);
            let o = out.output(&port).cloned().ok_or_else(|| {
                let m = format!("{} returned no {port} ({})", u.record.label(), f.name);
                blame(s, codes::HOST_PORT_TYPE, m)
            })?;
            self.solved.push(o);
        }
        Ok(Flow::Next)
    }

    /// The module's solution has values at the mesh nodes: every field
    /// gets the degree of the mesh.
    pub(super) fn nodal_fields(&mut self, mesh: &Mesh) -> Res<()> {
        let orders = mesh.blocks().iter().map(|b| match b {
            CellBlock::Fixed { order, .. } => *order,
            _ => 0,
        });
        let orders: std::collections::BTreeSet<u8> = orders.collect();
        let one = orders.first().filter(|o| orders.len() == 1 && **o > 0);
        let Some(&order) = one else {
            let s = self.pipe.solver().ok_or_else(|| not_yet("the module"))?;
            let m = "the solution is read at the mesh nodes, which needs cells of one order";
            return Err(blame(s, codes::PLAN_SPAN, m.into()));
        };
        for f in &mut self.forms.fields {
            f.degree = order;
        }
        Ok(())
    }

    /// The module's solution becomes the run's.
    pub(super) fn commit_solved(&mut self) -> Res<Work<Run>> {
        let s = self.pipe.solver().cloned();
        let s = s.ok_or_else(|| not_yet("the module"))?;
        let fields = self.field_spaces();
        let b = std::mem::take(&mut self.build);
        let solved = std::mem::take(&mut self.solved);
        let emitted = self.eng.take_emitted();
        let units = self.ucx.check == fem_plan::units::Check::Error;
        let end = self.times.as_ref().map_or(0.0, |t| t.end);
        Ok(Work::pool(
            move |ctx| {
                let mesh = b.mesh.ok_or_else(|| not_yet("the mesh"))?;
                let forms = b.forms.ok_or_else(|| not_yet("the form"))?;
                let (mut to, mut u) = (Vec::new(), Vec::new());
                for (f, o) in fields.iter().zip(&solved) {
                    to.extend(node_dofs(f)?);
                    u.extend(nodal(&s, f, o, units)?);
                }
                let mut d = Diags::default();
                let (held, ops) = (Conditions::default(), Operators::none());
                let sys = System::new(ctx, mesh, fields, forms, held, ops, &mut d);
                let sys = sys.ok_or_else(|| not_yet("the system"))?;
                let t = solved.first().and_then(|o| o.meta()["time"].as_f64());
                let t = t.unwrap_or(end);
                // The end is written once, also if the module emitted it.
                let before = emitted.into_iter().filter(|(at, _)| *at != t);
                let mut all = Vec::new();
                for (t, v) in before.chain([(t, u)]) {
                    if v.len() != to.len() || v.iter().any(|x| !x.is_finite()) {
                        let m = format!(
                            "the state at t = {t} must be {} finite values, field after field",
                            to.len()
                        );
                        return Err(blame(&s, codes::HOST_PORT_TYPE, m));
                    }
                    let mut u = vec![0.0; sys.n()];
                    for (&dof, x) in to.iter().zip(v) {
                        if let Some(y) = u.get_mut(dof) {
                            *y = x;
                        }
                    }
                    all.push((t, u));
                }
                Ok((sys, all))
            },
            |r: &mut Run, (sys, all)| {
                r.stats.insert("dofs", json!(sys.n()));
                *r.eng.sys.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(sys));
                r.last = all.last().map(|(t, u)| (u.clone(), *t));
                let due = all.into_iter().enumerate();
                r.due
                    .extend(due.map(|(k, (t, u))| Due::now(u, t, k as u64)));
                Ok(Flow::Next)
            },
        ))
    }
}

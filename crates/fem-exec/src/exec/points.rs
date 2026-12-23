//! When the qp_state fields change (D-041): at the start of a solve, and
//! once for every accepted solution.

use super::*;
use crate::system::At;

impl Run {
    /// Room for the qp_state fields in the store (and its checkpoints).
    pub(super) fn open_points(&self, sys: &System) -> Res<()> {
        for p in &sys.points {
            let (name, bytes) = (p.def.name.clone(), p.len * 8);
            self.eng.with_store_ctx("qp_state", move |st, ctx| {
                let owner = Owner::Kernel("qp_state");
                st.qp_open(ctx, &name, bytes, owner).map_err(store_err)
            })?;
        }
        self.see_points(sys)
    }

    /// The committed copies changed places.
    pub(super) fn see_points(&self, sys: &System) -> Res<()> {
        let st = self.eng.store();
        for p in &sys.points {
            p.set(st.qp_committed(&p.def.name).map_err(store_err)?.clone());
        }
        Ok(())
    }

    /// The values the fields start with (D-036).
    pub(super) fn start_points(&self, sys: &Arc<System>, t: f64) -> Res<()> {
        for (i, p) in sys.points.iter().enumerate() {
            let given = self.problem.doc.initial.get(&p.def.name);
            let given = given.and_then(|g| g.extra.get("value"));
            let given = given.and_then(|v| self.ucx.values(v, p.def.ncomp).ok());
            let s = sys.clone();
            let v = self.eng.par("qp_state", move |ctx| {
                s.first_points(ctx, i, given.as_deref(), t)
            })?;
            let st = self.eng.store();
            let to = st.qp_committed(&p.def.name).map_err(store_err)?;
            Engine::write_slot(to, &v)?;
        }
        Ok(())
    }

    /// Has the modules write the new values for an accepted solution into
    /// the open step.
    pub(super) fn write_points(&self, sys: &Arc<System>, u: &[f64], t: f64) -> Res<()> {
        if sys.writers.is_empty() {
            return Ok(());
        }
        let (s, u) = (sys.clone(), u.to_vec());
        let new = self.eng.par("qp_state", move |ctx| {
            let at = At {
                u: Some(&u),
                ..At::time(t)
            };
            s.new_points(ctx, at)
        })?;
        let st = self.eng.store();
        for (name, v) in new {
            Engine::write_slot(st.qp_trial(&name).map_err(store_err)?, &v)?;
        }
        Ok(())
    }

    /// The same without a time loop: a step of its own.
    pub(super) fn commit_points(&self, u: &[f64], t: f64) -> Res<()> {
        let sys = self.eng.system()?;
        if sys.writers.is_empty() {
            return Ok(());
        }
        let stage = self.eng.store().begin_step().map_err(store_err)?;
        if let Err(e) = self.write_points(&sys, u, t) {
            stage.discard(&mut self.eng.store());
            return Err(e);
        }
        self.eng.with_store_ctx("commit", move |st, ctx| {
            stage.commit(st, ctx).map_err(store_err)
        })?;
        self.see_points(&sys)
    }
}

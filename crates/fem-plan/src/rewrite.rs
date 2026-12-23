//! The `[[form_transform]]` modules (D-028): each gets the weak form as an
//! object and gives it back changed; the kernel checks the result like
//! text the user wrote. They run before lowering, so they are the one kind
//! of module that runs while the run is planned.

use std::sync::Arc;

use fem_form::{Symbols, WeakForm};
use fem_host::{CallSpec, Host, InstanceId};
use fem_ids::codes;
use fem_schema::ErrorObject;
use serde_json::Value;

use crate::diag::Diags;
use crate::resolve::SlotUse;

/// Takes the meta of an `AuxDecl/1.0` and lets the form name the field.
pub type Add<'a> = dyn FnMut(&Value, &mut Symbols) -> Result<(), String> + 'a;

/// The started modules, in order.
pub struct Rewriter {
    host: Arc<Host>,
    steps: Vec<(SlotUse, InstanceId)>,
}

impl std::fmt::Debug for Rewriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let slots = self.steps.iter().map(|(u, _)| &u.slot);
        f.debug_list().entries(slots).finish()
    }
}

impl Rewriter {
    /// Starts the modules; `None` when there are none or one does not start.
    pub fn start(host: &Arc<Host>, uses: &[SlotUse], d: &mut Diags) -> Option<Rewriter> {
        let mut steps = Vec::new();
        for u in uses {
            match host.start(&u.module_ref, &u.slot, Value::Object(u.params.clone())) {
                Ok(id) => steps.push((u.clone(), id)),
                Err(e) => {
                    d.object(&e, &u.slot);
                    return None;
                }
            }
        }
        (!steps.is_empty()).then(|| Rewriter {
            host: host.clone(),
            steps,
        })
    }

    /// The form after every module; an error names the module's slot. `add`
    /// takes the storage a module asks for (D-041).
    pub fn apply(
        &self,
        form: WeakForm,
        sym: &mut Symbols,
        add: &mut Add<'_>,
    ) -> Result<WeakForm, (String, ErrorObject)> {
        let mut form = form;
        for (u, id) in &self.steps {
            form = self
                .one(u, *id, &form, sym, add)
                .map_err(|e| (u.slot.clone(), e.with_module(u.record.id.as_str())))?;
        }
        Ok(form)
    }

    fn one(
        &self,
        u: &SlotUse,
        id: InstanceId,
        form: &WeakForm,
        sym: &mut Symbols,
        add: &mut Add<'_>,
    ) -> Result<WeakForm, ErrorObject> {
        let bad = |e: fem_form::FormError| ErrorObject::new(e.code(), e.to_string());
        let obj = fem_form::to_pxf(form, self.host.allocator()).map_err(bad)?;
        let mut spec = CallSpec::run("transform").input("form", Arc::new(obj));
        spec.stage = Some(fem_ids::StageId::new(u.stage));
        let out = self.host.call(id, spec)?;
        let new = out.output("form").ok_or_else(|| {
            ErrorObject::new(codes::HOST_PORT_TYPE, "transform: the module gave no form")
        })?;
        let storage = |p: &str| p == "storage" || p.starts_with("storage[");
        for (_, o) in out.outputs.iter().filter(|(p, _)| storage(p)) {
            let bad = |m: String| ErrorObject::new(codes::PLAN_PROBLEM, format!("storage {m}"));
            add(o.meta(), sym).map_err(bad)?;
        }
        fem_form::from_json(new.meta(), sym).map_err(bad)
    }
}

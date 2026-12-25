//! Hooks of the kind `event` (D-148): modules that hear of something at a
//! fixed point of the run. No hook of this version of the kernel is one;
//! what a new one needs is here: [`fem_plan::resolve::subscribers`] finds
//! the modules, [`tell`] calls them.

use std::collections::HashMap;

use fem_host::{CallSpec, Host, InstanceId};
use fem_plan::resolve::SlotUse;
use fem_schema::ErrorObject;
use serde_json::Value;

/// Calls every subscriber with the same params and inputs, one after another
/// in the order of the problem file. Inputs are read-only for a module like
/// those of every call, and nothing that one returns reaches the next or the
/// caller. The first error ends it, and the run.
pub fn tell(
    host: &Host,
    hook: &str,
    subscribers: &[SlotUse],
    started: &mut HashMap<String, InstanceId>,
    params: &serde_json::Map<String, Value>,
    inputs: &[(String, std::sync::Arc<fem_pxf::PxfObject>)],
) -> Result<(), ErrorObject> {
    for u in subscribers {
        let id = match started.get(&u.slot) {
            Some(id) => *id,
            None => {
                let id = host.start(&u.module_ref, &u.slot, Value::Object(u.params.clone()))?;
                started.insert(u.slot.clone(), id);
                id
            }
        };
        let mut spec = CallSpec::run(hook);
        spec.params = params.clone();
        spec.inputs = inputs.to_vec();
        spec.stage = Some(fem_ids::StageId::new(u.stage));
        host.call(id, spec)?;
    }
    Ok(())
}

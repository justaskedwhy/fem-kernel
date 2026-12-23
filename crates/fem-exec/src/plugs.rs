//! Module-backed spaces: the element and quadrature modules named in
//! `[fields.<name>.space]`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use fem_assembly::RuleSource;
use fem_assembly::quadrature::Rule;
use fem_host::plugs::ModuleElement;
use fem_host::{CallSpec, Host, InstanceId};
use fem_mesh::Mesh;
use fem_space::Element;
use serde_json::{Value, json};

use crate::engine::Res;
use crate::system::Elements;
use fem_plan::lower::FieldDef;
use fem_plan::resolve::SlotUse;

/// Quadrature rules from a quadrature/1 module, each asked for once.
struct ModuleRules {
    host: Arc<Host>,
    id: InstanceId,
    known: Mutex<HashMap<(String, u8), Rule>>,
}

impl ModuleRules {
    fn ask(&self, cell: &str, degree: u8) -> Result<Rule, String> {
        let spec = CallSpec::run("rule")
            .param("cell_type", json!(cell))
            .param("degree", json!(degree))
            .output("rule", "QuadratureRule");
        let out = self
            .host
            .call(self.id, spec)
            .map_err(|e| format!("{}: {}", e.code.as_str(), e.message))?;
        let r = out.output("rule").ok_or("the module returned no rule")?;
        let read = |path: &str| -> Result<Vec<f64>, String> {
            r.array(path)
                .and_then(|a| a.to_vec())
                .map_err(|e| e.to_string())
        };
        let (points, weights) = (read("points")?, read("weights")?);
        if weights.is_empty() || points.len() % weights.len() != 0 {
            return Err("points and weights do not match".into());
        }
        let dim = points.len() / weights.len();
        let points = (0..weights.len())
            .map(|q| {
                let mut x = [0.0; 3];
                x[..dim].copy_from_slice(&points[q * dim..(q + 1) * dim]);
                x
            })
            .collect();
        Ok(Rule { points, weights })
    }
}

impl RuleSource for ModuleRules {
    fn rule(&self, cell: &str, degree: u8) -> Result<Rule, String> {
        let key = (cell.to_string(), degree);
        let mut known = self.known.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = known.get(&key) {
            return Ok(r.clone());
        }
        let r = self
            .ask(cell, degree)
            .map_err(|e| format!("quadrature of degree {degree} on {cell}: {e}"))?;
        known.insert(key, r.clone());
        Ok(r)
    }
}

fn start(host: &Host, u: &SlotUse) -> Res<InstanceId> {
    host.start(&u.module_ref, &u.slot, Value::Object(u.params.clone()))
}

/// Starts the element module of a field: one element per cell block.
pub fn elements(host: &Arc<Host>, u: &SlotUse, def: &FieldDef, mesh: &Mesh) -> Res<Elements> {
    let id = start(host, u)?;
    let one = |b: &fem_mesh::CellBlock| {
        let e = ModuleElement::new(host.clone(), id, b.cell_name(), def.degree)?;
        Ok(Arc::new(e.blocked(def.ncomp)) as Arc<dyn Element>)
    };
    mesh.blocks().iter().map(one).collect()
}

/// Starts the quadrature module of a field.
pub fn rules(host: &Arc<Host>, u: &SlotUse) -> Res<Arc<dyn RuleSource>> {
    Ok(Arc::new(ModuleRules {
        host: host.clone(),
        id: start(host, u)?,
        known: Mutex::default(),
    }))
}

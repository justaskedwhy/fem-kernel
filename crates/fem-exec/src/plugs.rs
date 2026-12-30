//! Module-backed spaces: the element and quadrature modules named in
//! `[fields.<name>.space]`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use fem_assembly::RuleSource;
use fem_assembly::quadrature::Rule;
use fem_host::plugs::ModuleElement;
use fem_host::{CallSpec, Host, Instance, InstanceId};
use fem_ids::codes;
use fem_mesh::Mesh;
use fem_schema::ErrorObject;
use fem_space::{Element, MapKind};
use serde_json::{Value, json};

use crate::engine::Res;
use crate::system::Elements;
use fem_plan::lower::FieldDef;
use fem_plan::resolve::SlotUse;

/// Quadrature rules from a quadrature/1 module, each asked for once. When
/// the module fails, the fallbacks of its slot take over.
struct ModuleRules {
    host: Arc<Host>,
    now: Mutex<(InstanceId, SlotUse)>,
    known: Mutex<HashMap<(String, u8), Rule>>,
}

/// How far the weights may sum up to something else than the size of the
/// reference cell (spec stage 4).
const WEIGHT_SUM: f64 = 1e-12;

impl ModuleRules {
    fn ask(&self, cell: &str, degree: u8) -> Res<Rule> {
        let mut now = self.now.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let why = match self.ask_one(now.0, cell, degree) {
                Ok(r) => return Ok(r),
                Err(e) => e,
            };
            now.0 = fall_back(&self.host, &mut now.1, why)?;
            self.known.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    fn ask_one(&self, id: InstanceId, cell: &str, degree: u8) -> Res<Rule> {
        let inst = self.host.instance(id);
        let who = inst.as_ref().map_or(String::new(), |i| i.record.label());
        let wrong = |code, m: String| ErrorObject::new(code, format!("{who}: {m}"));
        if let Some(i) = &inst {
            takes_cell(i, cell)?;
            let max = i.capability("max_degree").and_then(Value::as_u64);
            if u64::from(degree) > max.unwrap_or(1) {
                let m = format!(
                    "a rule of degree {degree} is needed, its highest is {} (capability max_degree)",
                    max.unwrap_or(1)
                );
                return Err(wrong(codes::PLAN_PORT_MISMATCH, m));
            }
        }
        let spec = CallSpec::run("rule")
            .param("cell_type", json!(cell))
            .param("degree", json!(degree))
            .output("rule", "QuadratureRule");
        let out = self.host.call(id, spec)?;
        let none = || wrong(codes::HOST_PORT_TYPE, "it returned no rule".into());
        let r = out.output("rule").ok_or_else(none)?;
        let read = |path: &str| -> Res<Vec<f64>> {
            r.array(path)
                .and_then(|a| a.to_vec())
                .map_err(|e| ErrorObject::new(e.code(), e.to_string()))
        };
        let (points, weights) = (read("points")?, read("weights")?);
        if weights.is_empty() || points.len() % weights.len() != 0 {
            let m = "points and weights do not match".to_string();
            return Err(wrong(codes::HOST_PORT_TYPE, m));
        }
        // The kernel's own rule knows the size of a built-in cell.
        let size = fem_assembly::quadrature::rule(cell, 1).map(|r| r.weights.iter().sum::<f64>());
        let sum: f64 = weights.iter().sum();
        if let Some(size) =
            size.filter(|s| (sum - s).abs() > WEIGHT_SUM * s.max(1.0) || sum.is_nan())
        {
            let e = wrong(
                codes::HOST_PORT_TYPE,
                format!("the weights sum up to {sum}, the reference {cell} has the size {size}"),
            );
            return Err(self.host.save_bad("rule", r, e));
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

/// Starts the next module of the slot's `fallback`, or gives back why the
/// one before failed.
fn fall_back(host: &Host, u: &mut SlotUse, why: ErrorObject) -> Res<InstanceId> {
    let old = u.record.label();
    crate::engine::next_module(host, u, &old, why)?;
    start(host, u)
}

/// `cell_types` of a module that is asked for something on `cell`. Two
/// names of one cell, such as tri and triangle, are the same.
fn takes_cell(i: &Instance, cell: &str) -> Res<()> {
    if fem_mesh::polygon::sides(cell).is_some() {
        if i.capability("polytopes") == Some(&true.into()) {
            return Ok(());
        }
        let m = format!(
            "{} does not take polygons (capability polytopes), the mesh has {cell}",
            i.record.label()
        );
        let e = ErrorObject::new(codes::PLAN_PORT_MISMATCH, m);
        return Err(e.with_module(i.record.id.as_str()));
    }
    let own = i.capability("cell_types").and_then(Value::as_array);
    let Some(own) = own.filter(|l| !l.is_empty()) else {
        return Ok(());
    };
    let known = fem_mesh::RefCellRegistry::builtin();
    let shape = |n: &str| match known.resolve(n) {
        Ok((id, ..)) => known.get(id).shape().to_string(),
        Err(_) => n.to_string(),
    };
    let names: Vec<&str> = own.iter().filter_map(Value::as_str).collect();
    if names.iter().any(|n| shape(n) == shape(cell)) {
        return Ok(());
    }
    Err(ErrorObject::new(
        codes::PLAN_PORT_MISMATCH,
        format!(
            "{} works on {} cells (capability cell_types), the mesh has {cell}",
            i.record.label(),
            names.join(", ")
        ),
    )
    .with_module(i.record.id.as_str()))
}

impl RuleSource for ModuleRules {
    fn rule(&self, cell: &str, degree: u8) -> Result<Rule, String> {
        let key = (cell.to_string(), degree);
        let known = || self.known.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = known().get(&key) {
            return Ok(r.clone());
        }
        let r = self.ask(cell, degree).map_err(|e| {
            let (code, m) = (e.code.as_str(), &e.message);
            format!("quadrature of degree {degree} on {cell}: {code}: {m}")
        })?;
        known().insert(key, r.clone());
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
        let cell = b.refcell().cloned();
        let cell = cell.ok_or_else(|| crate::system::no_element().with_stage(&u.slot))?;
        if let Some(i) = host.instance(id) {
            takes_cell(&i, cell.shape())?;
        }
        let e = ModuleElement::new(host.clone(), id, cell, def.degree)?;
        let s = e.spec();
        // The plan refused what the manifest says; this is what the module does.
        if s.mapping != MapKind::Identity || !s.value_shape.is_empty() {
            let e = fem_plan::resolve::unsupported_element(&s.family, s.mapping.as_str());
            return Err(e.with_module(&u.module_ref));
        }
        Ok(Arc::new(e.blocked(def.ncomp)) as Arc<dyn Element>)
    };
    mesh.blocks().iter().map(one).collect()
}

/// The kernel's rules, and those of the modules that registered cells name
/// (D-042).
pub struct CellRules {
    /// By cell type.
    pub own: HashMap<String, Arc<dyn RuleSource>>,
}

impl std::fmt::Debug for CellRules {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.own.keys()).finish()
    }
}

impl RuleSource for CellRules {
    fn rule(&self, cell: &str, degree: u8) -> Result<Rule, String> {
        match self.own.get(cell) {
            Some(r) => r.rule(cell, degree),
            None => fem_assembly::quadrature::rule(cell, degree)
                .ok_or_else(|| format!("no quadrature of degree {degree} on {cell}")),
        }
    }
}

/// Starts the quadrature module of a field, which must have rules for the
/// cells of the mesh.
pub fn rules(host: &Arc<Host>, u: &SlotUse, mesh: Option<&Mesh>) -> Res<Arc<dyn RuleSource>> {
    let id = start(host, u)?;
    if let Some(i) = host.instance(id).filter(|_| u.fallback.is_empty()) {
        let cells = mesh.into_iter().flat_map(Mesh::blocks);
        for c in cells.filter_map(|b| b.refcell()) {
            takes_cell(&i, c.shape())?;
        }
    }
    Ok(Arc::new(ModuleRules {
        host: host.clone(),
        now: Mutex::new((id, u.clone())),
        known: Mutex::default(),
    }))
}

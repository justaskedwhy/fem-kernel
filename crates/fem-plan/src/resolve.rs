//! Phases 2 and 3, Resolve and Check: modules for the slots of the ten
//! stages (D-014, D-087), and every plan-time check, all collected before
//! the run stops (D-091, L-48).

use std::collections::BTreeMap;
use std::sync::Arc;

use fem_host::{Host, ModuleRecord, fit};
use fem_ids::{codes, warnings};
use fem_mesh::{OrderingTable, Orderings, RefCell, RefCellRegistry};
use fem_schema::generated::problem::{
    ConstraintKind, ConvergenceVary, Eigen, HookSlot, HookSlotUse, ModuleRef, OutputTimes,
    ProblemFile, Slot,
};
use fem_schema::words::number;
use fem_schema::{ErrorObject, Severity, closest, suggest};
use serde_json::{Map, Value as Json, json};

use crate::diag::Diags;
use crate::files::Place;
use crate::lower::Forms;
use crate::units::UnitCtx;

/// The stages of a pipeline, in order (spec "Pipeline").
pub const STAGES: [&str; 10] = [
    "problem",
    "mesh",
    "mesh_transform",
    "function_space",
    "local_forms",
    "assemble",
    "bc",
    "solve",
    "postprocess",
    "write",
];

/// Refines the mesh of a convergence study whose problem has no refine
/// transform of its own.
const REFINE: &str = "fem.ref.refine@*";

/// Writes the run's output when the problem names no writer (D-084).
const WRITER: &str = "fem.ref.vtkhdf@*";

/// A module that answers a hook of the kernel (D-145).
#[derive(Clone, Debug)]
pub struct HookUse {
    /// The module: that of the slot `hooks.<name>`, or the one of another
    /// slot that provides the hook next to its own work.
    pub slot: SlotUse,
    /// How many accepted states it takes.
    pub states: usize,
}

impl HookUse {
    /// It has a slot of its own.
    pub fn own_slot(&self) -> bool {
        self.slot.slot.starts_with("hooks.")
    }
}

/// A slot with no params.
fn module_slot(module: &str) -> Slot {
    Slot {
        fallback: None,
        params: Map::new(),
        timeout: None,
        use_: module.parse().expect("a module reference"),
    }
}

/// One filled slot.
#[derive(Clone, Debug)]
pub struct SlotUse {
    /// `mesher`, `time_integrator`, `linalg.default`, ...
    pub slot: String,
    /// Its stage.
    pub stage: &'static str,
    /// The module.
    pub record: Arc<ModuleRecord>,
    /// `use` as written.
    pub module_ref: String,
    /// `params`.
    pub params: Map<String, Json>,
    /// Modules to go on with if this one fails during the run.
    pub fallback: Vec<String>,
}

impl SlotUse {
    /// The last part of the module id, as quantities name it (`probe`).
    pub fn short(&self) -> &str {
        let id = self.record.id.as_str();
        id.rsplit('.').next().unwrap_or(id)
    }

    /// Whether a time integrator ends its steps on the output times: what
    /// its param `output` says, else its capability of the same name.
    pub fn exact_output(&self) -> bool {
        let given = self.params.get("output").and_then(Json::as_str);
        let given = given.filter(|o| ["exact", "grid"].contains(o));
        let own = self.record.capability("output").and_then(Json::as_str);
        given.or(own) == Some("exact")
    }
}

/// A pure service whose results are kept from run to run (D-137).
#[derive(Clone, Debug)]
pub struct CachedService {
    /// `ext.<module id>.<name>`.
    pub name: String,
    /// The module that provides it.
    pub record: Arc<ModuleRecord>,
    /// Its params.
    pub params: Map<String, Json>,
}

/// The modules of one field's space; `None` = the kernel default.
#[derive(Clone, Debug, Default)]
pub struct SpaceSlots {
    /// `space.element`.
    pub element: Option<SlotUse>,
    /// `space.quadrature`.
    pub quadrature: Option<SlotUse>,
    /// `space.function_space`.
    pub function_space: Option<SlotUse>,
}

impl SpaceSlots {
    /// The modules named.
    pub fn uses(&self) -> impl Iterator<Item = &SlotUse> {
        let all = self.element.iter().chain(&self.quadrature);
        all.chain(&self.function_space)
    }
}

/// Who does each stage.
#[derive(Clone, Debug)]
pub struct Pipeline {
    /// The mesher.
    pub mesher: Option<SlotUse>,
    /// Mesh transforms, in order (D-097).
    pub transforms: Vec<SlotUse>,
    /// Refines the mesh from level to level of a convergence study or of
    /// `[adapt]`.
    pub refine: Option<SlotUse>,
    /// Weak-form rewrites, in order (D-028).
    pub form_transforms: Vec<SlotUse>,
    /// Computes the integrals in place of a weak form (D-134).
    pub formulation: Option<SlotUse>,
    /// Compiles the kernels (D-030).
    pub form_compiler: Option<SlotUse>,
    /// The time integrator (transient problems).
    pub integrator: Option<SlotUse>,
    /// Answers `output.interpolate`, when outputs may lie between steps.
    pub interpolate: Option<HookUse>,
    /// Named linalg slots (D-118).
    pub linalg: BTreeMap<String, SlotUse>,
    /// Element and quadrature modules by field.
    pub spaces: BTreeMap<String, SpaceSlots>,
    /// Modules of the `[[bc]]` tables that name one, as slot `bc[k]`.
    pub bcs: Vec<SlotUse>,
    /// Postprocessors, in order.
    pub postprocessors: Vec<SlotUse>,
    /// Writers, in order.
    pub writers: Vec<SlotUse>,
    /// Modules that replace several stages (D-014), in stage order.
    pub spans: Vec<SpanUse>,
    /// The built-in reference cells and the registered ones (D-042).
    pub cells: Arc<RefCellRegistry>,
    /// The built-in node orderings and those of `[mesh] node_orderings`
    /// (D-017).
    pub orderings: Arc<Orderings>,
    /// Modules that registered cells, and those with rules for them, by
    /// cell type.
    pub cell_types: Vec<SlotUse>,
    /// Quadrature modules by registered cell type.
    pub cell_rules: BTreeMap<String, SlotUse>,
    /// Modules with services for the others (D-029).
    pub providers: Vec<SlotUse>,
    /// Their services whose results are kept (D-137).
    pub cached: Vec<CachedService>,
    /// Module and name of the services that would gain from it: pure and,
    /// by their author's `cost`, expensive.
    pub dear: Vec<(String, String)>,
    /// Stage -> what fills it, for plan.json.
    pub stages: Vec<(&'static str, String)>,
}

/// A module that replaces several stages in place (D-014).
#[derive(Clone, Debug)]
pub struct SpanUse {
    /// The module, in slot `monolithic` or `span[k]`.
    pub slot: SlotUse,
    /// First and last stage replaced, by place in [`STAGES`].
    pub stages: (usize, usize),
}

fn place(stage: &str) -> Option<usize> {
    STAGES.iter().position(|s| *s == stage)
}

impl SpanUse {
    /// It does the work of this stage.
    pub fn replaces(&self, stage: &str) -> bool {
        place(stage).is_some_and(|p| (self.stages.0..=self.stages.1).contains(&p))
    }
}

impl Pipeline {
    /// The span that replaces the solve, whose solution the run takes.
    pub fn solver(&self) -> Option<&SpanUse> {
        self.spans.iter().find(|s| s.replaces("solve"))
    }

    /// Every module in the pipeline.
    pub fn uses(&self) -> Vec<&SlotUse> {
        let mut v: Vec<&SlotUse> = self.mesher.iter().collect();
        v.extend(self.transforms.iter());
        v.extend(self.refine.iter());
        v.extend(self.form_transforms.iter());
        v.extend(self.formulation.iter());
        v.extend(self.form_compiler.iter());
        v.extend(self.integrator.iter());
        let hooks = self.interpolate.iter().filter(|h| h.own_slot());
        v.extend(hooks.map(|h| &h.slot));
        v.extend(self.linalg.values());
        for s in self.spaces.values() {
            v.extend(s.uses());
        }
        v.extend(self.bcs.iter());
        v.extend(self.postprocessors.iter());
        v.extend(self.writers.iter());
        v.extend(self.spans.iter().map(|s| &s.slot));
        v.extend(self.providers.iter());
        v.extend(self.cell_types.iter());
        v.extend(self.cell_rules.values());
        v
    }

    /// The module of a slot, to put its fallback there.
    pub fn slot_mut(&mut self, slot: &str) -> Option<&mut SlotUse> {
        let one = [
            &mut self.mesher,
            &mut self.refine,
            &mut self.formulation,
            &mut self.form_compiler,
            &mut self.integrator,
        ];
        let spaces = self.spaces.values_mut();
        let spaces = spaces.flat_map(|s| {
            let own = s.element.iter_mut().chain(&mut s.quadrature);
            own.chain(&mut s.function_space)
        });
        one.into_iter()
            .flatten()
            .chain(self.interpolate.iter_mut().map(|h| &mut h.slot))
            .chain(&mut self.transforms)
            .chain(spaces)
            .chain(&mut self.bcs)
            .chain(&mut self.postprocessors)
            .chain(&mut self.writers)
            .chain(self.spans.iter_mut().map(|s| &mut s.slot))
            .chain(self.cell_rules.values_mut())
            .find(|u| u.slot == slot)
    }
}

/// Times of the run, numbers in the run's time unit.
#[derive(Clone, Debug)]
pub struct Times {
    /// The unit of these numbers.
    pub unit: fem_units::Unit,
    /// Start.
    pub start: f64,
    /// End.
    pub end: f64,
    /// First step.
    pub dt0: f64,
    /// Rejections in a row before the run fails (D-099).
    pub max_rejects: u64,
    /// Requested output times (start and end included), ascending.
    pub outputs: Vec<f64>,
    /// Output every n steps instead (`every_steps`).
    pub every_steps: Option<u64>,
    /// Checkpoint interval in time.
    pub checkpoint_every: Option<f64>,
    /// Checkpoint every n steps.
    pub checkpoint_steps: Option<u64>,
    /// Checkpoints kept.
    pub checkpoint_keep: usize,
    /// off_grid = interpolate.
    pub interpolate: bool,
}

/// A slot that takes modules of every type.
const ANY: &str = "";

fn slot(
    host: &Host,
    s: &Slot,
    name: &str,
    stage: &'static str,
    ty: &str,
    d: &mut Diags,
) -> Option<SlotUse> {
    if let Some(t) = &s.timeout {
        // Seconds of the clock, whatever the units of the problem are.
        match fem_host::negotiate::seconds(t, fem_units::UnitTable::builtin()) {
            Ok(t) => host.set_timeout(name, t),
            Err(e) => {
                d.error(codes::PLAN_BAD_VALUE, &format!("{name}.timeout"), e);
            }
        }
    }
    let mut tried = Vec::new();
    let all: Vec<_> = std::iter::once(&s.use_).chain(s.fallback.iter()).collect();
    for (k, r) in all.iter().enumerate() {
        tried.push(r.to_string());
        match host.registry().resolve(r.as_str()) {
            Ok(rec) => {
                let rec = Arc::new(rec.clone());
                if ty != ANY && rec.module_type() != ty {
                    let x = d.error(
                        codes::PLAN_PORT_MISMATCH,
                        &format!("{name}.use"),
                        format!(
                            "{} is a {} module; the {name} slot needs a {ty} module",
                            rec.label(),
                            rec.module_type()
                        ),
                    );
                    x.help = Some(installed(host, ty));
                    return None;
                }
                if let Err(e) = host.admit(&rec) {
                    // This one names every module of the project at once.
                    let all = e.code.as_str() == codes::HOST_NOT_TRUSTED.as_str();
                    let mut said = d.list.0.iter();
                    if !(all && said.any(|x| x.code.as_str() == e.code.as_str())) {
                        d.object(&e, &format!("{name}.use"));
                    }
                }
                for e in host.services().check_requires(&rec) {
                    d.object(&e, &format!("{name}.use"));
                }
                return Some(SlotUse {
                    slot: name.into(),
                    stage,
                    record: rec,
                    module_ref: r.to_string(),
                    params: s.params.clone(),
                    fallback: all[k + 1..].iter().map(|r| r.to_string()).collect(),
                });
            }
            Err(_) => continue,
        }
    }
    let why = host.registry().resolve(all[0].as_str()).err();
    let there = |r: &str| {
        host.registry()
            .get(&fem_ids::ModuleId::new(r.split('@').next().unwrap_or(r)))
    };
    let version = why.as_ref().and_then(|e| e.hint.clone());
    let version = version.filter(|_| tried.len() == 1 && there(&tried[0]).is_some());
    let m = match (&tried[..], why) {
        ([_], Some(e)) => e.message,
        _ => format!("no installed module matches {}", tried.join(" or ")),
    };
    let id = |r: &str| r.split('@').next().unwrap_or(r).to_string();
    let near = tried.iter().find_map(|r| {
        let near = host.registry().suggest(&id(r))?;
        (near != id(r)).then_some(near)
    });
    let x = d.error(codes::PLAN_MODULE_MISSING, &format!("{name}.use"), m);
    x.suggestion = near.map(|s| format!("did you mean {s}?"));
    if version.is_some() {
        x.help = version;
        return None;
    }
    x.help = Some(
        "name an installed module, or install one with `fem modules add`; `fem modules list` shows all"
            .into(),
    );
    x.notes.push(installed(host, ty));
    x.notes.push(
        "searched: --module-dir, [modules] search_path, ./modules, ~/.fem/modules, FEM_MODULE_PATH"
            .into(),
    );
    None
}

/// "installed linalg modules: fem.ref.direct, fem.ref.cg_amg".
fn installed(host: &Host, ty: &str) -> String {
    let (what, all) = match ty {
        ANY => {
            let all = host.registry().modules();
            ("", all.map(|m| m.id.to_string()).collect())
        }
        _ => (ty, host.registry().of_type(ty)),
    };
    let sep = if what.is_empty() { "" } else { " " };
    let none = "none".to_string();
    let all = Some(all.join(", "))
        .filter(|l| !l.is_empty())
        .unwrap_or(none);
    format!("installed {what}{sep}modules: {all}")
}

/// The module to name in an example for the slot `table`: an installed one
/// that takes what the file already has for it, of the reference modules if
/// there is one, and for the linear solver one that takes every matrix and
/// nothing else (iterative ones take aux ports).
fn sample<'a>(host: &'a Host, table: &str, ty: &str, geometry: &Json) -> Option<&'a ModuleRecord> {
    let eigen = |m: &ModuleRecord| {
        let ops = m.capability("ops").and_then(Json::as_array);
        ops.is_some_and(|o| o.contains(&json!("eigen")))
    };
    let all = host.registry().modules().filter(|m| m.module_type() == ty);
    let all = all.filter(|m| ty != "linalg" || eigen(m) == (table == "linalg.eigen"));
    all.min_by_key(|m| {
        let own = !m.id.as_str().starts_with("fem.");
        let aux = m.capability("aux_ports").is_some();
        let fits = fit::fits(&m.manifest.geometry, geometry).is_some();
        let general = crate::checks::takes_general(m);
        (!fits, own, !general, aux, m.id.to_string())
    })
}

/// How to fill an empty slot: its table to paste, for an installed module,
/// and which others there are. The keys of `[geometry]` are those of the
/// mesher, so they tell which one was meant (D-154).
fn fill(host: &Host, doc: &ProblemFile, table: &str, ty: &str, x: &mut fem_schema::Diagnostic) {
    let geometry = json!(doc.geometry);
    let header = format!("[{table}]");
    let first = sample(host, table, ty, &geometry);
    let lines = match first {
        Some(m) => fit::paste(&header, m),
        None => format!("{header}\nuse = \"<module id>@^1\""),
    };
    x.help = Some(format!("add a {header} table, e.g.\n{lines}"));
    if let Some(m) = first.filter(|_| ty == "mesher") {
        let choices = fit::choices(&m.manifest.parameters);
        if !choices.is_empty() {
            let id = &m.id;
            x.notes
                .push(format!("{id} also takes {}", choices.join("; ")));
        }
    }
    let modules = host.registry().modules().filter(|m| m.module_type() == ty);
    let fitting: Vec<String> = modules
        .filter(|m| fit::fits(&m.manifest.geometry, &geometry).is_some())
        .map(|m| m.id.to_string())
        .collect();
    if !fitting.is_empty() {
        let keys: Vec<&str> = doc.geometry.keys().map(String::as_str).collect();
        x.notes.push(format!(
            "takes the keys of your [geometry] ({}): {}",
            keys.join(", "),
            fitting.join(", ")
        ));
    }
    x.notes.push(installed(host, ty));
}

/// Phase 2 and the module checks of phase 3.
pub fn resolve(doc: &ProblemFile, host: &Host, d: &mut Diags) -> Pipeline {
    let mut stages: Vec<(&'static str, String)> = Vec::new();
    let (providers, cached, dear) = providers(doc, host, d);
    let (cells, cell_types, cell_rules) = cell_types(doc, host, d);
    let spans = spans(doc, host, d);
    let by_span = |stage: &str| spans.iter().find(|s| s.replaces(stage));
    let kept = |stage: &str| by_span(stage).is_none();
    let mesher = match &doc.mesher {
        _ if !kept("mesh") => None,
        Some(s) => slot(host, s, "mesher", "mesh", "mesher", d),
        None => {
            let x = d.error(codes::PLAN_MODULE_MISSING, "", "no mesher chosen");
            fill(host, doc, "mesher", "mesher", x);
            None
        }
    };
    let mut transforms = Vec::new();
    for (k, t) in doc.mesh_transform.iter().enumerate() {
        if !kept("mesh_transform") {
            break;
        }
        let name = format!("mesh_transform[{k}]");
        transforms.extend(slot(host, t, &name, "mesh_transform", "mesh_transform", d));
    }
    // A convergence study refines with the problem's own refine transform,
    // else with the reference module.
    let study = doc.expect.as_ref().and_then(|e| e.convergence.as_ref());
    let refine = study
        .filter(|c| c.vary == ConvergenceVary::MeshRefine)
        .and_then(|_| {
            let own = transforms.iter().find(|t| {
                let kinds = t.record.capability("kinds").and_then(Json::as_array);
                kinds.is_some_and(|k| k.contains(&json!("refine")))
            });
            let name = "expect.convergence";
            match own {
                Some(t) => Some(SlotUse {
                    slot: name.into(),
                    ..t.clone()
                }),
                None => slot(
                    host,
                    &module_slot(REFINE),
                    name,
                    "mesh_transform",
                    "mesh_transform",
                    d,
                ),
            }
        });
    // An adaptive run has its own, which sees the indicator.
    let adapts = doc.adapt.as_ref().and_then(|a| {
        let given = a.refine.clone().unwrap_or_else(|| module_slot(REFINE));
        let name = "adapt.refine";
        let u = slot(host, &given, name, "mesh_transform", "mesh_transform", d)?;
        let kinds = u.record.capability("kinds").and_then(Json::as_array);
        if !kinds.is_some_and(|k| k.contains(&json!("refine"))) {
            let m = format!(
                "{} does not refine meshes (capability kinds)",
                u.record.label()
            );
            d.error(codes::PLAN_PORT_MISMATCH, "adapt.refine.use", m);
        }
        Some(u)
    });
    let refine = adapts.or(refine);
    let own = doc.equations.as_ref().filter(|_| kept("local_forms"));
    let formulation = own.and_then(|e| {
        let s = Slot {
            params: e.params.clone(),
            timeout: e.timeout.clone(),
            ..module_slot(e.use_.as_ref()?.as_str())
        };
        if doc.form_compiler.is_some() || !doc.form_transform.is_empty() {
            let m = "form_transform and form_compiler modules work on a weak form, and the formulation module has none";
            d.error(codes::PLAN_PROBLEM, "equations.use", m);
        }
        slot(host, &s, "equations", "local_forms", "formulation", d)
    });
    let form_compiler = doc
        .form_compiler
        .as_ref()
        .filter(|_| kept("local_forms"))
        .and_then(|s| slot(host, s, "form_compiler", "local_forms", "form_compiler", d));
    let integrator = doc
        .time_integrator
        .as_ref()
        .filter(|_| kept("solve"))
        .and_then(|s| slot(host, s, "time_integrator", "solve", "time_integrator", d));
    let interpolate = interpolate(doc, host, integrator.as_ref(), d);
    let mut linalg = BTreeMap::new();
    let mut names: Vec<&String> = doc.linalg.keys().filter(|_| kept("solve")).collect();
    names.sort();
    for n in names {
        let key = format!("linalg.{n}");
        if let Some(u) = slot(host, &doc.linalg[n], &key, "solve", "linalg", d) {
            check_aux_ports(&u, &key, d);
            linalg.insert(n.clone(), u);
        }
    }
    if kept("solve") && !linalg.contains_key("default") && !doc.linalg.contains_key("default") {
        let x = d.error(
            codes::PLAN_MODULE_MISSING,
            "linalg",
            "no linear solver chosen",
        );
        fill(host, doc, "linalg.default", "linalg", x);
    }
    let mut spaces = BTreeMap::new();
    for (f, def) in doc.fields.iter().filter(|_| kept("function_space")) {
        let mut one = |r: &Option<fem_schema::generated::problem::ModuleRef>, ty: &'static str| {
            let s = module_slot(r.as_ref()?.as_str());
            slot(
                host,
                &s,
                &format!("fields.{f}.space.{ty}"),
                "function_space",
                ty,
                d,
            )
        };
        let builtin = |r: &fem_schema::generated::problem::ModuleRef| {
            r.as_str().split('@').next() == Some(crate::lower::LAGRANGE)
        };
        let element = def.space.element.clone().filter(|r| !builtin(r));
        let s = SpaceSlots {
            element: one(&element, "element"),
            quadrature: one(&def.space.quadrature, "quadrature"),
            function_space: one(&def.space.function_space, "function_space"),
        };
        if let Some(e) = s.element.as_ref().and_then(vector_element) {
            let at = format!("fields.{f}.space.element");
            d.error(crate::diag::static_code(e.code.as_str()), &at, e.message);
        }
        spaces.insert(f.clone(), s);
    }
    let mut bcs = Vec::new();
    for (k, bc) in doc.bc.iter().enumerate() {
        let name = format!("bc[{k}]");
        let Some(m) = bc.use_.as_ref().filter(|_| kept("bc")) else {
            continue;
        };
        if bc.value.is_some() {
            let msg = "give a value or a module in `use`, not both";
            d.error(codes::PLAN_PROBLEM, &name, msg);
        }
        let s = Slot {
            params: bc.params.clone(),
            timeout: bc.timeout.clone(),
            ..module_slot(m.as_str())
        };
        bcs.extend(slot(host, &s, &name, "bc", "bc", d));
    }
    for (k, c) in doc.constraint.iter().enumerate() {
        let name = format!("constraint[{k}]");
        match c.kind {
            _ if !kept("bc") => {}
            ConstraintKind::Periodic if c.pairs.is_empty() => {
                let msg = "a periodic constraint needs pairs of boundary tags: pairs = [[\"left\", \"right\"]]";
                d.error(codes::PLAN_MISSING_KEY, &name, msg);
            }
            ConstraintKind::Periodic => {}
            kind => {
                d.error(
                    codes::PLAN_NOT_SUPPORTED,
                    &format!("{name}.kind"),
                    format!(
                        "[[constraint]] tables of kind {kind} are not supported yet: a bc module can give such rows"
                    ),
                );
            }
        }
    }
    let mut each = |list: &[Slot], stage: &'static str, ty: &str| -> Vec<SlotUse> {
        let used = |_: &(usize, &Slot)| kept(stage);
        let named = |(k, s): (usize, &Slot)| slot(host, s, &format!("{ty}[{k}]"), stage, ty, d);
        list.iter()
            .enumerate()
            .filter(used)
            .filter_map(named)
            .collect()
    };
    let form_transforms = each(&doc.form_transform, "problem", "form_transform");
    let postprocessors = each(&doc.postprocessor, "postprocess", "postprocessor");
    let mut writers = each(&doc.writer, "write", "writer");
    if doc.writer.is_empty() && host.registry().resolve(WRITER).is_ok() {
        writers = each(&[module_slot(WRITER)], "write", "writer");
    }
    let list = |v: &[SlotUse]| {
        v.iter()
            .map(|u| u.record.label())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let who = |s: &Option<SlotUse>| s.as_ref().map(|u| u.record.label());
    for st in STAGES {
        let by = match st {
            _ if !kept(st) => who(&by_span(st).map(|s| s.slot.clone())).unwrap_or_default(),
            "problem" if form_transforms.is_empty() => "kernel (load, check, lower)".into(),
            "problem" => format!("kernel, with {}", list(&form_transforms)),
            "mesh" => who(&mesher).unwrap_or_else(|| "missing".into()),
            "mesh_transform" if transforms.is_empty() => "none".into(),
            "mesh_transform" => {
                let l: Vec<String> = transforms.iter().map(|t| t.record.label()).collect();
                l.join(", ")
            }
            "function_space" => {
                let own: Vec<SlotUse> = spaces
                    .values()
                    .flat_map(|s: &SpaceSlots| s.uses().cloned())
                    .collect();
                match own.is_empty() {
                    true => "kernel default (fem.ref.lagrange built in)".into(),
                    false => format!("kernel, with {}", list(&own)),
                }
            }
            "local_forms" if formulation.is_some() => who(&formulation).unwrap_or_default(),
            "local_forms" => match who(&form_compiler) {
                Some(c) => format!("{c}, checked against the kernel's reference evaluator"),
                None => "kernel reference evaluator".into(),
            },
            "assemble" => "kernel (fem-assembly)".into(),
            "bc" if bcs.is_empty() => "kernel default (Dirichlet values)".into(),
            "bc" => format!("kernel, with {}", list(&bcs)),
            "solve" => {
                let la: Vec<String> = linalg
                    .values()
                    .map(|u: &SlotUse| format!("{}={}", u.slot, u.record.label()))
                    .collect();
                let hook = interpolate.as_ref().map_or(String::new(), |h| {
                    format!("; output.interpolate={}", h.slot.record.label())
                });
                match who(&integrator) {
                    Some(i) => format!("{i}; {}{hook}", la.join(", ")),
                    None => format!("kernel Newton loop; {}", la.join(", ")),
                }
            }
            "postprocess" if postprocessors.is_empty() => "none".into(),
            "postprocess" => list(&postprocessors),
            _ if writers.is_empty() => "kernel (results.h5)".into(),
            _ => format!("kernel (results.h5), {}", list(&writers)),
        };
        stages.push((st, by));
    }
    Pipeline {
        mesher,
        transforms,
        refine,
        form_transforms,
        formulation,
        form_compiler,
        integrator,
        interpolate,
        linalg,
        spaces,
        bcs,
        postprocessors,
        writers,
        spans,
        cells: Arc::new(cells),
        orderings: Arc::new(orderings(doc, d)),
        cell_types,
        cell_rules,
        providers,
        cached,
        dear,
        stages,
    }
}

/// `[mesh] node_orderings`: conventions given as data files (D-017).
fn orderings(doc: &ProblemFile, d: &mut Diags) -> Orderings {
    let mut all = Orderings::builtin();
    let files = doc.mesh.iter().flat_map(|m| &m.node_orderings);
    for (k, f) in files.enumerate() {
        let table = std::fs::read_to_string(f)
            .map_err(|e| e.to_string())
            .and_then(|t| OrderingTable::from_json(&t).map_err(|e| e.to_string()));
        let at = format!("mesh.node_orderings[{k}]");
        match table {
            Ok(t) if all.names().contains(&t.ordering) => {
                let m = format!("{f}: there is a node ordering {:?} already", t.ordering);
                d.error(codes::PLAN_FILE, &at, m);
            }
            Ok(t) => all = all.with(t),
            Err(e) => {
                d.error(codes::PLAN_FILE, &at, format!("{f}: {e}"));
            }
        }
    }
    all
}

/// `[[cell_type]]`: the reference cells their modules declare (D-042).
fn cell_types(
    doc: &ProblemFile,
    host: &Host,
    d: &mut Diags,
) -> (RefCellRegistry, Vec<SlotUse>, BTreeMap<String, SlotUse>) {
    let mut reg = RefCellRegistry::builtin();
    let (mut list, mut rules) = (Vec::new(), BTreeMap::new());
    for (k, s) in doc.cell_type.iter().enumerate() {
        let name = format!("cell_type[{k}]");
        let Some(u) = slot(host, s, &name, "mesh", ANY, d) else {
            continue;
        };
        let given = u.record.manifest.provides.iter();
        let given: Vec<_> = given.flat_map(|p| &p.cell_type).cloned().collect();
        if given.is_empty() {
            let m = format!("{} has no [[provides.cell_type]]", u.record.label());
            d.error(codes::PLAN_PROBLEM, &format!("{name}.use"), m);
        }
        for c in given {
            let cell = match RefCell::from_descriptor(&Json::Object(c)) {
                Ok(c) => c,
                Err(e) => {
                    d.error(e.code(), &format!("{name}.use"), e.to_string());
                    continue;
                }
            };
            if let Some(q) = &cell.quadrature {
                let at = format!("{name}.quadrature.{}", cell.name);
                let own = q.split('@').next() == Some(u.record.id.as_str());
                let s = match own {
                    true => s.clone(),
                    false => match q.parse() {
                        Ok(r) => Slot {
                            fallback: None,
                            params: Map::new(),
                            timeout: s.timeout.clone(),
                            use_: r,
                        },
                        Err(_) => {
                            let m = format!("{q} is not a module reference");
                            d.error(codes::PLAN_PROBLEM, &at, m);
                            continue;
                        }
                    },
                };
                let ty = "quadrature";
                rules.extend(slot(host, &s, &at, "mesh", ty, d).map(|u| (cell.name.clone(), u)));
            }
            reg = match reg.clone().with(cell) {
                Ok(r) => r,
                Err(e) => {
                    d.error(e.code(), &format!("{name}.use"), e.to_string());
                    reg
                }
            };
        }
        list.push(u);
    }
    (reg, list, rules)
}

/// Who gives the values at output times between two steps: the module of
/// `[hooks.output.interpolate]`, else the integrator if it can, else the
/// reference module (D-145).
fn interpolate(
    doc: &ProblemFile,
    host: &Host,
    integrator: Option<&SlotUse>,
    d: &mut Diags,
) -> Option<HookUse> {
    const HOOK: &str = fem_schema::hook::OUTPUT_INTERPOLATE;
    const SLOT: &str = "hooks.output.interpolate";
    let given = doc.hooks.as_ref().and_then(|h| h.output.as_ref());
    let given = given.and_then(|o| o.interpolate.as_ref());
    let asked = between_steps(doc);
    if given.is_some() && !(asked && doc.time_integrator.is_some()) {
        let m = "this hook is for output times between two steps: it needs a [time_integrator], and off_grid = \"interpolate\" in [output]";
        d.error(codes::PLAN_UNUSED_KEY, SLOT, m);
        return None;
    }
    let integrator = integrator.filter(|_| asked)?;
    let states = |r: &ModuleRecord| r.hook(HOOK).map(|h| h.states as usize);
    let of = |slot: SlotUse| {
        let states = states(&slot.record)?;
        Some(HookUse { slot, states })
    };
    if given.is_none() {
        if let Some(own) = of(integrator.clone()) {
            return Some(own);
        }
        if integrator.exact_output() {
            // It steps onto every output time.
            return None;
        }
    }
    let reference = fem_schema::hook::descriptor(HOOK).and_then(|h| h.reference.as_deref());
    let default = module_slot(reference?);
    let given = match given {
        Some(g) => Some(one_answer(HOOK, g, d)?),
        None => None,
    };
    let with = || {
        let all = host.registry().modules().filter(|m| m.hook(HOOK).is_some());
        let all: Vec<String> = all.map(ModuleRecord::label).collect();
        match all.is_empty() {
            true => "no installed module provides it".to_string(),
            false => format!("installed modules that provide it: {}", all.join(", ")),
        }
    };
    if given.is_none() && host.registry().resolve(default.use_.as_str()).is_err() {
        let m = format!(
            "off_grid = \"interpolate\" needs a module for the hook {HOOK}, and {} is not installed",
            default.use_.as_str()
        );
        let x = d.error(codes::PLAN_HOOK_MISSING, "output.off_grid", m);
        x.notes.push(with());
        return None;
    }
    let s = given.as_ref().unwrap_or(&default);
    let u = slot(host, s, SLOT, "solve", ANY, d)?;
    // Those that may take over have to answer the hook as well.
    for r in std::iter::once(&u.module_ref).chain(&u.fallback) {
        let Ok(rec) = host.registry().resolve(r) else {
            continue;
        };
        if states(rec).is_none() {
            let key = match *r == u.module_ref {
                true => "use",
                false => "fallback",
            };
            let m = format!("{} does not provide the hook {HOOK}", rec.label());
            let x = d.error(codes::PLAN_HOOK_MISSING, &format!("{SLOT}.{key}"), m);
            x.notes.push(with());
            return None;
        }
    }
    of(u)
}

/// The table of an `answer` hook: one module.
fn one_answer(hook: &str, h: &HookSlot, d: &mut Diags) -> Option<Slot> {
    let use_ = match &h.use_ {
        HookSlotUse::ModuleRef(m) => m.clone(),
        HookSlotUse::Array(all) => {
            let names: Vec<&str> = all.iter().map(|m| m.as_str()).collect();
            let m = format!(
                "the kernel uses the answer of one module at {hook}, and use names {}: {}",
                names.len(),
                names.join(", ")
            );
            let x = d.error(codes::PLAN_HOOK_AMBIGUOUS, &format!("hooks.{hook}.use"), m);
            x.help = Some(format!(
                "name one module, use = \"{}\"; `fallback` can name a second one for when it fails",
                names[0]
            ));
            return None;
        }
    };
    Some(Slot {
        use_,
        timeout: h.timeout.clone(),
        params: h.params.clone(),
        fallback: h.fallback.clone(),
    })
}

/// The modules that hear of an `event` hook, in the order of the problem
/// file, as the slots `hooks.<hook>[k]` (D-148).
pub fn subscribers(host: &Host, hook: &str, h: &HookSlot, d: &mut Diags) -> Vec<SlotUse> {
    let place = format!("hooks.{hook}");
    if h.fallback.is_some() {
        let m =
            "`fallback` has no use at a hook of the kind event: every module of `use` is called";
        d.error(codes::PLAN_UNUSED_KEY, &format!("{place}.fallback"), m);
    }
    let (all, many): (&[ModuleRef], bool) = match &h.use_ {
        HookSlotUse::ModuleRef(m) => (std::slice::from_ref(m), false),
        HookSlotUse::Array(l) => (l, true),
    };
    let id = |m: &ModuleRef| m.split('@').next().unwrap_or_default().to_string();
    for k in h.params.keys().filter(|_| many) {
        if !all.iter().any(|m| id(m) == **k) {
            let m = format!("params has a table for {k}, which `use` does not name");
            d.error(codes::PLAN_UNUSED_KEY, &format!("{place}.params"), m);
        }
    }
    let mut out = Vec::new();
    for (k, m) in all.iter().enumerate() {
        let params = match many {
            false => h.params.clone(),
            true => match h.params.get(&id(m)) {
                None => Map::new(),
                Some(Json::Object(p)) => p.clone(),
                Some(_) => {
                    let e = format!("the params of {} must be a table", id(m));
                    d.error(codes::PLAN_BAD_VALUE, &format!("{place}.params"), e);
                    continue;
                }
            },
        };
        let s = Slot {
            use_: m.clone(),
            timeout: h.timeout.clone(),
            params,
            fallback: None,
        };
        let name = format!("{place}[{k}]");
        let Some(u) = slot(host, &s, &name, "event", ANY, d) else {
            continue;
        };
        if u.record.hook(hook).is_none() {
            let m = format!("{} does not provide the hook {hook}", u.record.label());
            d.error(codes::PLAN_HOOK_MISSING, &format!("{place}.use"), m);
            continue;
        }
        out.push(u);
    }
    out
}

/// `off_grid = "interpolate"`.
fn between_steps(doc: &ProblemFile) -> bool {
    let grid = doc.output.as_ref().and_then(|o| o.off_grid.as_ref());
    grid.is_some_and(|g| g.to_string() == "interpolate")
}

/// `[[service_provider]]`: their services are there for every module of
/// the run, each other included (D-029). None starts before it is asked.
fn providers(
    doc: &ProblemFile,
    host: &Host,
    d: &mut Diags,
) -> (Vec<SlotUse>, Vec<CachedService>, Vec<(String, String)>) {
    let (mut cached, mut dear) = (Vec::new(), Vec::new());
    let list = doc.service_provider.iter().enumerate();
    let list: Vec<_> = list
        .map(|(k, s)| (format!("service_provider[{k}]"), s))
        .collect();
    for (name, s) in &list {
        let mut all = std::iter::once(&s.use_).chain(s.fallback.iter());
        let found = all.find_map(|r| Some((r, host.registry().resolve(r.as_str()).ok()?)));
        // `slot` reports a module that is not there.
        let Some((r, rec)) = found else { continue };
        let params = Json::Object(s.params.clone());
        match host.register_provider(rec, r.as_str(), name, params) {
            Ok(names) if names.is_empty() => {
                let m = format!("{} has no [[provides.service]]", rec.label());
                d.error(codes::PLAN_SERVICE_MISSING, &format!("{name}.use"), m);
            }
            Ok(_) => {}
            Err(e) => d.object(&e, &format!("{name}.use")),
        }
        for x in rec.manifest.provides.iter().flat_map(|p| &p.service) {
            let costs = x.cost.is_some_and(|c| c.to_string() == "expensive");
            let kept = s.cache.iter().any(|c| c.as_str() == x.name.as_str());
            if x.pure == Some(true) && costs && !kept {
                dear.push((rec.label(), x.name.to_string()));
            }
        }
        for (k, service) in s.cache.iter().enumerate() {
            if pure(rec, service.as_str(), &format!("{name}.cache[{k}]"), d) {
                cached.push(CachedService {
                    name: service.to_string(),
                    record: Arc::new(rec.clone()),
                    params: s.params.clone(),
                });
            }
        }
    }
    let named = list.iter().filter_map(|(name, s)| {
        let s = Slot {
            fallback: s.fallback.clone(),
            params: s.params.clone(),
            timeout: s.timeout.clone(),
            use_: s.use_.clone(),
        };
        slot(host, &s, name, "problem", ANY, d)
    });
    (named.collect(), cached, dear)
}

/// Whether the results of a service may be kept: its author says that the
/// same arguments give the same result.
fn pure(rec: &ModuleRecord, service: &str, at: &str, d: &mut Diags) -> bool {
    let all = rec.manifest.provides.iter().flat_map(|p| &p.service);
    let names: Vec<String> = all.clone().map(|s| s.name.to_string()).collect();
    let Some(s) = all.into_iter().find(|s| s.name.as_str() == service) else {
        let m = format!("{} has no service {service}", rec.label());
        let x = d.error(codes::PLAN_BAD_VALUE, at, m);
        x.suggestion = suggest(service, &names).map(|n| format!("did you mean \"{n}\"?"));
        return false;
    };
    let pure = s.pure == Some(true);
    if !pure {
        let m = format!("{service} is not pure, so its results cannot be kept");
        let x = d.error(codes::PLAN_BAD_VALUE, at, m);
        x.help = Some(format!(
            "take it out of `cache`; only the author of {} can say `pure = true` in its manifest",
            rec.id.as_str()
        ));
    }
    pure
}

/// `[monolithic]` and `[[span]]`: which stages each module replaces, and
/// whether the ports of `monolithic/1` can stand in for them (D-014).
fn spans(doc: &ProblemFile, host: &Host, d: &mut Diags) -> Vec<SpanUse> {
    let whole = doc.monolithic.iter().map(|s| ("monolithic".to_string(), s));
    let parts = doc.span.iter().enumerate();
    let parts = parts.map(|(k, s)| (format!("span[{k}]"), s));
    let mut out: Vec<SpanUse> = Vec::new();
    for (name, s) in whole.chain(parts) {
        let given = Slot {
            fallback: None,
            params: s.params.clone(),
            timeout: s.timeout.clone(),
            use_: s.use_.clone(),
        };
        let Some(mut u) = slot(host, &given, &name, "mesh", "monolithic", d) else {
            continue;
        };
        let own = u.record.manifest.span.as_ref();
        let own = own.map(|s| s.replaces.clone()).unwrap_or_default();
        let list = match (s.replaces.is_empty(), own.is_empty()) {
            (false, _) => s.replaces.clone(),
            (true, false) => own.clone(),
            // The widest span.
            (true, true) if name == "monolithic" => {
                STAGES[1..=7].iter().map(|s| s.to_string()).collect()
            }
            (true, true) => vec![],
        };
        let lbl = u.record.label();
        let stages = if !own.is_empty() && list != own {
            Err(format!("{lbl} replaces {}", own.join(", ")))
        } else {
            range(&list)
        };
        let stages = match stages {
            Ok(r) => r,
            Err(e) => {
                d.error(codes::PLAN_SPAN, &format!("{name}.replaces"), e);
                continue;
            }
        };
        if let Some(o) = out
            .iter()
            .find(|o| o.stages.0 <= stages.1 && stages.0 <= o.stages.1)
        {
            let e = format!("{name} and {} replace the same stage", o.slot.slot);
            d.error(codes::PLAN_SPAN, &format!("{name}.replaces"), e);
            continue;
        }
        u.stage = STAGES[stages.0];
        out.push(SpanUse { slot: u, stages });
    }
    out.sort_by_key(|s| s.stages);
    out
}

/// First and last of these stages, if one module can replace them.
fn range(list: &[String]) -> Result<(usize, usize), String> {
    let mut at = Vec::new();
    for s in list {
        let p = place(s).ok_or_else(|| {
            let all = STAGES.join(", ");
            format!("{s} is not a stage; the stages are {all}")
        })?;
        at.push(p);
    }
    let (Some(&from), Some(&to)) = (at.first(), at.last()) else {
        return Err("name the stages the module replaces: replaces = [\"mesh\", ...]".into());
    };
    if at.windows(2).any(|w| w[1] != w[0] + 1) {
        return Err("the stages must follow each other, in the order of the pipeline".into());
    }
    // `run` reads a mesh and gives a mesh and a solution, nothing else.
    match (STAGES[from], STAGES[to]) {
        ("problem", _) => Err("the kernel reads the problem itself; start at mesh".into()),
        ("mesh" | "mesh_transform", "mesh" | "mesh_transform") => Ok((from, to)),
        ("mesh" | "mesh_transform" | "function_space", "solve" | "postprocess" | "write") => {
            Ok((from, to))
        }
        ("mesh" | "mesh_transform" | "function_space", last) => Err(format!(
            "a module that ends at {last} would have to give what the stage after it needs, and \
             monolithic/1 only has the outputs mesh and solution: end at mesh_transform, or go on \
             to solve"
        )),
        (first, _) => Err(format!(
            "a module that starts at {first} would need more than the mesh, the only input of \
             monolithic/1: start at function_space or before"
        )),
    }
}

/// Two times of a run closer than this are the same time: a small part of
/// the run, and what rounding does to its largest time.
pub fn time_tolerance(start: f64, end: f64) -> f64 {
    1e-12 * (end - start).abs() + 4.0 * f64::EPSILON * start.abs().max(end.abs())
}

/// Says so when a time between two things is not above 0.
fn positive(every: f64, at: &str, d: &mut Diags) -> bool {
    let good = every > 0.0;
    if !good {
        let m = format!("every = {} must be more than 0", number(every));
        d.error(codes::PLAN_BAD_VALUE, at, m);
    }
    good
}

/// The run's time settings, and the checks on them. A problem without time
/// derivatives has them too when `[time]` gives `end` and `dt0`: it is then
/// solved step after step, each from the last (load stepping).
pub fn times(doc: &ProblemFile, ucx: &UnitCtx, transient: bool, d: &mut Diags) -> Option<Times> {
    let mut t_unit = None;
    let second = ucx.system_time();
    let mut time = |q: Option<&fem_schema::generated::problem::Quantity>,
                    path: &str,
                    d: &mut Diags|
     -> Option<f64> {
        let (v, u) = ucx.time(q?, path, d)?;
        // With time derivatives the unit is that of the weak form. A load
        // parameter may also be a plain number, but the same everywhere.
        let want = match (transient, t_unit) {
            (true, _) => ucx.time_unit(),
            (false, Some(w)) => w,
            (false, None) if u.is_dimensionless() || u.dim == second.dim => u,
            (false, None) => second,
        };
        t_unit = Some(want);
        ucx.time_in(v, u, want, path, d)
    };
    let tt = doc.time.as_ref();
    let end = time(tt.and_then(|t| t.end.as_ref()), "time.end", d);
    let start = time(tt.and_then(|t| t.start.as_ref()), "time.start", d).unwrap_or(0.0);
    let dt0 = time(tt.and_then(|t| t.dt0.as_ref()), "time.dt0", d);
    if !transient && (end.is_none() || dt0.is_none()) {
        let has = |f: fn(&fem_schema::generated::problem::Time) -> bool| tt.is_some_and(f);
        let one = match (has(|t| t.end.is_some()), has(|t| t.dt0.is_some())) {
            (true, false) => Some(("end", "dt0")),
            (false, true) => Some(("dt0", "end")),
            _ => None,
        };
        if let Some((there, absent)) = one {
            let m = format!(
                "[time] has {there} but not {absent}, and the weak form has no time derivative"
            );
            d.error(codes::PLAN_TIME_SYSTEM, "time", m).help = Some(format!(
                "add {absent} to solve the problem step after step, or remove [time] to solve it once"
            ));
        }
        return None;
    }
    let (Some(end), Some(dt0)) = (end, dt0) else {
        // What is there and wrong was said above.
        let absent: Vec<&str> = [
            ("end", tt.is_none_or(|t| t.end.is_none())),
            ("dt0", tt.is_none_or(|t| t.dt0.is_none())),
        ]
        .into_iter()
        .filter_map(|(k, no)| no.then_some(k))
        .collect();
        if !absent.is_empty() {
            let m = format!(
                "a problem with time derivatives needs [time] {}",
                absent.join(" and ")
            );
            let lines = absent.iter().map(|k| match *k {
                "end" => "end = \"1 s\"    # TODO: when it ends\n",
                _ => "dt0 = \"0.01 s\"   # TODO: the first step\n",
            });
            let lines: String = lines.collect();
            d.error(codes::PLAN_TIME_SYSTEM, "time", m).help =
                Some(format!("for example\n[time]\n{}", lines.trim_end()));
        }
        return None;
    };
    let tol = time_tolerance(start, end);
    if end <= start || dt0 <= 0.0 {
        d.error(
            codes::PLAN_TIME_SYSTEM,
            "time",
            "need end > start and dt0 > 0",
        );
        return None;
    }
    if end - start <= tol {
        let m = format!(
            "the problem would make no step: end = {end} is start = {start} but for the rounding of numbers this large"
        );
        d.error(codes::PLAN_TIME_SYSTEM, "time.end", m).help =
            Some("count the time from 0, or give a later end".into());
        return None;
    }
    if dt0 <= tol {
        let m = format!(
            "dt0 = {} is too small: times from {start} to {end} that are {tol:.1e} apart are one and the same to the kernel",
            number(dt0)
        );
        d.error(codes::PLAN_TIME_SYSTEM, "time.dt0", m).help =
            Some("give a larger dt0, or split the time into several runs".into());
        return None;
    }
    let out = doc.output.as_ref();
    let mut outputs = vec![start, end];
    let mut every_steps = None;
    match out.and_then(|o| o.times.as_ref()) {
        Some(OutputTimes::Every(q)) => {
            if let Some(e) = time(Some(q), "output.times.every", d) {
                if positive(e, "output.times.every", d) {
                    let n = ((end - start) / e + 1e-9).floor() as usize;
                    outputs.extend((1..=n).map(|k| start + k as f64 * e));
                }
            }
        }
        Some(OutputTimes::At(list)) => {
            for (k, q) in list.iter().enumerate() {
                if let Some(v) = time(Some(q), &format!("output.times.at[{k}]"), d) {
                    // `end` in another unit may differ in the last digit.
                    let same = |t: f64| (v - t).abs() <= tol;
                    let v = match (same(end), same(start)) {
                        (true, _) => end,
                        (_, true) => start,
                        _ => v,
                    };
                    if v < start || v > end {
                        d.error(
                            codes::PLAN_BAD_VALUE,
                            &format!("output.times.at[{k}]"),
                            "output time outside [start, end]",
                        );
                    } else {
                        outputs.push(v);
                    }
                }
            }
        }
        Some(OutputTimes::EverySteps(n)) => every_steps = Some(n.get()),
        None => {}
    }
    outputs.sort_by(f64::total_cmp);
    outputs.dedup_by(|a, b| (*a - *b).abs() <= tol);
    let (mut checkpoint_every, mut checkpoint_steps) = (None, None);
    let cp = doc.checkpoint.as_ref();
    if let Some(e) = cp.and_then(|c| c.every.as_ref()) {
        let v = serde_json::to_value(e).unwrap_or(Json::Null);
        if let Some(n) = v["every_steps"].as_u64() {
            checkpoint_steps = Some(n.max(1));
        } else if let Ok(q) = serde_json::from_value::<fem_schema::generated::problem::Quantity>(v)
        {
            checkpoint_every = time(Some(&q), "checkpoint.every", d);
            if let Some(e) = checkpoint_every {
                positive(e, "checkpoint.every", d);
            }
            if let Some(e) = checkpoint_every.filter(|e| *e > end - start + tol) {
                let m = format!(
                    "no checkpoint will be made: every = {} is longer than the whole run, which takes {}",
                    number(e),
                    number(end - start)
                );
                d.warn(warnings::CHECKPOINT_NEVER_DUE, "checkpoint.every", m).help =
                    Some("`every` is a time of the problem, not a number of steps; for that write every = { every_steps = 100 }".into());
            }
        }
    }
    let unit = t_unit.unwrap_or(second);
    Some(Times {
        unit,
        start,
        end,
        dt0,
        max_rejects: tt.and_then(|t| t.max_rejects).unwrap_or(10),
        outputs,
        every_steps,
        checkpoint_every,
        checkpoint_steps,
        checkpoint_keep: cp
            .and_then(|c| c.keep)
            .map(|k| k.get() as usize)
            .unwrap_or(2),
        interpolate: between_steps(doc),
    })
}

/// Why the assembly cannot use the elements of a module, by its manifest.
fn vector_element(u: &SlotUse) -> Option<ErrorObject> {
    let map = u.record.capability("mapping").and_then(Json::as_str);
    let map = map.unwrap_or("identity");
    let shapes = u.record.capability("value_shapes").and_then(Json::as_array);
    let scalar = shapes.is_none_or(|l| l.is_empty() || l.iter().any(|s| s == "scalar"));
    (map != "identity" || !scalar).then(|| unsupported_element(&u.module_ref, map))
}

/// Assembly takes values as they are on the reference cell and has no signs
/// for the dofs of shared edges and faces.
pub fn unsupported_element(family: &str, map: &str) -> ErrorObject {
    ErrorObject::new(
        codes::PLAN_NOT_SUPPORTED,
        format!(
            "{family} elements with vector values or the {map} map are not supported yet by the assembly"
        ),
    )
}

/// What the integrator's `accepts` capability allows (D-033).
#[derive(Clone, Debug)]
struct Accepts {
    max_order: f64,
    /// Distributed orders whose weight does not depend on x: a matrix each.
    separable: bool,
    /// The others, which the integrator assembles term by term.
    term: bool,
    nonlinear_force: bool,
    time_varying_constraints: bool,
}

fn accepts(rec: &ModuleRecord) -> Accepts {
    // "classical" (the default): M u'' + C u' + K u = f, any rhs and
    // constraints (filled detail).
    let mut a = Accepts {
        max_order: 2.0,
        separable: false,
        term: false,
        nonlinear_force: true,
        time_varying_constraints: true,
    };
    if let Some(Json::Object(m)) = rec.capability("accepts") {
        if let Some(v) = m.get("max_order").and_then(Json::as_f64) {
            a.max_order = v;
        }
        let flag = |k: &str, d: bool| m.get(k).and_then(Json::as_bool).unwrap_or(d);
        // A list of kinds, or true for both.
        let kinds = m.get("densities").and_then(Json::as_array);
        let has = |k: &str| match kinds {
            Some(l) => l.iter().any(|x| x == k),
            None => flag("densities", false),
        };
        a.separable = has("separable");
        a.term = has("term");
        a.nonlinear_force = flag("nonlinear_force", true);
        a.time_varying_constraints = flag("time_varying_constraints", true);
    }
    a
}

/// The checks on the equations, the time system, initial data and output
/// (D-033, D-036, D-037, D-103).
#[allow(clippy::too_many_arguments)] // everything planned so far
pub fn check_forms(
    doc: &ProblemFile,
    host: &Host,
    ucx: &UnitCtx,
    pipe: &Pipeline,
    forms: &Forms,
    times: Option<&Times>,
    bc_varies: bool,
    d: &mut Diags,
) {
    let transient = forms.transient();
    let fractional = forms.has_densities() || forms.orders.iter().any(|o| o.fract() != 0.0);
    if fractional && ucx.time_scale.is_none() && !ucx.nondimensional {
        d.error(
            codes::PLAN_TIME_SYSTEM,
            "units.time_scale",
            "a fractional or distributed-order problem needs [units] time_scale; its time has to be dimensionless",
        );
    }
    // Coefficients that change with t may only appear in the rhs part.
    let atoms = forms.eqs.iter().flat_map(|e| &e.time.atoms);
    let atoms = atoms.map(|a| (&a.form, format!("order-{} atom", a.order)));
    let spread = forms.densities().into_iter();
    let spread = spread.map(|(x, _)| (&x.form, "distributed order".to_string()));
    for (form, what) in atoms.chain(spread) {
        for n in form.graph.nodes() {
            if let fem_form::NodeKind::Coef(c) = &n.kind {
                if forms
                    .coeffs
                    .get(c)
                    .is_some_and(|(_, v)| v.iter().any(|v| v.depends_on_t()))
                {
                    d.error(
                        codes::PLAN_TIME_SYSTEM,
                        &format!("coefficients.{c}"),
                        format!("{c} depends on t but multiplies the unknown ({what}); such coefficients must be constant in time in v1"),
                    );
                }
            }
        }
    }
    if let Some(e) = &doc.eigen {
        check_eigen(doc, e, host, ucx, pipe, forms, d);
    }
    if let Some(s) = pipe.solver() {
        let at = &s.slot.slot;
        let who = s.slot.record.label();
        if forms.eigen {
            let m = format!("{who} replaces the solve, and monolithic/1 returns no eigenvalues");
            d.error(codes::PLAN_SPAN, at, m);
        }
        if !pipe.form_transforms.is_empty() {
            let m = format!(
                "{who} gets the problem as it is written; a [[form_transform]] has no effect on it"
            );
            d.error(codes::PLAN_SPAN, at, m);
        }
    }
    match (&pipe.integrator, transient) {
        _ if pipe.solver().is_some() => {}
        (_, true) if forms.eigen => {}
        // Its module was looked for and has an error of its own.
        (None, true)
            if d.of(Severity::Error)
                .any(|x| x.path.starts_with("time_integrator")) => {}
        (None, true) => {
            let m = "the weak form has time derivatives, and no time integrator is chosen";
            let x = d.error(codes::PLAN_TIME_SYSTEM, "time_integrator", m);
            fill(host, doc, "time_integrator", "time_integrator", x);
            x.notes
                .push("or write an eigenvalue problem with [eigen]".into());
        }
        (Some(_), false) => {
            d.error(
                codes::PLAN_TIME_SYSTEM,
                "time_integrator",
                "the weak form has no time derivative; there is nothing to integrate in time",
            )
            .help = Some("remove [time_integrator] for a stationary solve".into());
        }
        (Some(u), true) => {
            let a = accepts(&u.record);
            let lbl = u.record.label();
            if forms.max_order > a.max_order {
                d.error(
                    codes::PLAN_TIME_SYSTEM,
                    "time_integrator.use",
                    format!(
                        "{lbl} accepts time derivatives up to order {}, the form has order {}",
                        a.max_order, forms.max_order
                    ),
                );
            }
            let points = a.separable || a.term || a.max_order.fract() != 0.0;
            let refused = |separable: bool| {
                let ok = if separable { a.separable } else { a.term };
                let kinds = forms.densities();
                !ok && kinds.iter().any(|(_, name)| name.is_some() == separable)
            };
            let what = if fractional && !points {
                Some("fractional or distributed-order terms")
            } else if refused(true) {
                Some(
                    "distributed orders whose weight does not depend on x (\"separable\" in its accepts.densities)",
                )
            } else if refused(false) {
                Some(
                    "distributed orders whose weight depends on x (\"term\" in its accepts.densities)",
                )
            } else {
                None
            };
            if let Some(what) = what {
                d.error(
                    codes::PLAN_TIME_SYSTEM,
                    "time_integrator.use",
                    format!("{lbl} does not accept {what}"),
                )
                .help = Some(
                    "it needs a time integrator module with `densities = true` in its `accepts`; none is included yet".into(),
                );
            }
            let own = u.record.capability("accepts");
            if own.is_some_and(|c| c.get("nonlinear_rhs").is_some()) {
                d.error(
                    codes::PLAN_TIME_SYSTEM,
                    "time_integrator.use",
                    format!("{lbl}: `nonlinear_rhs` in the capability accepts is called `nonlinear_force` now; change its fem-module.toml"),
                );
            }
            if forms.nonlinear && !a.nonlinear_force {
                d.error(
                    codes::PLAN_TIME_SYSTEM,
                    "time_integrator.use",
                    format!("{lbl} does not accept a force that depends on the unknown"),
                );
            }
            if bc_varies && !a.time_varying_constraints {
                d.error(
                    codes::PLAN_TIME_SYSTEM,
                    "time_integrator.use",
                    format!("{lbl} does not accept boundary values that change in time"),
                );
            }
            if let Some(t) = times {
                if !u.exact_output() {
                    let off: Vec<f64> = t
                        .outputs
                        .iter()
                        .copied()
                        .filter(|&o| {
                            let k = (o - t.start) / t.dt0;
                            (k - k.round()).abs() > 1e-9
                        })
                        .collect();
                    if !off.is_empty() {
                        // The key that asks for them. The end is always one.
                        let wanted = doc.output.as_ref().and_then(|o| o.times.as_ref());
                        let at = match wanted {
                            _ if off.iter().all(|o| *o == t.end) => "time.end",
                            Some(OutputTimes::Every(_)) => "output.times.every",
                            _ => "output.times",
                        };
                        d.warn(
                            warnings::PLAN_OUTPUT_DT_MISMATCH,
                            at,
                            format!(
                                "output time(s) {off:?} are not multiples of dt0 = {}; {lbl} writes on its own step grid, so they will be {}",
                                number(t.dt0),
                                if t.interpolate { "interpolated" } else { "written at the nearest step" }
                            ),
                        );
                    }
                }
            }
        }
        (None, false) => {}
    }
    let written = doc.output.iter().flat_map(|o| &o.fields);
    for (k, f) in written.enumerate() {
        let msg = if forms.points.iter().any(|p| p.name == *f) {
            format!("`{f}` is a qp_state field: it is kept in checkpoints, not written")
        } else if !forms.fields.iter().any(|x| x.name == *f) {
            format!("`{f}` is not a field of [fields]")
        } else {
            continue;
        };
        let names: Vec<String> = forms.fields.iter().map(|x| x.name.clone()).collect();
        let x = d.error(
            codes::PLAN_UNKNOWN_FIELD,
            &format!("output.fields[{k}]"),
            msg,
        );
        x.suggestion = suggest(f, &names).map(|s| format!("did you mean `{s}`?"));
        x.help = Some(format!("the fields are {}", closest(f, &names)));
    }
    // Initial conditions (D-036).
    let need = forms.max_order.ceil() as usize;
    for f in &forms.points {
        let Some(g) = doc.initial.get(&f.name) else {
            continue;
        };
        for (k, v) in &g.extra {
            let at = format!("initial.{}.{k}", f.name);
            let e = match k.as_str() {
                "value" => check_initial(ucx, v, f.ncomp, f.unit, true, &at, d),
                _ => Err("a qp_state field has only a value".into()),
            };
            if let Err(e) = e {
                d.error(codes::PLAN_INITIAL_CONDITIONS, &at, e);
            }
        }
    }
    let known = |n: &String| {
        forms.fields.iter().any(|f| f.name == *n) || forms.points.iter().any(|f| f.name == *n)
    };
    for n in doc.initial.keys().filter(|n| !known(n)) {
        let points = forms.points.iter().map(|f| f.name.clone());
        let all = forms.fields.iter().map(|f| f.name.clone());
        let all: Vec<String> = all.chain(points).collect();
        d.no_field(&format!("initial.{n}"), n, &all);
    }
    for f in &forms.fields {
        let name = &f.name;
        let given = doc.initial.get(name);
        let own = forms.time_order(name).ceil() as usize;
        if forms.stepped() && !f.aux {
            let has = |k: &str| given.is_some_and(|g| g.extra.contains_key(k));
            if INITIAL.iter().take(own).any(|k| !has(k)) {
                let all = &INITIAL[..own.min(INITIAL.len())];
                let x = d.error(
                    codes::PLAN_INITIAL_CONDITIONS,
                    &format!("initial.{name}"),
                    format!(
                        "time derivatives up to order {} need [initial.{name}] {}",
                        forms.time_order(name),
                        all.join(", ")
                    ),
                );
                // Ready to paste: zeros in the units they need.
                let mut lines = format!("for example\n[initial.{name}]");
                for (p, k) in all.iter().enumerate().filter(|(_, k)| !has(k)) {
                    let u = ucx.rate(f.unit, ucx.time_unit(), p);
                    let zero = match u.is_dimensionless() {
                        true => "0".to_string(),
                        false => format!("\"0 {}\"", ucx.table.name_in(&u.canonical())),
                    };
                    let v = match f.ncomp {
                        1 => zero,
                        n => format!("[{}]", vec![zero; n].join(", ")),
                    };
                    lines += &format!("\n{k} = {v}   # TODO: at the start");
                }
                x.help = Some(lines);
            }
        }
        let Some(g) = given else { continue };
        let mut keys: Vec<&String> = g.extra.keys().collect();
        keys.sort();
        for k in keys {
            let at = format!("initial.{name}.{k}");
            match INITIAL.iter().position(|x| x == k) {
                None => {
                    d.error(
                        codes::PLAN_INITIAL_CONDITIONS,
                        &at,
                        format!("unknown entry {k}; use {}", INITIAL.join(", ")),
                    );
                }
                Some(p) if p >= need.max(1) => {
                    d.warn(
                        warnings::PLAN_INITIAL_EXTRA,
                        &at,
                        format!(
                            "{k} is ignored; an equation of order {} in time does not need it",
                            forms.max_order
                        ),
                    );
                }
                Some(p) => {
                    let unit = ucx.rate(f.unit, ucx.time_unit(), p);
                    let v = &g.extra[k];
                    if let Err(e) = check_initial(ucx, v, f.ncomp, unit, false, &at, d) {
                        d.error(codes::PLAN_INITIAL_CONDITIONS, &at, e);
                    }
                }
            }
        }
    }
}

/// Checks an initial value of `n` components in `unit`; `points`: the values
/// are at quadrature points. `Err`: what is wrong, except for the unit.
fn check_initial(
    ucx: &UnitCtx,
    v: &fem_schema::generated::problem::Value,
    n: usize,
    unit: fem_units::Unit,
    points: bool,
    at: &str,
    d: &mut Diags,
) -> Result<(), String> {
    let Some(f) = ucx.file(v) else {
        let v = ucx.values(v, n)?;
        ucx.same("the initial value", v[0].unit(), unit, at, d);
        return Ok(());
    };
    let f = f?;
    let label = &f.label;
    if points != (f.place == Place::Points) {
        let at = "values at quadrature points are for qp_state fields, and those take no others";
        return Err(format!("{label}: {at}"));
    }
    let row = f.shape.size();
    if f.place != Place::Dofs && row != n {
        return Err(format!(
            "{label} has {row} number(s) in a row, the field {n} component(s)"
        ));
    }
    ucx.same(label, f.unit, unit, at, d);
    Ok(())
}

/// Entries of `[initial.<field>]`: the field and its time derivatives.
pub const INITIAL: [&str; 4] = ["value", "rate", "d2", "d3"];

/// When Newton stops (`[nonlinear]`, D-128): `|R| <= atol + rtol |R_0|`,
/// or after `max_iterations`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NewtonSettings {
    /// Absolute tolerance, in the unit of the weak form.
    pub atol: f64,
    /// Relative tolerance.
    pub rtol: f64,
    /// Most iterations.
    pub max_iterations: u32,
    /// Shorten a step that does not make the residual smaller.
    pub line_search: bool,
    /// Assemble the Jacobian in every k-th iteration only.
    pub jacobian_every: u32,
}

impl Default for NewtonSettings {
    fn default() -> NewtonSettings {
        NewtonSettings {
            atol: 0.0,
            rtol: 1e-10,
            max_iterations: 25,
            line_search: false,
            jacobian_every: 1,
        }
    }
}

/// Reads `[nonlinear]`; only stationary problems have it.
pub fn newton(doc: &ProblemFile, forms: &Forms, d: &mut Diags) -> NewtonSettings {
    let mut s = NewtonSettings::default();
    let Some(n) = &doc.nonlinear else {
        return s;
    };
    if forms.stepped() || forms.eigen {
        d.error(
            codes::PLAN_UNUSED_KEY,
            "nonlinear",
            "[nonlinear] is for stationary problems: a time integrator has its own Newton settings (its params), an eigenvalue problem has none",
        );
    } else if forms.linear {
        d.warn(
            warnings::NONLINEAR_UNUSED,
            "nonlinear",
            "the weak form is linear in the unknowns: it is solved once, and [nonlinear] is not read",
        )
        .help = Some("take [nonlinear] out".into());
    }
    let mut bad = |key: &str, m: &str| {
        d.error(codes::PLAN_BAD_VALUE, &format!("nonlinear.{key}"), m);
    };
    if let Some(v) = n.rtol {
        if !(v > 0.0 && v.is_finite()) {
            bad("rtol", "rtol must be a positive number");
        }
        s.rtol = v;
    }
    if let Some(v) = n.atol {
        if !(v >= 0.0 && v.is_finite()) {
            bad("atol", "atol must be a positive number, or 0 for none");
        }
        s.atol = v;
    }
    if let Some(v) = n.max_iterations {
        match u32::try_from(v.get()) {
            Ok(v) => s.max_iterations = v,
            Err(_) => bad("max_iterations", "max_iterations is too large"),
        }
    }
    s.line_search = n.line_search.unwrap_or(false);
    if let Some(v) = n.jacobian_every {
        match u32::try_from(v.get()) {
            Ok(v) => s.jacobian_every = v,
            Err(_) => bad("jacobian_every", "jacobian_every is too large"),
        }
    }
    s
}

/// A linear solver can only ask for inputs that `setup` has (D-025).
fn check_aux_ports(u: &SlotUse, slot: &str, d: &mut Diags) {
    let iface = fem_schema::iface::descriptor("linalg");
    let setup = iface.and_then(|i| i.operation.iter().find(|o| o.name.as_str() == "setup"));
    let mut known: Vec<&str> = setup
        .into_iter()
        .filter_map(|o| o.inputs.as_ref())
        .flat_map(|p| p.iter())
        .filter(|(_, ty)| ty.ends_with('?'))
        .map(|(port, _)| port.as_str())
        .collect();
    known.sort_unstable();
    let list = u.record.capability("aux_ports").and_then(Json::as_array);
    for p in list.into_iter().flatten().filter_map(Json::as_str) {
        if !known.contains(&p) {
            d.error(
                codes::PLAN_PORT_MISMATCH,
                &format!("{slot}.use"),
                format!(
                    "{} asks for the input {p}, which the kernel does not have; aux_ports can name {}",
                    u.record.label(),
                    known.join(", ")
                ),
            );
        }
    }
}

/// The rules of `[eigen]` (D-126).
fn check_eigen(
    doc: &ProblemFile,
    e: &Eigen,
    host: &Host,
    ucx: &UnitCtx,
    pipe: &Pipeline,
    forms: &Forms,
    d: &mut Diags,
) {
    let mut bad = |at: &str, m: String| {
        d.error(codes::PLAN_PROBLEM, at, m);
    };
    if doc.time.as_ref().is_some_and(|t| t.end.is_some()) || doc.time_integrator.is_some() {
        bad(
            "eigen",
            "an eigenvalue problem has no time loop: remove [time] and [time_integrator]".into(),
        );
    }
    let which = e.which.map_or("smallest".into(), |w| w.to_string());
    match pipe.linalg.get("eigen") {
        Some(u) => {
            let has = |cap: &str, v: &str| {
                let list = u.record.capability(cap).and_then(Json::as_array);
                list.is_some_and(|l| l.iter().any(|x| x == v))
            };
            let lbl = u.record.label();
            if !has("ops", "eigen") {
                bad(
                    "linalg.eigen.use",
                    format!("{lbl} does not solve eigenvalue problems"),
                );
            } else if !has("eigen_which", &which) {
                bad(
                    "eigen.which",
                    format!("{lbl} does not support which = \"{which}\""),
                );
            }
            for k in ["nev", "which", "target"] {
                if u.params.get(k).is_some() {
                    bad(
                        &format!("linalg.eigen.params.{k}"),
                        format!("write {k} in the [eigen] table"),
                    );
                }
            }
        }
        // A slot that is there but did not resolve has its own message.
        None if doc.linalg.contains_key("eigen") => {}
        None => {
            let m = "no eigenvalue solver chosen";
            let x = d.error(codes::PLAN_MODULE_MISSING, "linalg", m);
            fill(host, doc, "linalg.eigen", "linalg", x);
        }
    }
    let mut bad = |at: &str, m: &str| {
        d.error(codes::PLAN_BAD_VALUE, at, m);
    };
    match (&e.target, which == "target") {
        (None, true) => bad("eigen.which", "which = \"target\" needs a target"),
        (Some(_), false) => bad(
            "eigen.target",
            "target is only used with which = \"target\"",
        ),
        (Some(q), true) => match (ucx.quantity(q), forms.eigen_unit()) {
            (Err(m), _) => bad("eigen.target", &m),
            (Ok((_, u)), Some(want)) => {
                ucx.same("the target", u, want, "eigen.target", d);
            }
            _ => {}
        },
        (None, false) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `fem keys nonlinear` shows the defaults that Newton takes.
    #[test]
    fn newton_defaults_are_those_of_the_schema() {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../schemas/problem/1.0.json"
        );
        let schema: Json = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
        let d = |k: &str| &schema["$defs"]["Nonlinear"]["properties"][k]["default"];
        let s = NewtonSettings::default();
        assert_eq!(d("rtol").as_f64(), Some(s.rtol));
        assert_eq!(d("atol").as_f64(), Some(s.atol));
        assert_eq!(d("max_iterations"), s.max_iterations);
        assert_eq!(d("line_search"), s.line_search);
        assert_eq!(d("jacobian_every"), s.jacobian_every);
    }
}

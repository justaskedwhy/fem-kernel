//! The service table (D-029, D-115) and what a service call sees.
//!
//! `core.*` providers are registered by fem-exec, `ext.<module id>.*` ones
//! by provider modules ([`crate::Host::register_module_services`]). A
//! provider is synchronous: it runs on the thread that made the module
//! call (the scheduler thread), which keeps fem-store single-threaded (LLD
//! 7). Objects travel as ids `obj:<n>` into a per-call [`ObjTable`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use fem_ids::{CallId, ModuleId, ServiceName, StageId, codes};
use fem_pxf::PxfObject;
use fem_schema::ErrorObject;
use serde_json::Value;

/// Objects a call tree can name by `obj:<n>`. Results of single requests
/// live until the outermost module call ends; unkept batch intermediates
/// are dropped at the end of their batch (D-101).
#[derive(Debug, Default)]
pub struct ObjTable {
    next: u64,
    objs: BTreeMap<u64, Arc<PxfObject>>,
}

impl ObjTable {
    /// Registers an object and returns its id, `obj:<n>`.
    pub fn put(&mut self, obj: Arc<PxfObject>) -> String {
        self.next += 1;
        self.objs.insert(self.next, obj);
        format!("obj:{}", self.next)
    }

    /// The object behind `obj:<n>`.
    pub fn get(&self, id: &str) -> Option<Arc<PxfObject>> {
        parse_obj(id).and_then(|n| self.objs.get(&n).cloned())
    }

    /// Puts another object under an existing id (a shared copy).
    pub fn replace(&mut self, id: &str, obj: Arc<PxfObject>) {
        if let Some(n) = parse_obj(id) {
            self.objs.insert(n, obj);
        }
    }

    /// Forgets an id.
    pub fn remove(&mut self, id: &str) {
        if let Some(n) = parse_obj(id) {
            self.objs.remove(&n);
        }
    }

    /// Ids registered.
    pub fn len(&self) -> usize {
        self.objs.len()
    }

    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.objs.is_empty()
    }

    /// Every object, for segment lookup.
    pub fn objects(&self) -> impl Iterator<Item = &Arc<PxfObject>> {
        self.objs.values()
    }
}

/// `obj:<n>` -> n.
pub fn parse_obj(id: &str) -> Option<u64> {
    id.strip_prefix("obj:").and_then(|n| n.parse().ok())
}

/// What a provider sees of the request.
pub struct ServiceCtx<'a> {
    /// The host, for nested module calls.
    pub host: &'a crate::Host,
    /// The module call that made the request.
    pub call: CallId,
    /// The calling module.
    pub module: ModuleId,
    /// The calling instance.
    pub instance: crate::InstanceId,
    /// The stage the call belongs to.
    pub stage: Option<StageId>,
    /// Nesting depth of this request (1 = asked by a module that fem-exec
    /// called).
    pub depth: u32,
    /// The chain of calls above this request, outermost first, for
    /// diagnostics (D-098).
    pub chain: Vec<String>,
    /// The call tree's objects.
    pub objects: Arc<Mutex<ObjTable>>,
}

impl std::fmt::Debug for ServiceCtx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServiceCtx")
            .field("call", &self.call)
            .field("module", &self.module)
            .field("depth", &self.depth)
            .field("chain", &self.chain)
            .finish()
    }
}

impl ServiceCtx<'_> {
    /// Registers an object, returning `obj:<n>`.
    pub fn put(&self, obj: Arc<PxfObject>) -> String {
        self.objects
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(obj)
    }

    /// Registers a result under the id `out` names, so that the id stands
    /// for the new object from now on (objects never change, D-045), or
    /// under a new id when `out` is null. The two must have the same type
    /// and the same arrays.
    pub fn put_as(&self, out: &Value, obj: Arc<PxfObject>) -> Result<String, ErrorObject> {
        if out.is_null() {
            return Ok(self.put(obj));
        }
        let old = self.object(out)?;
        let shape = |o: &PxfObject| -> Vec<(String, Vec<usize>)> {
            let all = o.arrays().iter();
            all.map(|(k, a)| (k.to_string(), a.shape().to_vec()))
                .collect()
        };
        if old.object_type() != obj.object_type() || shape(&old) != shape(&obj) {
            return Err(ErrorObject::new(
                codes::BATCH_TYPE_MISMATCH,
                format!(
                    "out names a {} with arrays {:?}, the result is a {} with {:?}",
                    old.object_type(),
                    shape(&old),
                    obj.object_type(),
                    shape(&obj)
                ),
            ));
        }
        let id = out.as_str().unwrap_or_default().to_string();
        let mut g = self.objects.lock().unwrap_or_else(|e| e.into_inner());
        g.replace(&id, obj);
        Ok(id)
    }

    /// The object named by an argument (`"obj:<n>"`), or `invalid_params`.
    pub fn object(&self, arg: &Value) -> Result<Arc<PxfObject>, ErrorObject> {
        let id = arg.as_str().unwrap_or_default();
        self.objects
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
            .ok_or_else(|| {
                ErrorObject::new(
                    codes::BATCH_BAD_REF,
                    format!("{arg} does not name an object of this call"),
                )
            })
    }

    /// `{"ref": "obj:<n>"}` for a new object.
    pub fn reply_obj(&self, obj: Arc<PxfObject>) -> Value {
        serde_json::json!({ "ref": self.put(obj) })
    }
}

/// One service (D-029).
pub trait ServiceProvider: Send + Sync {
    /// Its name.
    fn name(&self) -> &ServiceName;
    /// The version of a service that is not one of the kernel's.
    fn version(&self) -> Option<&str> {
        None
    }
    /// The module that answers, if it is one.
    fn provided_by(&self) -> Option<String> {
        None
    }
    /// Serves one request. Objects in `args` are already `obj:<n>` ids.
    fn call(&self, cx: &ServiceCtx<'_>, args: Value) -> Result<Value, ErrorObject>;
}

/// A provider from a closure (tests, small core services).
pub struct FnService<F> {
    name: ServiceName,
    f: F,
}

impl<F> std::fmt::Debug for FnService<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FnService")
            .field("name", &self.name)
            .finish()
    }
}

impl<F> FnService<F>
where
    F: Fn(&ServiceCtx<'_>, Value) -> Result<Value, ErrorObject> + Send + Sync,
{
    /// Wraps `f` as service `name`.
    #[allow(clippy::new_ret_no_self)]
    pub fn new(name: &str, f: F) -> Arc<dyn ServiceProvider>
    where
        F: 'static,
    {
        Arc::new(FnService {
            name: ServiceName::new(name),
            f,
        })
    }
}

impl<F> ServiceProvider for FnService<F>
where
    F: Fn(&ServiceCtx<'_>, Value) -> Result<Value, ErrorObject> + Send + Sync,
{
    fn name(&self) -> &ServiceName {
        &self.name
    }
    fn call(&self, cx: &ServiceCtx<'_>, args: Value) -> Result<Value, ErrorObject> {
        (self.f)(cx, args)
    }
}

/// Every registered service by name.
#[derive(Default, Clone)]
pub struct ServiceTable {
    map: BTreeMap<String, Arc<dyn ServiceProvider>>,
}

impl std::fmt::Debug for ServiceTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.map.keys()).finish()
    }
}

/// The names a module may call: its `[requires.services]`.
pub type ServiceSet = BTreeSet<String>;

/// Methods every module may send without declaring them: lease and memory
/// calls, logs and `batch` itself (spec, Kernel services).
pub const ALWAYS_ALLOWED: &[&str] = &[
    "batch",
    "lease.acquire",
    "lease.release",
    "core.memory.alloc",
    "core.log.message",
    "core.log.progress",
];

impl ServiceTable {
    /// Puts a provider in the place of the one of the same name.
    pub fn replace(&mut self, p: Arc<dyn ServiceProvider>) {
        self.map.insert(p.name().as_str().to_string(), p);
    }

    /// Adds a provider. A second provider for one name is refused.
    pub fn register(&mut self, p: Arc<dyn ServiceProvider>) -> Result<(), ErrorObject> {
        let name = p.name().as_str().to_string();
        if self.map.contains_key(&name) {
            return Err(ErrorObject::new(
                codes::REGISTRY_ID_DUPLICATE,
                format!("service {name} has two providers"),
            ));
        }
        self.map.insert(name, p);
        Ok(())
    }

    /// The provider of `name`.
    pub fn get(&self, name: &str) -> Option<&Arc<dyn ServiceProvider>> {
        self.map.get(name)
    }

    /// Every name.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.map.keys().map(String::as_str)
    }

    /// The plan-time check of a module's `[requires.services]` (D-029):
    /// one `plan.service_missing` per name with no provider, and per
    /// core service whose version does not satisfy the requirement.
    pub fn check_requires(&self, rec: &crate::ModuleRecord) -> Vec<ErrorObject> {
        let mut errs = Vec::new();
        let Some(req) = rec.manifest.requires.as_ref() else {
            return errs;
        };
        let mut names: Vec<_> = req.services.iter().collect();
        names.sort();
        for (name, want) in names {
            if ALWAYS_ALLOWED.contains(&name.as_str()) {
                continue;
            }
            let Some(by) = self.map.get(name) else {
                let hint = match name.starts_with("ext.") {
                    true => "add a [[service_provider]] whose module provides it",
                    false => "it is not a service of this kernel",
                };
                errs.push(
                    ErrorObject::new(
                        codes::PLAN_SERVICE_MISSING,
                        format!(
                            "{} requires service {name}, which nothing provides",
                            rec.label()
                        ),
                    )
                    .with_module(rec.id.as_str())
                    .with_hint(hint)
                    .with_detail("service", name.clone()),
                );
                continue;
            };
            let core = fem_schema::services::spec(name).map(|s| s.version.to_string());
            if let Some(version) = by.version().map(str::to_string).or(core) {
                // 1, 1.0 and 1.0.0 are the same version.
                let mut full = version.clone();
                while full.split('.').count() < 3 {
                    full += ".0";
                }
                let have = semver::Version::parse(&full).ok();
                let req = semver::VersionReq::parse(want).ok();
                if let (Some(have), Some(req)) = (have, req) {
                    if !req.matches(&have) {
                        errs.push(
                            ErrorObject::new(
                                codes::PLAN_SERVICE_MISSING,
                                format!(
                                    "{} requires {name} {want}, the run has {version}",
                                    rec.label()
                                ),
                            )
                            .with_module(rec.id.as_str()),
                        );
                    }
                }
            }
        }
        errs
    }
}

/// The services a module declared.
pub fn requires_of(rec: &crate::ModuleRecord) -> ServiceSet {
    rec.manifest
        .requires
        .as_ref()
        .map(|r| r.services.keys().cloned().collect())
        .unwrap_or_default()
}

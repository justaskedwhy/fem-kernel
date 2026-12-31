//! The core service table (spec, Kernel services; D-115): name, version,
//! the type each service returns and the schema of its params, embedded
//! from `schemas/msg/services/core/1.0.json`.
//!
//! The BatchExecutor in fem-host uses [`ServiceSpec::param_types`] and
//! [`ServiceSpec::returns`] to check that a `$ref` result fits the
//! parameter it feeds (D-101), and [`check_params`] to validate a request.
//!
//! ```
//! let s = fem_schema::services::spec("core.vector.combine").unwrap();
//! assert_eq!(s.returns.as_deref(), Some("Vector"));
//! assert!(fem_schema::services::check_params("core.vector.dot", &serde_json::json!({"x": "obj:1"})).is_err());
//! ```

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde_json::Value;

/// The schema text.
pub const SOURCE: &str = include_str!("../../../schemas/msg/services/core/1.0.json");

/// One core service.
#[derive(Clone, Debug, PartialEq)]
pub struct ServiceSpec {
    /// `core.<object>.<verb>`.
    pub name: String,
    /// Version, e.g. `1.0`.
    pub version: String,
    /// One line.
    pub summary: String,
    /// The type of object it returns (`Vector`, `CsrMatrix | Vector`,
    /// `Handle`, ...), `None` when it returns nothing.
    pub returns: Option<String>,
    /// Parameter name = expected object type, from the params' `x-type`.
    pub param_types: BTreeMap<String, String>,
    /// Required params.
    pub required: Vec<String>,
    /// What to use instead, for a service that is on its way out (D-070).
    pub deprecated: Option<String>,
}

struct Table {
    root: Value,
    specs: BTreeMap<String, ServiceSpec>,
    validators: BTreeMap<String, jsonschema::Validator>,
}

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        let root: Value = serde_json::from_str(SOURCE).expect("services schema is JSON");
        let mut specs = BTreeMap::new();
        let mut validators = BTreeMap::new();
        let list = root["x-services"].as_object().expect("x-services");
        for (name, e) in list {
            let params_ref = e["params"].as_str().expect("params ref");
            let def = params_ref.trim_start_matches("#/$defs/");
            let params = &root["$defs"][def];
            let mut param_types = BTreeMap::new();
            if let Some(props) = params["properties"].as_object() {
                for (k, v) in props {
                    if let Some(t) = v.get("x-type").and_then(Value::as_str) {
                        param_types.insert(k.clone(), t.to_string());
                    }
                }
            }
            let required = params["required"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            // A self-contained schema for this params object: the shared
            // $defs travel along so its $refs resolve.
            let mut one = params.clone();
            one["$defs"] = root["$defs"].clone();
            let v = jsonschema::validator_for(&one).expect("params schema compiles");
            validators.insert(name.clone(), v);
            specs.insert(
                name.clone(),
                ServiceSpec {
                    name: name.clone(),
                    version: e["version"].as_str().unwrap_or("1.0").to_string(),
                    summary: e["summary"].as_str().unwrap_or_default().to_string(),
                    returns: e["returns"].as_str().map(str::to_string),
                    param_types,
                    required,
                    deprecated: e["deprecated"].as_str().map(str::to_string),
                },
            );
        }
        Table {
            root,
            specs,
            validators,
        }
    })
}

/// Every core service, sorted by name.
pub fn all() -> impl Iterator<Item = &'static ServiceSpec> {
    table().specs.values()
}

/// One core service.
pub fn spec(name: &str) -> Option<&'static ServiceSpec> {
    table().specs.get(name)
}

/// The whole schema, parsed.
pub fn schema() -> &'static Value {
    &table().root
}

/// Checks a request's params against the service's schema. Errors are one
/// line each, `path: message`.
pub fn check_params(name: &str, params: &Value) -> Result<(), Vec<String>> {
    let Some(v) = table().validators.get(name) else {
        return Err(vec![format!("unknown core service {name}")]);
    };
    let errs: Vec<String> = v
        .iter_errors(params)
        .map(|e| {
            // `x-renamed` beside an `enum`: old value = the value it has now.
            let def = table().root["x-services"][name]["params"].as_str();
            let def = def.unwrap_or_default().trim_start_matches('#');
            let at = e.schema_path().as_str();
            let own = at.rsplit_once('/').map_or("", |(p, _)| p);
            let own = table().root.pointer(&format!("{def}{own}"));
            let given = e.instance().as_str().unwrap_or_default();
            let now = own.and_then(|o| o["x-renamed"][given].as_str());
            // Beside the `properties`: the same for the names of params.
            let old = e
                .instance()
                .as_object()
                .filter(|_| at.ends_with("/additionalProperties"));
            let old = old.into_iter().flat_map(|o| o.keys());
            let old = old.filter_map(|k| Some((k, own?["x-renamed"][k].as_str()?)));
            let now = now.map(|n| (given, n));
            let now = now.into_iter().chain(old.map(|(k, n)| (k.as_str(), n)));
            let now: String = now
                .map(|(k, n)| format!("; \"{k}\" is called \"{n}\" now"))
                .collect();
            format!("{}: {}{now}", e.instance_path(), e)
        })
        .collect();
    if errs.is_empty() { Ok(()) } else { Err(errs) }
}

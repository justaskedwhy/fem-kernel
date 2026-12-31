//! What the generators need to know about `schemas/`, language-neutral.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Map, Value};

/// A value's type.
#[derive(Clone, Debug)]
pub enum Ty {
    /// Anything.
    Any,
    Bool,
    Null,
    Int {
        min: Option<i64>,
        max: Option<i64>,
    },
    Num {
        min: Option<f64>,
        max: Option<f64>,
    },
    Str {
        pattern: Option<String>,
    },
    /// One of these strings.
    Enum(Vec<String>),
    List {
        item: Box<Ty>,
        min: Option<u64>,
        max: Option<u64>,
    },
    Tuple(Vec<Ty>),
    Map {
        value: Box<Ty>,
        key_pattern: Option<String>,
    },
    /// Another definition of the same file.
    Ref(String),
    Union(Vec<Ty>),
}

/// One property.
#[derive(Clone, Debug)]
pub struct Field {
    pub name: String,
    pub ty: Ty,
    pub required: bool,
    pub doc: String,
}

/// What an object may hold besides its listed fields.
#[derive(Clone, Debug)]
pub enum Extra {
    Forbid,
    Allow,
    Typed(Ty),
}

/// A named type.
#[derive(Clone, Debug)]
pub enum Def {
    Struct {
        doc: String,
        fields: Vec<Field>,
        extra: Extra,
    },
    Alias {
        doc: String,
        ty: Ty,
    },
}

/// One schema file as a list of named types.
#[derive(Clone, Debug)]
pub struct Module {
    /// File name in the SDKs, e.g. `envelope`.
    pub name: String,
    /// Path under `schemas/`.
    pub source: String,
    pub doc: String,
    /// The type of the whole document.
    pub root: Option<String>,
    pub defs: BTreeMap<String, Def>,
}

/// One array of a PXF type (`x-pxf`).
#[derive(Clone, Debug)]
pub struct ArraySpec {
    pub path: String,
    pub dtype: String,
    pub shape: Vec<String>,
    pub required: bool,
    pub unit: String,
    pub index_of: Option<String>,
}

/// One PXF type.
#[derive(Clone, Debug)]
pub struct PxfType {
    pub name: String,
    pub version: String,
    pub doc: String,
    /// Symbol = pointer into the meta.
    pub symbols: Vec<(String, String)>,
    /// Old name = the name it has now, of arrays and meta keys.
    pub renamed: Vec<(String, String)>,
    pub arrays: Vec<ArraySpec>,
}

/// What a service call gives back to the module.
#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    Nothing,
    /// One kernel object, of this type; `maybe` when it can be absent.
    Object {
        ty: String,
        maybe: bool,
    },
    Scalar,
    /// Whether something was done; it may be ignored.
    Flag,
    Numbers,
    Handle,
    /// The whole result struct.
    Struct(String),
}

/// One argument of a service.
#[derive(Clone, Debug)]
pub struct Arg {
    pub field: Field,
    /// The PXF type of object it takes, for an object argument.
    pub object: Option<String>,
    /// May be given by position; the others only by name.
    pub positional: bool,
}

/// One core service.
#[derive(Clone, Debug)]
pub struct Service {
    pub name: String,
    pub group: String,
    pub verb: String,
    pub summary: String,
    pub params: String,
    pub result: String,
    /// In calling order: `x-args`, or without it the required ones, by
    /// position; then the rest by name.
    pub args: Vec<Arg>,
    pub answer: Answer,
}

/// A port of an operation.
#[derive(Clone, Debug)]
pub struct Port {
    pub name: String,
    /// As written in the descriptor.
    pub decl: String,
    pub types: Vec<String>,
    pub list: bool,
    pub optional: bool,
    /// False for JSON values (`Params`, `Scalars`, ...), which travel next
    /// to the ports.
    pub object: bool,
}

/// One operation of an interface.
#[derive(Clone, Debug)]
pub struct Operation {
    pub name: String,
    pub required: bool,
    pub summary: String,
    /// `(name, descriptor type)`: number, int, string, string\[\].
    pub params: Vec<(String, String)>,
    pub inputs: Vec<Port>,
    pub outputs: Vec<Port>,
}

/// One interface descriptor.
#[derive(Clone, Debug)]
pub struct Interface {
    pub ty: String,
    pub id: String,
    pub summary: String,
    pub stateful: bool,
    pub operations: Vec<Operation>,
    /// Capability key = default, as JSON.
    pub capabilities: Vec<(String, Value)>,
}

/// A fixed point where the kernel calls a module (D-145).
#[derive(Clone, Debug)]
pub struct Hook {
    pub id: String,
    /// `answer` or `event`.
    pub kind: String,
    /// When the kernel calls it.
    pub when: String,
    /// Who answers, the first that is there.
    pub order: Vec<String>,
    /// Its name, signature and summary.
    pub operation: Operation,
    /// What each param and port is.
    pub about: BTreeMap<String, String>,
    pub checks: Vec<String>,
}

/// One error or warning code.
#[derive(Clone, Debug)]
pub struct Code {
    pub code: String,
    /// `None` for warnings and for codes that take the category of their
    /// cause.
    pub category: Option<String>,
    pub meaning: String,
    /// What to do about it, from `[explain]`.
    pub fix: String,
}

/// Everything read from `schemas/`.
#[derive(Clone, Debug)]
pub struct Schemas {
    pub modules: Vec<Module>,
    pub pxf: Vec<PxfType>,
    pub services: Vec<Service>,
    pub interfaces: Vec<Interface>,
    pub hooks: Vec<Hook>,
    /// `(name, JSON-RPC number)`.
    pub categories: Vec<(String, i64)>,
    pub errors: Vec<Code>,
    pub warnings: Vec<Code>,
}

/// The major version of every schema so far.
const MAJOR: u32 = 1;

/// Port types that are JSON values, as in fem-schema's `NON_PXF_TYPES`.
const JSON_PORTS: &[&str] = &["Params", "StepResult", "FileList", "Scalars", "string"];

/// `HistoryDrop_oldestParams` to `HistoryDropOldestParams`. The services'
/// empty result, `None`, would be a keyword in Python.
pub fn camel(s: &str) -> String {
    if s == "None" {
        return "NoResult".into();
    }
    s.trim_start_matches('$')
        .split(['_', '.', '-'])
        .map(|w| {
            let mut c = w.chars();
            c.next()
                .map(|f| f.to_ascii_uppercase().to_string() + c.as_str())
                .unwrap_or_default()
        })
        .collect()
}

fn text(v: &Value, key: &str) -> String {
    v[key].as_str().unwrap_or_default().to_string()
}

fn read_json(root: &Path, file: &str) -> Result<Value, String> {
    let p = root.join("schemas").join(file);
    let t = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_json::from_str(&t).map_err(|e| format!("{}: {e}", p.display()))
}

fn read_toml(root: &Path, file: &str) -> Result<Value, String> {
    let p = root.join("schemas").join(file);
    let t = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    toml::from_str(&t).map_err(|e| format!("{}: {e}", p.display()))
}

// ---------------------------------------------------------------- types

struct Builder {
    file: String,
    root: String,
    defs: BTreeMap<String, Def>,
}

impl Builder {
    fn module(name: &str, file: &str, v: &Value) -> Result<Module, String> {
        let is_root = v.get("properties").is_some();
        let root = camel(&text(v, "title"));
        let mut b = Builder {
            file: file.into(),
            root: root.clone(),
            defs: BTreeMap::new(),
        };
        for (k, d) in v["$defs"].as_object().into_iter().flatten() {
            b.define(&camel(k), d)?;
        }
        if is_root {
            b.define(&root, v)?;
        }
        Ok(Module {
            name: name.into(),
            source: file.into(),
            doc: text(v, "description"),
            root: is_root.then_some(root),
            defs: b.defs,
        })
    }

    fn define(&mut self, name: &str, v: &Value) -> Result<(), String> {
        let doc = text(v, "description");
        let def = match v["properties"].as_object() {
            Some(props) => self.object(name, v, props, doc)?,
            None => Def::Alias {
                ty: self.ty(name, v)?,
                doc,
            },
        };
        if self.defs.insert(name.into(), def).is_some() {
            return Err(format!("{}: two types named {name}", self.file));
        }
        Ok(())
    }

    fn object(
        &mut self,
        name: &str,
        v: &Value,
        props: &Map<String, Value>,
        doc: String,
    ) -> Result<Def, String> {
        let required: Vec<&str> = v["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let mut fields = Vec::new();
        for (k, p) in props {
            fields.push(Field {
                name: k.clone(),
                ty: self.ty(&format!("{name}{}", camel(k)), p)?,
                required: required.contains(&k.as_str()),
                doc: text(p, "description"),
            });
        }
        let extra = match &v["additionalProperties"] {
            Value::Bool(false) => Extra::Forbid,
            Value::Object(_) => {
                Extra::Typed(self.ty(&format!("{name}Extra"), &v["additionalProperties"])?)
            }
            _ => Extra::Allow,
        };
        Ok(Def::Struct { doc, fields, extra })
    }

    /// The type of one schema node; an object with properties becomes a
    /// definition of its own, called `hint`.
    fn ty(&mut self, hint: &str, v: &Value) -> Result<Ty, String> {
        if let Some(r) = v["$ref"].as_str() {
            return Ok(Ty::Ref(match r.strip_prefix("#/$defs/") {
                Some(n) => camel(n),
                None if r == "#" => self.root.clone(),
                None => return Err(format!("{}: $ref {r} is not supported", self.file)),
            }));
        }
        if let Some(c) = v.get("const") {
            let c = c
                .as_str()
                .ok_or_else(|| format!("{}: {hint}: only string constants", self.file))?;
            return Ok(Ty::Enum(vec![c.into()]));
        }
        if let Some(e) = v["enum"].as_array() {
            return Ok(Ty::Enum(
                e.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect(),
            ));
        }
        if let Some(alts) = v["oneOf"].as_array() {
            let alts: Result<Vec<Ty>, String> = alts
                .iter()
                .enumerate()
                .map(|(i, a)| self.ty(&format!("{hint}{}", i + 1), a))
                .collect();
            return Ok(Ty::Union(alts?));
        }
        if let Some(list) = v["type"].as_array() {
            let alts: Result<Vec<Ty>, String> = list
                .iter()
                .map(|t| {
                    let mut one = v.clone();
                    one["type"] = t.clone();
                    self.ty(hint, &one)
                })
                .collect();
            return Ok(Ty::Union(alts?));
        }
        let Some(kind) = v["type"].as_str() else {
            return Ok(Ty::Any);
        };
        Ok(match kind {
            "boolean" => Ty::Bool,
            "null" => Ty::Null,
            "integer" => Ty::Int {
                min: v["minimum"].as_i64(),
                max: v["maximum"].as_i64(),
            },
            "number" => Ty::Num {
                min: v["minimum"].as_f64(),
                max: v["maximum"].as_f64(),
            },
            "string" => Ty::Str {
                // A reader knows one major version: `fem.problem/2.0` is refused.
                pattern: v["pattern"]
                    .as_str()
                    .map(|p| p.replace("/[0-9]+\\.[0-9]+$", &format!("/{MAJOR}\\.[0-9]+$"))),
            },
            "array" => match v["prefixItems"].as_array() {
                Some(items) => Ty::Tuple(
                    items
                        .iter()
                        .enumerate()
                        .map(|(i, t)| self.ty(&format!("{hint}{}", i + 1), t))
                        .collect::<Result<_, _>>()?,
                ),
                None => Ty::List {
                    item: Box::new(match v.get("items") {
                        Some(t) => self.ty(&format!("{hint}Item"), t)?,
                        None => Ty::Any,
                    }),
                    min: v["minItems"].as_u64(),
                    max: v["maxItems"].as_u64(),
                },
            },
            "object" => match v["properties"].as_object() {
                Some(p) if !p.is_empty() => {
                    self.define(hint, v)?;
                    Ty::Ref(hint.into())
                }
                _ => Ty::Map {
                    value: Box::new(match v.get("additionalProperties") {
                        Some(t @ Value::Object(_)) => self.ty(&format!("{hint}Value"), t)?,
                        _ => Ty::Any,
                    }),
                    key_pattern: v["propertyNames"]["pattern"].as_str().map(str::to_string),
                },
            },
            other => return Err(format!("{}: type {other} is not supported", self.file)),
        })
    }
}

// ---------------------------------------------------------------- loading

/// `(module name, file)` of every schema the SDKs have types for.
const FILES: &[(&str, &str)] = &[
    ("envelope", "msg/envelope/1.0.json"),
    ("core", "msg/services/core/1.0.json"),
    ("error", "error/1.0.json"),
    ("manifest", "manifest/1.1.json"),
    ("lock", "lock/1.0.json"),
    ("problem", "problem/1.0.json"),
    ("run", "run/1.0.json"),
    ("iface", "iface/1.0.json"),
];

impl Schemas {
    /// Reads and checks everything.
    pub fn load(root: &Path) -> Result<Schemas, String> {
        let mut modules = Vec::new();
        for (name, file) in FILES {
            modules.push(Builder::module(name, file, &read_json(root, file)?)?);
        }
        let mut pxf_module = Module {
            name: "pxf".into(),
            source: "pxf/*/1.0.json".into(),
            doc: "The `meta` part of every PXF object header.".into(),
            root: None,
            defs: BTreeMap::new(),
        };
        let mut pxf = Vec::new();
        for name in folders(root, "pxf")? {
            let file = format!("pxf/{name}/1.0.json");
            let v = read_json(root, &file)?;
            pxf_module
                .defs
                .extend(Builder::module("pxf", &file, &v)?.defs);
            pxf.push(pxf_type(&name, &v));
        }
        modules.push(pxf_module);
        let interfaces = folders(root, "iface")?
            .iter()
            .map(|t| interface(&read_toml(root, &format!("iface/{t}/1.toml"))?))
            .collect::<Result<Vec<_>, String>>()?;
        let hooks = folders(root, "hook")?
            .iter()
            .map(|t| Ok(hook(t, &read_toml(root, &format!("hook/{t}/1.toml"))?)))
            .collect::<Result<Vec<_>, String>>()?;
        let core = read_json(root, "msg/services/core/1.0.json")?;
        let catalog = read_toml(root, "error/catalog.toml")?;
        let mut categories: Vec<(String, i64)> = catalog["categories"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, v)| (k.clone(), v["jsonrpc"].as_i64().unwrap_or(-32603)))
            .collect();
        categories.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        Ok(Schemas {
            services: services(&core, &modules)?,
            modules,
            pxf,
            interfaces,
            hooks,
            categories,
            errors: codes(&catalog["errors"], &catalog["explain"]),
            warnings: codes(&catalog["warnings"], &catalog["explain"]),
        })
    }
}

fn folders(root: &Path, area: &str) -> Result<Vec<String>, String> {
    let dir = root.join("schemas").join(area);
    let mut v: Vec<String> = std::fs::read_dir(&dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(Result::ok)
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    Ok(v)
}

fn codes(v: &Value, explain: &Value) -> Vec<Code> {
    let mut out: Vec<Code> = v
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(_, e)| e["retired"] != true)
        .map(|(k, e)| Code {
            code: k.clone(),
            category: e["category"]
                .as_str()
                .filter(|c| *c != "inherit")
                .map(str::to_string),
            meaning: text(e, "meaning"),
            fix: text(&explain[k], "fix").trim_end().to_string(),
        })
        .collect();
    out.sort_by(|a, b| a.code.cmp(&b.code));
    out
}

/// Names and texts, owned.
fn named(v: &Value) -> Vec<(String, String)> {
    pairs(v).map(|(k, t)| (k.clone(), t.to_string())).collect()
}

fn pxf_type(name: &str, v: &Value) -> PxfType {
    let x = &v["x-pxf"];
    PxfType {
        name: name.into(),
        version: text(x, "version"),
        doc: text(v, "description")
            .replace(
                " The schema checks the header's meta; x-pxf lists the arrays.",
                "",
            )
            .trim()
            .to_string(),
        symbols: named(&x["symbols"]),
        renamed: named(&x["renamed"]),
        arrays: x["arrays"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|a| ArraySpec {
                path: text(a, "path"),
                dtype: text(a, "dtype"),
                shape: a["shape"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|d| d.as_str().map_or_else(|| d.to_string(), str::to_string))
                    .collect(),
                required: a["required"] == true,
                unit: text(a, "unit"),
                index_of: a["index_of"].as_str().map(str::to_string),
            })
            .collect(),
    }
}

fn port(name: &str, decl: &str) -> Port {
    let (body, optional) = match decl.strip_suffix('?') {
        Some(b) => (b, true),
        None => (decl, false),
    };
    let types: Vec<String> = body
        .split('|')
        .map(|t| t.trim().trim_end_matches("[]").to_string())
        .collect();
    Port {
        name: name.into(),
        decl: decl.into(),
        list: body.contains("[]"),
        optional,
        object: !types.iter().any(|t| JSON_PORTS.contains(&t.as_str())),
        types,
    }
}

fn pairs(v: &Value) -> impl Iterator<Item = (&String, &str)> {
    let all = v.as_object().into_iter().flatten();
    all.map(|(k, d)| (k, d.as_str().unwrap_or_default()))
}

fn ports(v: &Value) -> Vec<Port> {
    pairs(v).map(|(k, d)| port(k, d)).collect()
}

/// Name, summary and signature.
fn operation(name: String, o: &Value) -> Operation {
    Operation {
        name,
        required: o["required"] == true,
        summary: text(o, "summary"),
        params: pairs(&o["params"])
            .map(|(k, t)| (k.clone(), t.to_string()))
            .collect(),
        inputs: ports(&o["inputs"]),
        outputs: ports(&o["outputs"]),
    }
}

fn hook(name: &str, v: &Value) -> Hook {
    let list = |k: &str| {
        let all = v[k].as_array().into_iter().flatten();
        all.filter_map(Value::as_str).map(str::to_string).collect()
    };
    Hook {
        id: text(v, "hook"),
        kind: text(v, "kind"),
        when: text(v, "when"),
        order: list("order"),
        operation: operation(name.into(), v),
        about: pairs(&v["about"])
            .map(|(k, t)| (k.clone(), t.to_string()))
            .collect(),
        checks: list("checks"),
    }
}

fn interface(v: &Value) -> Result<Interface, String> {
    Ok(Interface {
        ty: text(v, "type"),
        id: text(v, "interface"),
        summary: text(v, "summary"),
        stateful: v["stateful"] == true,
        operations: v["operation"]
            .as_array()
            .ok_or("interface without operations")?
            .iter()
            .map(|o| operation(text(o, "name"), o))
            .collect(),
        capabilities: v["capabilities"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, c)| (k.clone(), c["default"].clone()))
            .collect(),
    })
}

fn services(core: &Value, modules: &[Module]) -> Result<Vec<Service>, String> {
    let types = &modules
        .iter()
        .find(|m| m.name == "core")
        .expect("listed in FILES")
        .defs;
    let mut out = Vec::new();
    for (name, e) in core["x-services"].as_object().into_iter().flatten() {
        let mut parts = name.split('.').skip(1);
        let (Some(group), Some(verb)) = (parts.next(), parts.next()) else {
            return Err(format!("service {name} is not core.<object>.<verb>"));
        };
        let def = |k: &str| text(e, k).trim_start_matches("#/$defs/").to_string();
        let (params, result) = (def("params"), def("result"));
        let schema = &core["$defs"][&params];
        let fields = |n: &str| -> Result<Vec<Field>, String> {
            match types.get(&camel(n)) {
                Some(Def::Struct { fields, .. }) => Ok(fields.clone()),
                // An object without properties is an alias of a map.
                Some(Def::Alias { .. }) => Ok(vec![]),
                None => Err(format!("{name}: no type {n}")),
            }
        };
        let first: Vec<&str> = schema["x-args"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let place = |f: &Field| -> Option<usize> {
            match first.is_empty() {
                true => f.required.then_some(0),
                false => first.iter().position(|a| *a == f.name),
            }
        };
        let mut args: Vec<Arg> = fields(&params)?
            .into_iter()
            .map(|field| Arg {
                object: schema["properties"][&field.name]["x-type"]
                    .as_str()
                    .filter(|t| *t != "Handle")
                    .map(str::to_string),
                positional: place(&field).is_some(),
                field,
            })
            .collect();
        args.sort_by_key(|a| place(&a.field).unwrap_or(usize::MAX));
        let res = fields(&result)?;
        let one = |k: &str| res.len() == 1 && res[0].name == k;
        let returns = text(e, "returns");
        let answer = if res.is_empty() {
            Answer::Nothing
        } else if let Some(r) = res.iter().find(|f| f.name == "ref") {
            Answer::Object {
                ty: returns,
                maybe: !r.required,
            }
        } else if one("value") {
            Answer::Scalar
        } else if one("stored") {
            Answer::Flag
        } else if one("values") {
            Answer::Numbers
        } else if one("handle") {
            Answer::Handle
        } else {
            Answer::Struct(camel(&result))
        };
        out.push(Service {
            name: name.clone(),
            group: group.into(),
            verb: verb.into(),
            summary: text(e, "summary"),
            params: camel(&params),
            result: camel(&result),
            args,
            answer,
        });
    }
    Ok(out)
}

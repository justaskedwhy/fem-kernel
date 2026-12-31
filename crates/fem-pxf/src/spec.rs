//! Object specs: what arrays each PXF object type has, read from the
//! `x-pxf` block of its schema in `schemas/pxf/<Type>/1.0.json`.
//!
//! The schema files are the single source (D-048): their JSON Schema part
//! checks the header's `meta`, and their `x-pxf` part lists the arrays with
//! dtype, shape symbols, unit rule and index rules. fem-pxf reads them once,
//! at first use, so adding an object type needs a schema file and one line
//! in [`SCHEMA_FILES`], and no hand-written checks.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde::Deserialize;
use serde_json::Value;

use crate::DType;

/// One entry in a shape: a fixed size, a symbol, or "any trailing axes".
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShapeDim {
    /// Exactly this size.
    Fixed(usize),
    /// A named size such as `N`. With `per_instance`, written `C*`, the
    /// symbol is separate for each instance of a `*` path (each cell block
    /// has its own `C`). `plus` covers `C+1` for offset arrays.
    Sym {
        /// The symbol name.
        name: String,
        /// One value per `*` instance.
        per_instance: bool,
        /// Added to the symbol's value: `n+1` has `plus = 1`.
        plus: usize,
    },
    /// `...`: any number of trailing axes of any size (value shapes).
    Rest,
}

/// Which unit an array must carry (D-015).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UnitRule {
    /// Physical: a unit must be given (any unit).
    Required,
    /// A unit must be given and must be dimensionless (`"1"`).
    Dimensionless,
    /// Indices and tags: no unit, or `"1"`.
    Index,
}

/// One array of an object type.
#[derive(Clone, Debug)]
pub struct ArraySpec {
    /// Path pattern, `*` stands for a block number: `blocks/*/connectivity`.
    pub path: String,
    /// Exactly one dtype (D-076).
    pub dtype: DType,
    /// Shape symbols.
    pub shape: Vec<ShapeDim>,
    /// Must be present (for `*` paths: in every instance that exists).
    pub required: bool,
    /// Unit rule.
    pub unit: UnitRule,
    /// Every value is an index `< symbol` (e.g. connectivity into `N` points).
    pub index_of: Option<String>,
    /// The array is CSR offsets into this other array: starts at 0, never
    /// decreases, ends at the other array's length.
    pub offsets_into: Option<String>,
}

/// Everything fem-pxf knows about one object type and version.
#[derive(Debug)]
pub struct ObjectSpec {
    /// Type name, e.g. `Mesh`.
    pub type_name: String,
    /// `Mesh/1.0`.
    pub schema: String,
    /// The arrays.
    pub arrays: Vec<ArraySpec>,
    /// Symbols bound from meta by JSON pointer, e.g. `D` = `/num_dofs`.
    pub meta_symbols: Vec<(String, String)>,
    /// Old names of arrays and meta keys, each with the name it has now.
    /// They are refused; the message gives the new name.
    pub renamed: Vec<(String, String)>,
    validator: jsonschema::Validator,
}

impl ObjectSpec {
    /// Checks the header's meta against the schema. Returns every problem
    /// as `path: message`.
    pub fn check_meta(&self, meta: &Value) -> Result<(), Vec<String>> {
        let errs: Vec<String> = self
            .validator
            .iter_errors(meta)
            .map(|e| {
                let p = e.instance_path().to_string();
                if p.is_empty() {
                    format!("meta: {e}")
                } else {
                    format!("meta{p}: {e}")
                }
            })
            .collect();
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }

    /// The spec whose pattern matches `path`, and the `*` instance: a number,
    /// or the name of a field or coefficient.
    pub fn match_path<'p>(&self, path: &'p str) -> Option<(&ArraySpec, Option<&'p str>)> {
        self.arrays
            .iter()
            .find_map(|a| match_pattern(&a.path, path).map(|inst| (a, inst)))
    }
}

/// Matches `blocks/*/connectivity` against `blocks/3/connectivity`.
/// Returns `Some(None)` for an exact match, `Some(Some("3"))` for a `*` match.
pub(crate) fn match_pattern<'p>(pattern: &str, path: &'p str) -> Option<Option<&'p str>> {
    let mut inst = None;
    let mut pp = pattern.split('/');
    let mut ap = path.split('/');
    loop {
        match (pp.next(), ap.next()) {
            (None, None) => return Some(inst),
            (Some("*"), Some(a)) => {
                let number = a.starts_with(|c: char| c.is_ascii_digit());
                if a.is_empty() || number && a.parse::<u32>().ok()?.to_string() != a {
                    return None;
                }
                inst = Some(a);
            }
            (Some(p), Some(a)) if p == a => {}
            _ => return None,
        }
    }
}

/// Replaces the `*` in a pattern with an instance.
pub(crate) fn instantiate(pattern: &str, inst: Option<&str>) -> String {
    match inst {
        Some(i) => pattern.replacen('*', i, 1),
        None => pattern.to_string(),
    }
}

/// The schema files fem-pxf knows, embedded at compile time.
pub const SCHEMA_FILES: &[(&str, &str)] = &[
    (
        "Mesh/1.0",
        include_str!("../../../schemas/pxf/Mesh/1.0.json"),
    ),
    (
        "RefCell/1.0",
        include_str!("../../../schemas/pxf/RefCell/1.0.json"),
    ),
    (
        "ElementSpec/1.0",
        include_str!("../../../schemas/pxf/ElementSpec/1.0.json"),
    ),
    (
        "BasisTable/1.0",
        include_str!("../../../schemas/pxf/BasisTable/1.0.json"),
    ),
    (
        "QuadratureRule/1.0",
        include_str!("../../../schemas/pxf/QuadratureRule/1.0.json"),
    ),
    (
        "DofMap/1.0",
        include_str!("../../../schemas/pxf/DofMap/1.0.json"),
    ),
    (
        "LocalMatrices/1.0",
        include_str!("../../../schemas/pxf/LocalMatrices/1.0.json"),
    ),
    (
        "LocalVectors/1.0",
        include_str!("../../../schemas/pxf/LocalVectors/1.0.json"),
    ),
    (
        "CsrMatrix/1.0",
        include_str!("../../../schemas/pxf/CsrMatrix/1.0.json"),
    ),
    (
        "Vector/1.0",
        include_str!("../../../schemas/pxf/Vector/1.0.json"),
    ),
    (
        "Solution/1.0",
        include_str!("../../../schemas/pxf/Solution/1.0.json"),
    ),
    (
        "Field/1.0",
        include_str!("../../../schemas/pxf/Field/1.0.json"),
    ),
    (
        "LinalgReport/1.0",
        include_str!("../../../schemas/pxf/LinalgReport/1.0.json"),
    ),
    (
        "CellMap/1.0",
        include_str!("../../../schemas/pxf/CellMap/1.0.json"),
    ),
    (
        "EigenResult/1.0",
        include_str!("../../../schemas/pxf/EigenResult/1.0.json"),
    ),
    (
        "WeakForm/1.0",
        include_str!("../../../schemas/pxf/WeakForm/1.0.json"),
    ),
    (
        "TimeSystem/1.0",
        include_str!("../../../schemas/pxf/TimeSystem/1.0.json"),
    ),
    (
        "Constraints/1.0",
        include_str!("../../../schemas/pxf/Constraints/1.0.json"),
    ),
    (
        "SpaceParts/1.0",
        include_str!("../../../schemas/pxf/SpaceParts/1.0.json"),
    ),
    (
        "Array/1.0",
        include_str!("../../../schemas/pxf/Array/1.0.json"),
    ),
    (
        "Operator/1.0",
        include_str!("../../../schemas/pxf/Operator/1.0.json"),
    ),
    (
        "FieldSplit/1.0",
        include_str!("../../../schemas/pxf/FieldSplit/1.0.json"),
    ),
    (
        "AuxDecl/1.0",
        include_str!("../../../schemas/pxf/AuxDecl/1.0.json"),
    ),
    (
        "CellBatch/1.0",
        include_str!("../../../schemas/pxf/CellBatch/1.0.json"),
    ),
    (
        "FacetBatch/1.0",
        include_str!("../../../schemas/pxf/FacetBatch/1.0.json"),
    ),
    (
        "CompiledFormulation/1.0",
        include_str!("../../../schemas/pxf/CompiledFormulation/1.0.json"),
    ),
    (
        "ErrorIndicator/1.0",
        include_str!("../../../schemas/pxf/ErrorIndicator/1.0.json"),
    ),
    (
        "MeshTopology/1.0",
        include_str!("../../../schemas/pxf/MeshTopology/1.0.json"),
    ),
];

#[derive(Deserialize)]
struct RawXPxf {
    #[serde(rename = "type")]
    type_name: String,
    version: String,
    #[serde(default)]
    symbols: BTreeMap<String, String>,
    #[serde(default)]
    renamed: BTreeMap<String, String>,
    arrays: Vec<RawArray>,
}

#[derive(Deserialize)]
struct RawArray {
    path: String,
    dtype: String,
    shape: Vec<Value>,
    required: bool,
    unit: UnitRule,
    #[serde(default)]
    index_of: Option<String>,
    #[serde(default)]
    offsets_into: Option<String>,
}

fn parse_dim(v: &Value) -> Result<ShapeDim, String> {
    match v {
        Value::Number(n) => n
            .as_u64()
            .map(|n| ShapeDim::Fixed(n as usize))
            .ok_or_else(|| format!("bad fixed size {n}")),
        Value::String(s) if s == "..." => Ok(ShapeDim::Rest),
        Value::String(s) => {
            let (base, plus) = match s.split_once('+') {
                Some((b, p)) => (b, p.parse().map_err(|_| format!("bad symbol {s}"))?),
                None => (s.as_str(), 0),
            };
            let (name, per_instance) = match base.strip_suffix('*') {
                Some(n) => (n, true),
                None => (base, false),
            };
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return Err(format!("bad symbol {s}"));
            }
            Ok(ShapeDim::Sym {
                name: name.to_string(),
                per_instance,
                plus,
            })
        }
        other => Err(format!("bad shape entry {other}")),
    }
}

fn load(schema: &str, text: &str) -> Result<ObjectSpec, String> {
    let mut doc: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let x = doc
        .as_object_mut()
        .and_then(|o| o.remove("x-pxf"))
        .ok_or("no x-pxf block")?;
    let raw: RawXPxf = serde_json::from_value(x).map_err(|e| e.to_string())?;
    let want = format!("{}/{}", raw.type_name, raw.version);
    if want != schema {
        return Err(format!("x-pxf says {want}"));
    }
    let mut arrays = Vec::new();
    for a in raw.arrays {
        let dtype = DType::parse(&a.dtype).ok_or(format!("bad dtype {}", a.dtype))?;
        let shape = a
            .shape
            .iter()
            .map(parse_dim)
            .collect::<Result<Vec<_>, _>>()?;
        let rest = shape.iter().position(|d| *d == ShapeDim::Rest);
        if rest.is_some_and(|i| i + 1 != shape.len()) {
            return Err(format!("{}: `...` must be last", a.path));
        }
        arrays.push(ArraySpec {
            path: a.path,
            dtype,
            shape,
            required: a.required,
            unit: a.unit,
            index_of: a.index_of,
            offsets_into: a.offsets_into,
        });
    }
    let validator = jsonschema::validator_for(&doc).map_err(|e| e.to_string())?;
    Ok(ObjectSpec {
        type_name: raw.type_name,
        schema: want,
        arrays,
        meta_symbols: raw.symbols.into_iter().collect(),
        renamed: raw.renamed.into_iter().collect(),
        validator,
    })
}

fn registry() -> &'static BTreeMap<&'static str, ObjectSpec> {
    static R: OnceLock<BTreeMap<&'static str, ObjectSpec>> = OnceLock::new();
    R.get_or_init(|| {
        SCHEMA_FILES
            .iter()
            .map(|(id, text)| {
                let spec = load(id, text)
                    .unwrap_or_else(|e| panic!("embedded schema pxf/{id} is invalid: {e}"));
                (*id, spec)
            })
            .collect()
    })
}

/// The spec for a schema id such as `Mesh/1.0`. A header that names a newer
/// minor version of a known major (`Mesh/1.3`) is read with the newest spec
/// of that major this kernel has (lenient, D-070).
pub fn spec_for(schema: &str) -> Option<&'static ObjectSpec> {
    let reg = registry();
    if let Some(s) = reg.get(schema) {
        return Some(s);
    }
    let (ty, ver) = schema.split_once('/')?;
    let major = ver.split('.').next()?;
    reg.iter()
        .filter(|(id, _)| {
            id.split_once('/')
                .is_some_and(|(t, v)| t == ty && v.split('.').next() == Some(major))
        })
        .map(|(_, s)| s)
        .next_back()
}

/// Every known object schema id.
pub fn known_schemas() -> Vec<&'static str> {
    registry().keys().copied().collect()
}

/// A PXF object type with a schema in `schemas/pxf/` (LLD: `PxfType`).
///
/// The marker types in [`crate::types`] implement it. Their array lists
/// come from the schema file rather than from generated Rust code (see the
/// module docs).
pub trait PxfType {
    /// The type name, e.g. `"Mesh"`.
    const TYPE: &'static str;
    /// The schema id, e.g. `"Mesh/1.0"`.
    const SCHEMA: &'static str;
    /// The arrays and meta schema.
    fn spec() -> &'static ObjectSpec {
        spec_for(Self::SCHEMA).expect("every PxfType has an embedded schema")
    }
}

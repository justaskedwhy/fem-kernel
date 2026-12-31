//! The fourteen interface descriptors (D-096), embedded at compile time
//! from `schemas/iface/<type>/1.toml` and checked against
//! `schemas/iface/1.0.json` on first use.
//!
//! ```
//! let linalg = fem_schema::iface::descriptor("linalg").unwrap();
//! assert_eq!(linalg.interface.as_str(), "linalg/1.0");
//! assert!(fem_schema::iface::operation(linalg, "solve").is_some());
//! ```

use std::collections::BTreeMap;
use std::sync::OnceLock;

use crate::generated::iface::{Interface, Operation};

macro_rules! descriptors {
    ($($t:literal),* $(,)?) => {
        /// `(module type, descriptor TOML)` for every module type.
        pub const SOURCES: &[(&str, &str)] = &[
            $(($t, include_str!(concat!("../../../schemas/iface/", $t, "/1.toml")))),*
        ];
    };
}

descriptors!(
    "mesher",
    "mesh_transform",
    "element",
    "quadrature",
    "function_space",
    "formulation",
    "form_transform",
    "form_compiler",
    "bc",
    "linalg",
    "time_integrator",
    "postprocessor",
    "writer",
    "monolithic",
);

/// Port types that are plain JSON or kernel handles in the run frame, not
/// PXF objects with a schema in `schemas/pxf/`.
pub const NON_PXF_TYPES: &[&str] = &[
    "Params",
    "ObjRef",
    "StepResult",
    "FileList",
    "Scalars",
    "string",
];

fn all() -> &'static BTreeMap<&'static str, Interface> {
    static ALL: OnceLock<BTreeMap<&'static str, Interface>> = OnceLock::new();
    ALL.get_or_init(|| {
        SOURCES
            .iter()
            .map(|(t, src)| {
                let d: Interface = crate::from_toml(src)
                    .unwrap_or_else(|e| panic!("schemas/iface/{t}/1.toml: {e}"));
                (*t, d)
            })
            .collect()
    })
}

/// The descriptor of a module type (`"linalg"`), or of `"linalg/1"`.
pub fn descriptor(module_type: &str) -> Option<&'static Interface> {
    let t = module_type.split('/').next().unwrap_or(module_type);
    all().get(t)
}

/// Every descriptor, by module type.
pub fn descriptors() -> impl Iterator<Item = (&'static str, &'static Interface)> {
    all().iter().map(|(k, v)| (*k, v))
}

/// One operation of a descriptor.
pub fn operation<'a>(iface: &'a Interface, name: &str) -> Option<&'a Operation> {
    iface.operation.iter().find(|o| o.name.as_str() == name)
}

/// A port type as written in a descriptor, e.g. `"CsrMatrix | Operator"`
/// or `"RefCell[]?"`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortType {
    /// The alternatives; each may be a list (`[]`).
    pub alternatives: Vec<(String, bool)>,
    /// Ends in `?`.
    pub optional: bool,
}

impl PortType {
    /// Parses the descriptor notation.
    pub fn parse(text: &str) -> PortType {
        let (body, optional) = match text.strip_suffix('?') {
            Some(b) => (b, true),
            None => (text, false),
        };
        let alternatives = body
            .split('|')
            .map(|a| {
                let a = a.trim();
                match a.strip_suffix("[]") {
                    Some(n) => (n.to_string(), true),
                    None => (a.to_string(), false),
                }
            })
            .collect();
        PortType {
            alternatives,
            optional,
        }
    }

    /// True when an object of PXF type `ty` fits one alternative.
    pub fn accepts(&self, ty: &str) -> bool {
        self.alternatives.iter().any(|(n, _)| n == ty)
    }
}

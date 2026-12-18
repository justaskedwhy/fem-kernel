//! Schema identity and version negotiation.

use std::fmt;
use std::sync::OnceLock;

use serde::Serialize;
use serde::de::DeserializeOwned;

/// Name and version of one schema, e.g. `problem` 1.0.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct SchemaId {
    /// Short name, e.g. `"problem"`, `"manifest"`, `"msg.envelope"`.
    pub name: &'static str,
    /// Major version: may change anything.
    pub major: u16,
    /// Minor version: only adds optional fields.
    pub minor: u16,
}

impl fmt::Display for SchemaId {
    /// Written as `fem.<name>/<major>.<minor>`, e.g. `fem.problem/1.0`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "fem.{}/{}.{}", self.name, self.major, self.minor)
    }
}

/// How strictly a document is read (D-070).
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Strictness {
    /// Files people write (problem files, manifests, modules.lock): an
    /// unknown key is an error, because it is almost always a typo.
    Strict,
    /// Messages: fields from a newer minor version are ignored, so an older
    /// kernel can still talk to a newer module.
    Lenient,
}

/// Implemented for every top-level generated type.
pub trait Schema: Serialize + DeserializeOwned + Send + Sync + 'static {
    /// The schema's name and version.
    const ID: SchemaId;
    /// The JSON Schema text, embedded at compile time.
    const SOURCE: &'static str;
    /// Strict for files, lenient for messages.
    const STRICTNESS: Strictness;
    /// The key that carries the document's own version, if any:
    /// `schema = "fem.problem/1.0"` or `manifest_version = 1`.
    const VERSION_KEY: Option<&'static str>;

    /// The compiled validator, built once on first use.
    fn validator() -> &'static jsonschema::Validator;

    /// The schema as JSON, parsed once on first use.
    fn schema_value() -> &'static serde_json::Value;
}

/// Builds the validator and schema value cells for one type.
pub(crate) struct Compiled {
    pub value: OnceLock<serde_json::Value>,
    pub validator: OnceLock<jsonschema::Validator>,
}

impl Compiled {
    pub const fn new() -> Self {
        Compiled {
            value: OnceLock::new(),
            validator: OnceLock::new(),
        }
    }

    pub fn value(&self, source: &'static str) -> &serde_json::Value {
        self.value
            .get_or_init(|| serde_json::from_str(source).expect("embedded schema is valid JSON"))
    }

    pub fn validator(&self, source: &'static str) -> &jsonschema::Validator {
        self.validator.get_or_init(|| {
            jsonschema::validator_for(self.value(source)).expect("embedded schema compiles")
        })
    }
}

/// The highest version both sides support, used at the module handshake.
///
/// Each list names versions a side can read. A reader of minor `m` also
/// reads every older minor of the same major, so two entries with the same
/// name and major meet at the smaller minor. Returns `None` when no name and
/// major are shared.
pub fn negotiate(ours: &[SchemaId], theirs: &[SchemaId]) -> Option<SchemaId> {
    let mut best: Option<SchemaId> = None;
    for o in ours {
        for t in theirs {
            if o.name == t.name && o.major == t.major {
                let c = SchemaId {
                    minor: o.minor.min(t.minor),
                    ..*o
                };
                if best.is_none_or(|b| (c.major, c.minor) > (b.major, b.minor)) {
                    best = Some(c);
                }
            }
        }
    }
    best
}

/// Reads a version written in a document: `"fem.problem/1.2"`, `"1.2"` or `1`.
pub(crate) fn parse_version(v: &serde_json::Value) -> Option<(u16, u16)> {
    match v {
        serde_json::Value::Number(n) => Some((u16::try_from(n.as_u64()?).ok()?, 0)),
        serde_json::Value::String(s) => {
            let ver = s.rsplit_once('/').map_or(s.as_str(), |(_, v)| v);
            let (maj, min) = ver.split_once('.').unwrap_or((ver, "0"));
            Some((maj.parse().ok()?, min.parse().ok()?))
        }
        _ => None,
    }
}

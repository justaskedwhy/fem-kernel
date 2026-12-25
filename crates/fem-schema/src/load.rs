//! Reading and writing documents: text → generic JSON value → validated
//! against the schema → the typed struct (LLD fem-schema).

use serde_json::Value;

use crate::validate::{self, Problem};
use crate::version::parse_version;
use crate::{Schema, SchemaError, SchemaId};

/// Reads a JSON document (a message, run.json, a JSON manifest).
pub fn from_json<T: Schema>(text: &str) -> Result<T, SchemaError> {
    let value: Value = serde_json::from_str(text).map_err(|e| SchemaError::Syntax {
        line: e.line(),
        col: e.column(),
        message: e.to_string(),
    })?;
    from_value(value)
}

/// Reads a TOML document (a problem file, a manifest, modules.lock).
pub fn from_toml<T: Schema>(text: &str) -> Result<T, SchemaError> {
    from_value(toml_to_json(text)?)
}

/// Writes a document as compact JSON.
pub fn to_json<T: Schema>(value: &T) -> String {
    serde_json::to_string(value).expect("generated types always serialize")
}

/// Validates an already parsed value and converts it to the typed struct.
pub fn from_value<T: Schema>(value: Value) -> Result<T, SchemaError> {
    check_version::<T>(&value)?;
    let problems = validate::problems::<T>(&value);
    if !problems.is_empty() {
        return Err(SchemaError::Invalid {
            schema: T::ID,
            problems,
        });
    }
    serde_json::from_value(value).map_err(|e| SchemaError::Invalid {
        schema: T::ID,
        problems: vec![Problem::invalid(String::new(), e.to_string())],
    })
}

/// TOML text to a JSON value. Syntax errors carry line and column.
pub(crate) fn toml_to_json(text: &str) -> Result<Value, SchemaError> {
    let table: toml::Table = toml::from_str(text).map_err(|e| {
        let (line, col) = e.span().map_or((0, 0), |s| line_col(text, s.start));
        SchemaError::Syntax {
            line,
            col,
            message: e.message().to_string(),
        }
    })?;
    Ok(toml_value_to_json(toml::Value::Table(table)))
}

fn toml_value_to_json(v: toml::Value) -> Value {
    match v {
        toml::Value::String(s) => Value::String(s),
        toml::Value::Integer(i) => Value::from(i),
        toml::Value::Float(f) => serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number),
        toml::Value::Boolean(b) => Value::Bool(b),
        // Dates have no place in our schemas; keep them as text so the
        // validator can say "expected a number" instead of failing here.
        toml::Value::Datetime(d) => Value::String(d.to_string()),
        toml::Value::Array(a) => Value::Array(a.into_iter().map(toml_value_to_json).collect()),
        toml::Value::Table(t) => Value::Object(
            t.into_iter()
                .map(|(k, v)| (k, toml_value_to_json(v)))
                .collect(),
        ),
    }
}

/// 1-based line and column of a byte offset. The TOML parser can name a byte
/// inside a character; that is the place of the character.
pub(crate) fn line_col(text: &str, offset: usize) -> (usize, usize) {
    let mut end = offset.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let before = &text[..end];
    let line = before.matches('\n').count() + 1;
    let col = before.rsplit('\n').next().map_or(0, |l| l.chars().count()) + 1;
    (line, col)
}

fn check_version<T: Schema>(value: &Value) -> Result<(), SchemaError> {
    let Some(key) = T::VERSION_KEY else {
        return Ok(());
    };
    let Some(found) = value.get(key) else {
        return Ok(());
    }; // a missing key is a schema problem
    let Some((major, minor)) = parse_version(found) else {
        return Ok(());
    };
    // Readers exist for the current and the previous major (HLD).
    let ours = T::ID.major;
    if major > ours || major + 1 < ours {
        return Err(SchemaError::UnsupportedVersion {
            schema: T::ID,
            found: format!("{major}.{minor}"),
            supported: format!("{}.x, {}.x", ours.saturating_sub(1).max(1), ours),
        });
    }
    Ok(())
}

/// The id a document claims, for messages that negotiate.
pub fn claimed_version<T: Schema>(value: &Value) -> Option<SchemaId> {
    let (major, minor) = parse_version(value.get(T::VERSION_KEY?)?)?;
    Some(SchemaId {
        name: T::ID.name,
        major,
        minor,
    })
}

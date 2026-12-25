//! What modules could fill an empty place in a problem file, and what to
//! write there: the same words for `fem check` and `fem keys` (D-154).

use fem_schema::check_value;
use serde_json::{Map, Value, json};

use crate::ModuleRecord;

/// `s`, or what its `$ref` in `root` names; a description next to the
/// `$ref` wins.
pub fn follow<'a>(s: &'a Value, root: &'a Value) -> &'a Value {
    let to = s["$ref"].as_str().and_then(|r| r.strip_prefix('#'));
    to.and_then(|p| root.pointer(p)).unwrap_or(s)
}

/// A JSON value as it stands in a problem file.
pub fn toml_text(v: &Value) -> String {
    let key = |k: &str| {
        let bare = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-');
        match !k.is_empty() && k.chars().all(bare) {
            true => k.to_string(),
            false => Value::from(k).to_string(),
        }
    };
    match v {
        Value::Array(l) => {
            let all: Vec<String> = l.iter().map(toml_text).collect();
            format!("[{}]", all.join(", "))
        }
        Value::Object(m) if m.is_empty() => "{}".into(),
        Value::Object(m) => {
            let all = m
                .iter()
                .map(|(k, v)| format!("{} = {}", key(k), toml_text(v)));
            format!("{{ {} }}", all.collect::<Vec<_>>().join(", "))
        }
        v => v.to_string(),
    }
}

/// A value that the schema takes, for the keys an example cannot leave out.
pub fn some_value(s: &Value, root: &Value) -> Value {
    let to = follow(s, root);
    if let Some(e) = to["enum"].as_array() {
        return e.first().cloned().unwrap_or_default();
    }
    if let Some(d) = to.get("default") {
        return d.clone();
    }
    for k in ["oneOf", "anyOf"] {
        if let Some(x) = to[k].as_array().and_then(|l| l.first()) {
            return some_value(x, root);
        }
    }
    match to["type"].as_str() {
        Some("integer" | "number") => to.get("minimum").cloned().unwrap_or(json!(1)),
        Some("boolean") => json!(true),
        Some("array") => {
            let n = to["minItems"].as_u64().unwrap_or(1).max(1);
            json!(vec![some_value(&to["items"], root); n as usize])
        }
        Some("object") => Value::Object(needed(to, root)),
        _ => json!("..."),
    }
}

/// The required keys of a table, filled in.
pub fn needed(table: &Value, root: &Value) -> Map<String, Value> {
    let l = table["required"].as_array().into_iter().flatten();
    l.filter_map(Value::as_str)
        .map(|k| (k.into(), some_value(&table["properties"][k], root)))
        .collect()
}

/// As in `use`: the id and the major version.
pub fn module_ref(m: &ModuleRecord) -> String {
    format!("{}@^{}", m.id, m.version.major)
}

/// One sentence of what a module does.
pub fn summary(m: &ModuleRecord) -> String {
    let d = m.manifest.module.description.as_deref().unwrap_or_default();
    let first = d.split(". ").next().unwrap_or(d).trim_end_matches('.');
    first.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// How many choices of a module to name.
const CHOICES: usize = 2;

/// The keys of `given` when a module with this schema takes all of them as
/// they are; what is missing does not count. `None`: it does not fit, or
/// there is nothing to compare.
pub fn fits<'a>(schema: &Map<String, Value>, given: &'a Value) -> Option<Vec<&'a str>> {
    let given_keys = given.as_object().filter(|m| !m.is_empty())?;
    if schema.is_empty() {
        return None;
    }
    let mut schema = schema.clone();
    schema.remove("required");
    let problems = check_value(&Value::Object(schema), given, "").ok()?;
    let keys = given_keys.keys().map(String::as_str);
    problems.is_empty().then(|| keys.collect())
}

/// The main choices a module gives, as `cell: tri | quad | tet | hex`: keys
/// with a few values to choose from, the needed ones first.
pub fn choices(schema: &Map<String, Value>) -> Vec<String> {
    let root = json!(schema);
    let required = |k: &str| {
        let l = root["required"].as_array();
        l.is_some_and(|l| l.iter().any(|x| x == k))
    };
    let mut all: Vec<(&String, String)> = Vec::new();
    for (k, s) in root["properties"].as_object().into_iter().flatten() {
        let Some(e) = follow(s, &root)["enum"].as_array() else {
            continue;
        };
        let words: Vec<&str> = e.iter().filter_map(Value::as_str).collect();
        if words.len() > 1 {
            all.push((k, words.join(" | ")));
        }
    }
    all.sort_by_key(|(k, _)| !required(k));
    let all = all.into_iter().take(CHOICES);
    all.map(|(k, l)| format!("{k}: {l}")).collect()
}

/// The table to paste for a slot: `use`, and the params the module cannot do
/// without.
pub fn paste(header: &str, m: &ModuleRecord) -> String {
    let schema = json!(m.manifest.parameters);
    let needed = needed(&schema, &schema);
    let mut out = format!("{header}\nuse = \"{}\"", module_ref(m));
    if !needed.is_empty() {
        let inline = needed
            .iter()
            .map(|(k, v)| format!("{k} = {}", toml_text(v)));
        let inline: Vec<String> = inline.collect();
        out += &format!(
            "\nparams = {{ {} }}   # TODO: values of your own",
            inline.join(", ")
        );
    }
    out
}

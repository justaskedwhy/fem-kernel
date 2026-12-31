//! Runs the JSON Schema validator and collects every problem at once.

use crate::generated::problem::BcOn;
use jsonschema::ValidationError;
use jsonschema::error::ValidationErrorKind as Kind;
use serde_json::Value;

use crate::words::{self, follow};
use crate::{Schema, Strictness};
use fem_ids::{ErrorCode, codes, warnings as codes_w};

/// One problem found in a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    /// `schema.unknown_key` or `schema.invalid`.
    pub code: ErrorCode,
    /// Where, as a dotted path with indices: `ports.inputs[2].unit`. Empty
    /// for the document itself.
    pub path: String,
    /// What is wrong.
    pub message: String,
    /// "did you mean `units_check`?" for a close unknown key.
    pub suggestion: Option<String>,
    /// Other help, e.g. the keys allowed at this place.
    pub help: Option<String>,
    /// For an unknown key: the key itself (its location is the key, not the value).
    pub key: Option<String>,
}

impl BcOn {
    /// The tags, by name or number.
    pub fn tags(&self) -> Vec<String> {
        match self {
            BcOn::String(s) => vec![s.clone()],
            BcOn::Integer(n) => vec![n.to_string()],
            BcOn::Array(all) => all.iter().map(ToString::to_string).collect(),
        }
    }
}

impl Problem {
    pub(crate) fn invalid(path: String, message: String) -> Problem {
        Problem {
            code: codes::SCHEMA_INVALID,
            path,
            message,
            suggestion: None,
            help: None,
            key: None,
        }
    }
}

pub(crate) fn problems<T: Schema>(value: &Value) -> Vec<Problem> {
    collect(T::validator(), T::schema_value(), value, T::STRICTNESS)
}

/// Checks `value` against a JSON Schema known only at run time: the
/// `[parameters]` and `[geometry]` of a module's manifest. `at` is the path
/// of `value` in the file it comes from. A schema that lists `properties` and
/// does not mention `additionalProperties` takes no other keys, so that a
/// typing mistake is found. `Err`: the schema itself is wrong.
pub fn check_value(schema: &Value, value: &Value, at: &str) -> Result<Vec<Problem>, String> {
    let mut schema = schema.clone();
    if let Some(m) = schema.as_object_mut() {
        if m.contains_key("properties") && !m.contains_key("additionalProperties") {
            m.insert("additionalProperties".into(), Value::Bool(false));
        }
    }
    let v = jsonschema::validator_for(&schema).map_err(|e| e.to_string())?;
    let mut list = collect(&v, &schema, value, Strictness::Strict);
    for p in &mut list {
        if at.is_empty() {
            continue;
        }
        p.path = match p.path.as_str() {
            "" => at.to_string(),
            rest => format!("{at}.{rest}"),
        };
        p.message = p.message.replace("in the document", &format!("in [{at}]"));
    }
    Ok(list)
}

/// What to say about a document that is right: keys that are on their way out
/// (`deprecated` in the schema, with what to use instead in `x-use`), and a
/// document written for a newer minor version than this reader knows (D-070).
pub fn usage<T: Schema>(value: &Value) -> Vec<Problem> {
    let mut out = newer_minor::<T>(value).into_iter().collect();
    let root = T::schema_value();
    old_keys(root, root, value, "", &mut out);
    out
}

/// The same for a value of the part `at` of a schema (`/$defs/Name`).
pub fn deprecated_in(root: &Value, at: &str, value: &Value) -> Vec<Problem> {
    let mut out = Vec::new();
    if let Some(s) = root.pointer(at) {
        old_keys(root, s, value, "", &mut out);
    }
    out
}

fn newer_minor<T: Schema>(value: &Value) -> Option<Problem> {
    let key = T::VERSION_KEY?;
    let claimed = crate::claimed_version::<T>(value)?;
    if claimed.major != T::ID.major || claimed.minor <= T::ID.minor {
        return None;
    }
    Some(Problem {
        code: codes_w::SCHEMA_NEWER_MINOR,
        path: key.to_string(),
        message: format!(
            "written for {claimed}, this kernel knows {}; what the newer version adds is not there",
            T::ID
        ),
        suggestion: None,
        help: Some("nothing to do if there is no other error; else upgrade the kernel".into()),
        key: None,
    })
}

fn old_keys(root: &Value, schema: &Value, value: &Value, at: &str, out: &mut Vec<Problem>) {
    let to = schema.get("$ref").and_then(Value::as_str);
    let to = to.and_then(|r| r.strip_prefix('#'));
    if let Some(s) = to.and_then(|p| root.pointer(p)) {
        old_keys(root, s, value, at, out);
    }
    for k in ["oneOf", "anyOf", "allOf"] {
        for s in schema
            .get(k)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            old_keys(root, s, value, at, out);
        }
    }
    match value {
        Value::Object(m) => {
            for (k, v) in m {
                let path = match at {
                    "" => k.clone(),
                    at => format!("{at}.{k}"),
                };
                let own = schema.get("properties").and_then(|p| p.get(k));
                let Some(s) = own.or_else(|| schema.get("additionalProperties")) else {
                    continue;
                };
                let old = s.get("deprecated").and_then(Value::as_bool) == Some(true);
                if old && !out.iter().any(|p| p.path == path) {
                    let new = s.get("x-use").and_then(Value::as_str);
                    out.push(Problem {
                        code: codes_w::SCHEMA_DEPRECATED,
                        message: format!("`{path}` is deprecated; it still works"),
                        path: path.clone(),
                        suggestion: None,
                        help: new.map(|n| format!("use `{n}`")),
                        key: Some(k.clone()),
                    });
                }
                old_keys(root, s, v, &path, out);
            }
        }
        Value::Array(l) => {
            if let Some(s) = schema.get("items") {
                for (k, v) in l.iter().enumerate() {
                    old_keys(root, s, v, &format!("{at}[{k}]"), out);
                }
            }
        }
        _ => {}
    }
}

fn collect(
    validator: &jsonschema::Validator,
    schema: &Value,
    value: &Value,
    strictness: Strictness,
) -> Vec<Problem> {
    let mut all = Collector {
        schema,
        value,
        strictness,
        out: Vec::new(),
        absent: Vec::new(),
        meant: Vec::new(),
    };
    for err in validator.iter_errors(value) {
        all.add(&err);
    }
    all.finish()
}

/// The problems of one document.
struct Collector<'a> {
    schema: &'a Value,
    value: &'a Value,
    strictness: Strictness,
    out: Vec<Problem>,
    /// Keys that are not there: the place in `out`, the table and the key.
    absent: Vec<(usize, (String, String))>,
    /// Keys that look like a slip for another.
    meant: Vec<(String, String)>,
}

impl Collector<'_> {
    fn finish(mut self) -> Vec<Problem> {
        // A misspelled key is one mistake, not also a missing one.
        for (at, key) in self.absent.iter().rev() {
            if self.meant.contains(key) {
                self.out.remove(*at);
            }
        }
        // One report per place and message, in document order of discovery.
        let mut seen = std::collections::HashSet::new();
        self.out
            .retain(|p| seen.insert((p.path.clone(), p.message.clone())));
        self.out
    }

    fn add(&mut self, err: &ValidationError<'_>) {
        let schema = self.schema;
        let segments: Vec<String> = err.instance_path().iter().map(|s| s.to_string()).collect();
        let path = dotted(self.value, &segments);
        // The schema that has the keyword that failed.
        let at = err.schema_path().as_str();
        let at = at.rsplit_once('/').map_or("", |(p, _)| p);
        let own = schema.pointer(at).unwrap_or(&Value::Null);
        let given = err.instance().as_ref();
        let place = place(self.value, &path);
        let mut p = match err.kind() {
            Kind::AdditionalProperties { unexpected } => {
                if self.strictness == Strictness::Lenient {
                    return;
                }
                let allowed = keys_of(own);
                for key in unexpected {
                    let key_path = match path.as_str() {
                        "" => key.clone(),
                        path => format!("{path}.{key}"),
                    };
                    let near = suggest(key, &allowed);
                    self.meant.extend(near.clone().map(|n| (path.clone(), n)));
                    self.out.push(Problem {
                        code: codes::SCHEMA_UNKNOWN_KEY,
                        path: key_path,
                        message: format!("unknown key `{key}` in {place}"),
                        suggestion: near.map(|s| format!("did you mean `{s}`?")),
                        // `x-not` in a schema: what to do instead of a key
                        // that people expect there.
                        help: match own["x-not"][key].as_str() {
                            Some(instead) => Some(instead.to_string()),
                            None if allowed.is_empty() => None,
                            None => Some(format!("keys allowed here: {}", closest(key, &allowed))),
                        },
                        key: Some(key.clone()),
                    });
                }
                return;
            }
            Kind::Enum { options } => {
                let names = options.as_array().into_iter().flatten();
                let names: Vec<String> = names
                    .map(|v| v.as_str().map_or(v.to_string(), str::to_string))
                    .collect();
                let mut p = Problem::invalid(path, format!("{given} is not a value of this key"));
                let near = given.as_str().and_then(|g| suggest(g, &names));
                p.suggestion = near.map(|s| format!("did you mean \"{s}\"?"));
                let given = given.as_str().unwrap_or_default();
                let other = own["x-other"].as_str();
                let other = other.map(|o| format!("; {o}")).unwrap_or_default();
                // `x-renamed`: old value = the value it has now.
                if let Some(now) = own["x-renamed"][given].as_str() {
                    p.suggestion = Some(format!("\"{given}\" is called \"{now}\" now"));
                }
                p.help = Some(format!("one of {}{other}", closest(given, &names)));
                self.out.push(p);
                return;
            }
            Kind::Required { property } => {
                let key = property.as_str().unwrap_or_default().to_string();
                self.absent
                    .push((self.out.len(), (path.clone(), key.clone())));
                let what = &own["properties"][&key];
                let mut p =
                    Problem::invalid(path.clone(), format!("`{key}` is missing in {place}"));
                p.help = Some(match key.as_str() {
                    "use" => help_use(&path),
                    _ => match description(what, schema) {
                        Some(d) => format!("`{key}`: {d}"),
                        None => format!("add `{key}`: {}", words::expected(what, schema)),
                    },
                });
                self.out.push(p);
                return;
            }
            Kind::OneOfNotValid { context } | Kind::AnyOf { context } => {
                if let Some(meant) = branch(err, context, schema) {
                    meant.iter().for_each(|e| self.add(e));
                    return;
                }
                wrong_kind(path, given, own, schema)
            }
            Kind::Type { .. } => wrong_kind(path, given, own, schema),
            Kind::Pattern { .. } => {
                let mut p = Problem::invalid(path, format!("{given} is not a value of this key"));
                let to = json_ref("ModuleRef");
                let module = follow(&to, schema);
                if own["pattern"] == module["pattern"] && !own["pattern"].is_null() {
                    let text = given.as_str().unwrap_or_default();
                    p.message = format!("{given} does not name a module and its version");
                    p.help = Some(format!(
                        "write \"<publisher>.<name>@<version>\", such as \"{}\"; `fem modules list` shows what is installed",
                        match text.contains('.') && !text.contains('@') {
                            true => format!("{text}@^1"),
                            false => "fem.ref.direct@^1".into(),
                        }
                    ));
                    self.out.push(p);
                    return;
                }
                p
            }
            Kind::Minimum { limit } => {
                Problem::invalid(path, format!("{given} is too small; the least is {limit}"))
            }
            Kind::ExclusiveMinimum { limit } => Problem::invalid(
                path,
                format!("{given} is too small; it must be above {limit}"),
            ),
            Kind::Maximum { limit } => {
                Problem::invalid(path, format!("{given} is too large; the most is {limit}"))
            }
            Kind::ExclusiveMaximum { limit } => Problem::invalid(
                path,
                format!("{given} is too large; it must be below {limit}"),
            ),
            Kind::MinItems { .. } | Kind::MaxItems { .. } => {
                let n = given.as_array().map_or(0, Vec::len);
                let entries = if n == 1 { "entry" } else { "entries" };
                let want = words::expected(own, schema);
                Problem::invalid(path, format!("a list with {n} {entries}; expected {want}"))
            }
            _ => Problem::invalid(path, err.to_string()),
        };
        p.help = p.help.or_else(|| {
            // One of several forms of a value is described where they are
            // listed.
            let forms = at.rsplit_once('/').map_or("", |(p, _)| p);
            let forms = ["/oneOf", "/anyOf"]
                .iter()
                .find_map(|k| forms.strip_suffix(k))
                .and_then(|p| schema.pointer(p));
            let d = description(own, schema).or_else(|| description(forms?, schema))?;
            let key = p.path.rsplit('.').next().filter(|k| !k.is_empty())?;
            Some(format!("`{key}`: {d}"))
        });
        self.out.push(p);
    }
}

fn json_ref(name: &str) -> Value {
    serde_json::json!({"$ref": format!("#/$defs/{name}")})
}

/// The description of `s` for a help line.
fn description(s: &Value, root: &Value) -> Option<String> {
    let own = s["description"].as_str();
    let text = own.or_else(|| follow(s, root)["description"].as_str())?;
    Some(words::without_ids(text)).filter(|t| !t.is_empty())
}

/// `[mesher]`, `[[bc]]` for the entry of a list of tables, `the document`.
fn place(root: &Value, path: &str) -> String {
    match path.strip_suffix(']').and_then(|p| p.rsplit_once('[')) {
        _ if path.is_empty() => "the document".into(),
        Some((list, _)) if !list.contains(['.', '[']) && root[list].is_array() => {
            format!("[[{list}]]")
        }
        _ => format!("[{path}]"),
    }
}

/// How to choose the module of a slot that names none.
fn help_use(path: &str) -> String {
    let (ty, id) = match path.split(['.', '[']).next().unwrap_or_default() {
        "linalg" => ("linalg", "fem.ref.direct"),
        "mesher" => ("mesher", "fem.ref.box_mesher"),
        "time_integrator" => ("time_integrator", "fem.ref.bdf"),
        "postprocessor" => ("postprocessor", "fem.ref.probe"),
        "writer" => ("writer", "fem.ref.vtkhdf"),
        _ => {
            return "add the module, such as use = \"mylab.thing@^1\"; `fem modules list` shows what is installed".into();
        }
    };
    format!(
        "add the module, such as use = \"{id}@^1\"; `fem modules list --type {ty}` shows what is installed"
    )
}

/// A value of another kind than `own` asks for.
fn wrong_kind(path: String, given: &Value, own: &Value, root: &Value) -> Problem {
    let to = follow(own, root);
    let is = |t: &str| to["type"] == t;
    let mut p = Problem::invalid(
        path.clone(),
        format!(
            "expected {}, found {}",
            words::expected(own, root),
            words::found(given)
        ),
    );
    let tables = is("array") && follow(&to["items"], root)["type"] == "object";
    if tables && given.is_object() {
        p.message = format!("[{path}] is a list of tables");
        p.suggestion = Some(format!("write `[[{path}]]`, once for each of them"));
        return p;
    }
    let of_tables = |l: &Vec<Value>| !l.is_empty() && l.iter().all(Value::is_object);
    if is("object") && given.as_array().is_some_and(of_tables) {
        p.message = format!("[{path}] is one table, not a list of them");
        p.suggestion = Some(format!("write `[{path}]`, once"));
        return p;
    }
    // `degree = "2"` and `use = 3`.
    let takes = |t: &str| {
        let any = |k: &str| to[k].as_array().into_iter().flatten();
        let kind = |s: &Value| s["type"] == t || t == "number" && s["type"] == "integer";
        kind(to)
            || any("oneOf")
                .chain(any("anyOf"))
                .any(|s| kind(follow(s, root)))
    };
    if let Some(text) = given.as_str() {
        let number = text.trim().parse::<f64>().is_ok() && takes("number");
        let word = matches!(text, "true" | "false") && takes("boolean");
        if number || word {
            p.suggestion = Some(format!("write it without quotes: {}", text.trim()));
        }
    } else if (given.is_number() || given.is_boolean()) && takes("string") {
        p.suggestion = Some(format!("write it in quotes: \"{given}\""));
    }
    p
}

/// What is wrong with the choice that a value is meant to be: the only one
/// of its kind, the one with a key like the one that is there, or the one
/// that it is closest to. `None`: that cannot be said.
fn branch<'e>(
    err: &ValidationError<'_>,
    context: &'e [Vec<ValidationError<'static>>],
    schema: &Value,
) -> Option<&'e [ValidationError<'static>]> {
    let here = err.instance_path().as_str();
    let other_kind = |e: &ValidationError<'_>| {
        matches!(e.kind(), Kind::Type { .. } | Kind::Constant { .. })
            && e.instance_path().as_str() == here
    };
    let mut left: Vec<&Vec<ValidationError<'static>>> = context
        .iter()
        .filter(|l| !l.is_empty() && !l.iter().any(other_kind))
        .collect();
    if left.len() > 1 {
        let slip = |l: &&Vec<ValidationError<'static>>| {
            l.iter().any(|e| match e.kind() {
                Kind::AdditionalProperties { unexpected } => {
                    let at = e.schema_path().as_str().rsplit_once('/');
                    let own = at.and_then(|(p, _)| schema.pointer(p));
                    let allowed = own.map(keys_of).unwrap_or_default();
                    unexpected.iter().any(|k| suggest(k, &allowed).is_some())
                }
                _ => false,
            })
        };
        let slips: Vec<_> = left.iter().copied().filter(|l| slip(l)).collect();
        if slips.len() == 1 {
            left = slips;
        } else {
            let least = left.iter().map(|l| l.len()).min()?;
            left.retain(|l| l.len() == least);
        }
    }
    match left[..] {
        [one] => Some(one),
        _ => None,
    }
}

/// Turns JSON-pointer segments into `a.b[2].c`, using the instance to tell
/// array indices from keys.
fn dotted(root: &Value, segments: &[String]) -> String {
    let mut out = String::new();
    let mut cur = Some(root);
    for seg in segments {
        match cur {
            Some(Value::Array(items)) => {
                out.push_str(&format!("[{seg}]"));
                cur = seg.parse::<usize>().ok().and_then(|i| items.get(i));
            }
            other => {
                if !out.is_empty() {
                    out.push('.');
                }
                match seg.contains(['.', '[', ' ']) {
                    true => out.push_str(&format!("\"{seg}\"")),
                    false => out.push_str(seg),
                }
                cur = other.and_then(|v| v.get(seg));
            }
        }
    }
    out
}

/// The names of the keys that a schema lists.
fn keys_of(schema: &Value) -> Vec<String> {
    let keys = schema["properties"].as_object();
    let mut keys: Vec<String> = keys
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    keys.sort();
    keys
}

/// The closest allowed name within edit distance 2, or 1 for names of up to
/// three letters unless they only have the same letters; if any. Of two
/// that are as close, the one with the same end (`cels`: `cells`, not `cell`).
pub fn suggest(key: &str, allowed: &[String]) -> Option<String> {
    let letters = |s: &str| {
        let mut l: Vec<char> = s.to_lowercase().chars().collect();
        l.sort_unstable();
        l
    };
    let near = |d: usize, a: &str| d <= 1 || (d == 2 && a.len() > 3) || letters(a) == letters(key);
    // `cell_count` for `cells`: one word of it, but for an ending.
    let word = || {
        let words: Vec<&str> = key.split(['_', '-']).filter(|w| w.len() > 3).collect();
        let several = key.contains(['_', '-']);
        let one = |a: &&String| {
            several && (words.iter()).any(|w| a.trim_end_matches('s') == w.trim_end_matches('s'))
        };
        // The plural first: such a name counts something.
        let mut all: Vec<&String> = allowed.iter().filter(one).collect();
        all.sort_by_key(|a| !a.ends_with('s'));
        all.first().map(|a| a.to_string())
    };
    allowed
        .iter()
        .map(|a| (edit_distance(key, a), a))
        .filter(|(d, a)| near(*d, a))
        .min_by_key(|(d, a)| (*d, a.chars().last() != key.chars().last(), (*a).clone()))
        .map(|(_, a)| a.clone())
        .or_else(word)
}

/// The names for a help line: all of a short list, the three closest to
/// `key` of a long one, with the number of the others.
pub fn closest(key: &str, all: &[String]) -> String {
    if all.len() <= 8 {
        return all.join(", ");
    }
    let mut by: Vec<&String> = all.iter().collect();
    by.sort_by_key(|a| (edit_distance(key, a), (*a).clone()));
    let first = [by[0].as_str(), by[1], by[2]].join(", ");
    format!("{first}{}{} more", AND, all.len() - 3)
}

/// Stands before the number of names that [`closest`] left out.
const AND: &str = " and ";

/// True if a help line ends in a list that [`closest`] cut.
pub fn is_cut(help: &str) -> bool {
    let n = help.strip_suffix(" more").and_then(|h| h.rsplit_once(AND));
    n.is_some_and(|(_, n)| n.parse::<usize>().is_ok())
}

/// Levenshtein distance over characters.
pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut row = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != cb);
            row.push(sub.min(prev[j + 1] + 1).min(row[j] + 1));
        }
        prev = row;
    }
    prev[b.len()]
}

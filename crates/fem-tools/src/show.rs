//! What there is to write in a problem file: `fem modules show`, `fem keys`
//! and the schema of a project, all read from the schemas and manifests that
//! `fem check` uses.

use std::fmt::Write as _;

use fem_host::ModuleRecord;
use fem_ids::{ModuleId, codes};
use fem_schema::generated::hook::HookKind;
use fem_schema::generated::problem::ProblemFile;
use fem_schema::{ErrorObject, Schema, suggest};
use serde_json::{Map, Value, json};

use crate::tools::{ModulesScope, Res};

/// The problem file's schema.
fn problem_schema() -> Value {
    serde_json::from_str(ProblemFile::SOURCE).expect("the problem schema is JSON")
}

/// `s`, or what its `$ref` in `root` names; a description next to the
/// `$ref` wins.
fn follow<'a>(s: &'a Value, root: &'a Value) -> &'a Value {
    let to = s["$ref"].as_str().and_then(|r| r.strip_prefix('#'));
    to.and_then(|p| root.pointer(p)).unwrap_or(s)
}

fn description(s: &Value, root: &Value) -> String {
    let own = s["description"].as_str();
    let text = own.or_else(|| follow(s, root)["description"].as_str());
    without_ids(text.unwrap_or_default())
}

/// A text of a schema without the numbers of the decisions behind it, such
/// as `(D-091)`.
fn without_ids(text: &str) -> String {
    let id = |w: &&str| {
        let n = w.trim().split_once('-');
        n.is_some_and(|(a, n)| {
            a.len() == 1 && !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit())
        })
    };
    let mut out = String::new();
    let mut rest = text;
    while let Some(i) = rest.find(" (") {
        let end = rest[i..].find(')').map_or(rest.len(), |e| i + e + 1);
        let inside = rest[i + 2..end].trim_end_matches(')');
        let all: Vec<&str> = inside.split(", ").collect();
        let kept: Vec<&str> = all.iter().copied().filter(|w| !id(w)).collect();
        out.push_str(&rest[..i]);
        if kept.len() == all.len() {
            out.push_str(&rest[i..end]);
        } else if !kept.is_empty() {
            let _ = write!(out, " ({})", kept.join(", "));
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    match out.split_once("; ") {
        Some((first, after)) if id(&first) => after.into(),
        _ => out,
    }
}

/// The type of a key in a few words: `square | cube`, `integer 1..2`,
/// `list of number`, `quantity`.
fn type_text(s: &Value, root: &Value) -> String {
    if let Some(r) = s["$ref"].as_str() {
        let to = follow(s, root);
        // Texts and choices with a name of their own go by it.
        if to["type"] != "object" && to["enum"].is_null() {
            let name = r.rsplit('/').next().unwrap_or_default();
            return match name {
                "ModuleRef" => "module".into(),
                n => n.to_lowercase(),
            };
        }
        return type_text(to, root);
    }
    if let Some(e) = s["enum"].as_array() {
        let one = |v: &Value| v.as_str().map_or_else(|| v.to_string(), String::from);
        return e.iter().map(one).collect::<Vec<_>>().join(" | ");
    }
    if !s["const"].is_null() {
        return s["const"].to_string();
    }
    for k in ["oneOf", "anyOf"] {
        if let Some(l) = s[k].as_array() {
            let mut all: Vec<String> = l.iter().map(|x| type_text(x, root)).collect();
            all.dedup();
            return all.join(" or ");
        }
    }
    match &s["type"] {
        Value::Array(l) => {
            let all: Vec<&str> = l.iter().filter_map(Value::as_str).collect();
            all.join(" or ")
        }
        Value::String(t) => match t.as_str() {
            "integer" | "number" => t.clone() + &range(s),
            "array" if s["items"].is_object() => {
                format!("list of {}", type_text(&s["items"], root))
            }
            "array" => "list".into(),
            "object" => "table".into(),
            t => t.into(),
        },
        _ => "any".into(),
    }
}

/// ` 1..2`, ` > 0`, ` >= 1`.
fn range(s: &Value) -> String {
    let get = |k: &str| s[k].as_number().map(|n| n.to_string());
    let low = get("minimum").map(|n| (">=", n));
    let low = low.or_else(|| get("exclusiveMinimum").map(|n| (">", n)));
    let high = get("maximum").map(|n| ("<=", n));
    let high = high.or_else(|| get("exclusiveMaximum").map(|n| ("<", n)));
    match (low, high) {
        (Some((">=", a)), Some(("<=", b))) => format!(" {a}..{b}"),
        (Some((o, a)), Some((p, b))) => format!(" {o} {a}, {p} {b}"),
        (Some((o, a)), None) | (None, Some((o, a))) => format!(" {o} {a}"),
        (None, None) => String::new(),
    }
}

/// `text` in lines of at most `width` letters.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for w in text.split_whitespace() {
        match out.last_mut() {
            Some(l) if l.chars().count() + w.chars().count() < width => {
                l.push(' ');
                l.push_str(w);
            }
            _ => out.push(w.into()),
        }
    }
    out
}

/// One line per key of a table: type, default and what it is; long texts go
/// on below.
fn keys_text(table: &Value, root: &Value, indent: &str) -> String {
    let required = |k: &str| {
        let l = table["required"].as_array();
        l.is_some_and(|l| l.iter().any(|x| x == k))
    };
    let mut rows: Vec<[String; 4]> = table["properties"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(k, s)| {
            let mut text = description(s, root);
            if required(k) {
                text = format!("(required) {text}").trim_end().into();
            }
            let default = s.get("default").map(toml_text).unwrap_or_default();
            [k.clone(), type_text(s, root), default, text]
        })
        .collect();
    // Keys with names of one's own, next to fixed ones.
    let free = &table["additionalProperties"];
    if !rows.is_empty() && free.is_object() {
        let (ty, text) = (type_text(free, root), description(free, root));
        rows.push(["<name>".into(), ty, String::new(), text]);
    }
    if rows.is_empty() {
        return String::new();
    }
    let with_defaults = rows.iter().any(|r| !r[2].is_empty());
    rows.insert(0, ["key", "value", "default", ""].map(String::from));
    // A cell that is much longer than the others does not count.
    let wide = |i: usize, most: usize| {
        let all = rows.iter().map(|r| r[i].chars().count());
        all.filter(|n| *n <= most).max().unwrap_or(0)
    };
    let (a, b, c) = (wide(0, 24), wide(1, 26), wide(2, 16));
    let mut out = String::new();
    for [k, t, d, text] in &rows {
        let mut lines = wrap(text, 72).into_iter();
        let mut head = format!("{indent}{k:<a$}  {t:<b$}");
        let mut width = indent.len() + a + b + 2;
        if with_defaults {
            head += &format!("  {d:<c$}");
            width += c + 2;
        }
        let gap = " ".repeat(width + 2);
        // A long type or default has a line of its own.
        let first = match head.chars().count() > width {
            true => String::new(),
            false => lines.next().unwrap_or_default(),
        };
        out += format!("{head}  {first}").trim_end();
        out.push('\n');
        for l in lines {
            let _ = writeln!(out, "{gap}{l}");
        }
    }
    out
}

/// A JSON value as it stands in a problem file.
fn toml_text(v: &Value) -> String {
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
fn some_value(s: &Value, root: &Value) -> Value {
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
fn needed(table: &Value, root: &Value) -> Map<String, Value> {
    let l = table["required"].as_array().into_iter().flatten();
    l.filter_map(Value::as_str)
        .map(|k| (k.into(), some_value(&table["properties"][k], root)))
        .collect()
}

fn module_ref(m: &ModuleRecord) -> String {
    format!("{}@^{}", m.id, m.version.major)
}

fn solves_eigen(m: &ModuleRecord) -> bool {
    let ops = m.capability("ops").and_then(Value::as_array);
    ops.is_some_and(|o| o.iter().any(|x| x == "eigen"))
}

/// The header of the table the module goes into, and the keys next to
/// `use`; for the parts of a function space, the key of `space`.
fn place(m: &ModuleRecord) -> (String, &'static str) {
    let ty = m.module_type();
    match ty.as_str() {
        "element" | "quadrature" | "function_space" => ("[fields.u]".into(), ""),
        "formulation" => ("[equations]".into(), ""),
        "bc" => ("[[bc]]".into(), "field = \"u\"\non = \"left\"\n"),
        "linalg" if solves_eigen(m) => ("[linalg.eigen]".into(), ""),
        "linalg" => ("[linalg.default]".into(), ""),
        "mesh_transform" | "form_transform" | "postprocessor" | "writer" => {
            (format!("[[{ty}]]"), "")
        }
        "provider" => match m.manifest.provides.iter().flat_map(|p| &p.hook).next() {
            Some(h) => (format!("[hooks.{}]", h.name.as_str()), ""),
            None => ("[[service_provider]]".into(), ""),
        },
        _ => (format!("[{ty}]"), ""),
    }
}

/// How the module stands in a problem file, with the params of its first
/// conformance case.
fn example(m: &ModuleRecord) -> String {
    let (header, keys) = place(m);
    let ty = m.module_type();
    let reference = module_ref(m);
    if matches!(ty.as_str(), "element" | "quadrature" | "function_space") {
        return format!(
            "{header}\nspace = {{ {ty} = \"{reference}\", degree = 1 }}\nunits = \"1\"\n"
        );
    }
    let case = m.manifest.conformance.as_ref().map(|c| &c.cases);
    let case = case.and_then(|c| c.first());
    // A case of its own problem file has the tables of that file.
    let own = case.and_then(|c| c.problem.as_ref());
    let own = own.and_then(|p| std::fs::read_to_string(m.root.join(p)).ok());
    let own: Value = own
        .and_then(|t| toml::from_str(&t).ok())
        .unwrap_or_default();
    let mut params = case.map(|c| c.params.clone()).unwrap_or_default();
    let schema = json!(m.manifest.parameters);
    if params.is_empty() {
        params = own[&ty]["params"].as_object().cloned().unwrap_or_default();
    }
    if params.is_empty() {
        params = needed(&schema, &schema);
    }
    let mut out = String::new();
    if ty == "mesher" {
        let schema = json!(m.manifest.geometry);
        let geometry = own["geometry"].as_object().cloned();
        let geometry = geometry.unwrap_or_else(|| needed(&schema, &schema));
        if !geometry.is_empty() {
            out += "[geometry]\n";
            for (k, v) in &geometry {
                let _ = writeln!(out, "{k} = {}", toml_text(v));
            }
            out.push('\n');
        }
    }
    let _ = write!(out, "{header}\n{keys}use = \"{reference}\"\n");
    if !params.is_empty() {
        let _ = writeln!(out, "params = {}", toml_text(&json!(params)));
    }
    out
}

/// The installed module `id`; a version range after it is fine.
pub(crate) fn find(scope: &ModulesScope, id: &str) -> Res<ModuleRecord> {
    let reg = scope.registry().map_err(|mut e| e.swap_remove(0))?;
    let bare = id.split('@').next().unwrap_or(id);
    if let Some(m) = reg.get(&ModuleId::new(bare)) {
        return Ok(m.clone());
    }
    let hint = match reg.suggest(bare) {
        Some(s) => format!("did you mean {s}?"),
        None => "`fem modules list` lists the installed modules".into(),
    };
    let m = format!("module {bare} is not installed");
    Err(ErrorObject::new(codes::PLAN_MODULE_MISSING, m).with_hint(hint))
}

/// `state: Vector, mesh: Mesh`.
fn ports_list(v: &Value) -> String {
    let all = v.as_object().into_iter().flatten();
    let all = all.map(|(k, t)| format!("{k}: {}", t.as_str().unwrap_or_default()));
    match all.collect::<Vec<_>>().join(", ") {
        s if s.is_empty() => "nothing".into(),
        s => s,
    }
}

/// Inputs and outputs of the operations, from the interface of the type.
fn ports_text(ty: &str) -> String {
    let Some(i) = fem_schema::iface::descriptor(ty) else {
        return String::new();
    };
    let (i, list) = (json!(i), ports_list);
    let mut out = format!("ports ({ty}/1; `?` marks what may be left out)\n");
    for o in i["operation"].as_array().into_iter().flatten() {
        let name = o["name"].as_str().unwrap_or_default();
        let may = if o["required"] == true {
            ""
        } else {
            " (optional)"
        };
        let _ = writeln!(out, "  {name}{may}");
        let _ = writeln!(out, "    takes  {}", list(&o["inputs"]));
        let _ = writeln!(out, "    gives  {}", list(&o["outputs"]));
    }
    out
}

/// `fem modules show <id>`.
pub fn module_text(scope: &ModulesScope, id: &str) -> Res<String> {
    let m = find(scope, id)?;
    let ty = m.module_type();
    let mut out = format!("{} {}   {ty}   {}\n", m.id, m.version, m.license);
    let about = m.manifest.module.description.as_deref();
    for l in wrap(about.unwrap_or_default(), 78) {
        let _ = writeln!(out, "  {l}");
    }
    let tables = [
        ("[geometry]", json!(m.manifest.geometry)),
        ("params", json!(m.manifest.parameters)),
    ];
    for (title, schema) in &tables {
        let keys = keys_text(schema, schema, "  ");
        if !keys.is_empty() {
            let _ = write!(out, "\n{title}\n{keys}");
        } else if *title == "params" {
            let _ = write!(out, "\nparams: none\n");
        }
    }
    let operators = crate::tools::operators(&m);
    if !operators.is_empty() {
        out += "\noperators for the weak form\n";
        for o in operators {
            let _ = writeln!(out, "  {}  (class {})", o.usage, o.class);
        }
    }
    let hooks: Vec<_> = m.manifest.provides.iter().flat_map(|p| &p.hook).collect();
    if !hooks.is_empty() {
        out += "\nhooks it answers (fem keys hooks)\n";
        for h in hooks {
            let _ = writeln!(out, "  {}  (up to {} states)", h.name.as_str(), h.states);
        }
    }
    let _ = write!(out, "\nexample\n");
    for l in example(&m).lines() {
        out += format!("  {l}").trim_end();
        out.push('\n');
    }
    let ports = ports_text(&ty);
    if !ports.is_empty() {
        let _ = write!(out, "\n{ports}");
    }
    if !m.manifest.error.is_empty() {
        out += "\nerrors of its own (fem explain <code>)\n";
        for e in &m.manifest.error {
            let meaning = e.meaning.as_deref().unwrap_or_default();
            let _ = writeln!(out, "  {:<32}  {meaning}", e.code.as_str());
        }
    }
    Ok(out)
}

/// The same for scripts: the manifest, with the example.
pub fn module_json(scope: &ModulesScope, id: &str) -> Res<Value> {
    let m = find(scope, id)?;
    Ok(json!({
        "module": m.label(), "type": m.module_type(), "path": m.root,
        "example": example(&m), "manifest": m.manifest,
    }))
}

/// One table of the problem file: its name as written, and its schema.
struct Table {
    header: String,
    schema: Value,
}

/// Goes down `path` (`time`, `fields.space`, `linalg.default`). The names
/// under a table like `[fields]` are free: they may be given or left out.
fn table(root: &Value, path: &str) -> Res<Table> {
    let clean: String = path.chars().filter(|c| !"[] ".contains(*c)).collect();
    let mut at = root;
    let mut header = Vec::new();
    let mut list = false;
    for part in clean.split('.').filter(|p| !p.is_empty()) {
        loop {
            let next = follow(&at["properties"][part], root);
            if next.is_object() {
                at = next;
                header.push(part.to_string());
                if at["items"].is_object() {
                    at = follow(&at["items"], root);
                    list = true;
                }
                break;
            }
            let free = follow(&at["additionalProperties"], root);
            if !free.is_object() {
                let known = at["properties"].as_object().into_iter().flatten();
                let known: Vec<String> = known.map(|(k, _)| k.clone()).collect();
                let place = match header.join(".") {
                    p if p.is_empty() => "a problem file".into(),
                    p => format!("[{p}]"),
                };
                let hint = match suggest(part, &known) {
                    Some(s) => format!("did you mean `{s}`?"),
                    None if known.is_empty() => "it has no keys of its own".into(),
                    None => format!("the keys are {}", known.join(", ")),
                };
                let m = format!("{place} has no key {part}");
                return Err(ErrorObject::new(codes::PLAN_UNKNOWN_TABLE_KEY, m).with_hint(hint));
            }
            at = free;
            let inside = at["properties"].as_object();
            if inside.is_some_and(|p| p.contains_key(part)) {
                header.push("<name>".into());
                continue;
            }
            header.push(part.to_string());
            break;
        }
    }
    // [fields] alone: show what one of them holds.
    let one = follow(&at["additionalProperties"], root);
    if at["properties"].is_null() && one["properties"].is_object() {
        at = one;
        header.push("<name>".into());
    }
    let name = header.join(".");
    Ok(Table {
        header: if list {
            format!("[[{name}]]")
        } else {
            format!("[{name}]")
        },
        schema: at.clone(),
    })
}

/// What the kernel asks at each hook, for `fem keys hooks`.
fn hooks_text() -> String {
    let mut out = String::new();
    for (name, h) in fem_schema::hook::descriptors() {
        let kind = match h.kind {
            HookKind::Answer => "answer: one module, whose result the kernel uses",
            HookKind::Event => "event: any number of modules, called in the order of `use`",
        };
        let _ = writeln!(out, "\n[hooks.{name}]\n  {:<8}{kind}", "kind");
        for l in wrap(&without_ids(&h.when), 78) {
            let _ = writeln!(out, "  {l}");
        }
        let h = json!(h);
        for (what, of) in [
            ("params", "params"),
            ("takes", "inputs"),
            ("gives", "outputs"),
        ] {
            let list = ports_list(&h[of]);
            let gap = " ".repeat(10);
            for (k, l) in wrap(&list, 68).iter().enumerate() {
                let head = if k == 0 {
                    format!("  {what:<8}")
                } else {
                    gap.clone()
                };
                let _ = writeln!(out, "{head}{l}");
            }
        }
        let _ = writeln!(
            out,
            "  modules that answer it: fem modules list --hook {name}"
        );
    }
    out
}

/// `fem keys [table]`.
pub fn keys(path: Option<&str>) -> Res<String> {
    let root = problem_schema();
    let Some(path) = path.filter(|p| !p.trim_matches(['[', ']', ' ']).is_empty()) else {
        let mut out =
            String::from("The tables of a problem file; `fem keys <table>` shows one.\n\n");
        for (k, s) in root["properties"].as_object().into_iter().flatten() {
            let to = follow(s, &root);
            let name = match to["type"].as_str() {
                Some("array") if k != "include" => format!("[[{k}]]"),
                Some("object") => format!("[{k}]"),
                _ => k.clone(),
            };
            let text = description(s, &root);
            let first = text.split(". ").next().unwrap_or(&text);
            let mut lines = wrap(first, 74).into_iter();
            let _ = writeln!(out, "{name:<21}{}", lines.next().unwrap_or_default());
            for l in lines {
                let _ = writeln!(out, "{:<21}{l}", "");
            }
        }
        return Ok(out);
    };
    let t = table(&root, path)?;
    let mut out = format!("{}\n", t.header);
    for l in wrap(&description(&t.schema, &root), 78) {
        let _ = writeln!(out, "  {l}");
    }
    let keys = keys_text(&t.schema, &root, "  ");
    if !keys.is_empty() {
        let _ = write!(out, "\n{keys}");
    } else if t.schema["properties"].is_null() {
        let ty = type_text(&t.schema, &root);
        if ty != "table" {
            let _ = writeln!(out, "  {ty}");
        }
    }
    if t.header == "[hooks]" {
        out += &hooks_text();
    } else if t.header == "[geometry]" {
        out += "\nThe keys are those of the mesher: fem modules show <mesher>\n";
    } else if t.schema["properties"]["params"].is_object() {
        out += "\nThe params are those of the module: fem modules show <module>\n";
    }
    Ok(out)
}

/// The schema of one table, for scripts.
pub fn keys_json(path: Option<&str>) -> Res<Value> {
    let root = problem_schema();
    match path {
        None => Ok(root),
        Some(p) => table(&root, p).map(|t| json!({"table": t.header, "schema": t.schema})),
    }
}

/// `v` with every `#/...` in it below `to`.
fn move_refs(v: &mut Value, to: &str) {
    match v {
        Value::Object(m) => {
            if let Some(Value::String(r)) = m.get_mut("$ref") {
                if let Some(p) = r.strip_prefix('#') {
                    *r = format!("{to}{p}");
                }
            }
            m.values_mut().for_each(|x| move_refs(x, to));
        }
        Value::Array(l) => l.iter_mut().for_each(|x| move_refs(x, to)),
        _ => {}
    }
}

/// One case for each module that says what its `part` holds, and one for all
/// others. Editors look into `anyOf`, but not into `if` and `then`. `case`
/// makes a case from the schemas of `use` and of the part.
fn by_module(
    all: &[&ModuleRecord],
    part: &str,
    defs: &Map<String, Value>,
    case: impl Fn(Value, Value) -> Value,
) -> Vec<Value> {
    let name = |m: &ModuleRecord| format!("{}.{part}", m.id);
    let known = all.iter().filter(|m| defs.contains_key(&name(m)));
    let known: Vec<(String, String)> = known
        .map(|m| (m.id.as_str().replace('.', "\\."), name(m)))
        .collect();
    let mut out: Vec<Value> = known
        .iter()
        .map(|(id, def)| {
            let used = json!({"pattern": format!("^{id}(@|$)")});
            case(used, json!({"$ref": format!("#/$defs/{def}")}))
        })
        .collect();
    let ids: Vec<&str> = known.iter().map(|k| k.0.as_str()).collect();
    let used = match ids.is_empty() {
        true => json!({}),
        false => json!({"not": {"pattern": format!("^({})(@|$)", ids.join("|"))}}),
    };
    out.push(case(used, json!({})));
    out
}

/// Where a problem file names a module: a pointer into the schema, and the
/// type (or the hook) that fits there.
const SLOTS: [(&str, &str); 15] = [
    ("/properties/mesher", "mesher"),
    ("/properties/mesh_transform/items", "mesh_transform"),
    ("/properties/form_transform/items", "form_transform"),
    ("/properties/form_compiler", "form_compiler"),
    ("/properties/time_integrator", "time_integrator"),
    ("/properties/linalg/additionalProperties", "linalg"),
    ("/properties/monolithic", "monolithic"),
    ("/properties/postprocessor/items", "postprocessor"),
    ("/properties/writer/items", "writer"),
    (
        "/$defs/HooksOutput/properties/interpolate",
        fem_schema::hook::OUTPUT_INTERPOLATE,
    ),
    ("/$defs/Bc", "bc"),
    ("/$defs/Equations", "formulation"),
    ("/$defs/Space/properties/element", "element"),
    ("/$defs/Space/properties/quadrature", "quadrature"),
    ("/$defs/Space/properties/function_space", "function_space"),
];

/// The schema of problem files with the params and geometries of the
/// installed modules in it, for editors. A module that is not installed is
/// no error here: `fem check` says so.
pub fn project_schema(scope: &ModulesScope) -> Result<Value, Vec<ErrorObject>> {
    let reg = scope.registry()?;
    let mut root = problem_schema();
    let mut defs = Map::new();
    for m in reg.modules() {
        let both = [
            ("params", &m.manifest.parameters),
            ("geometry", &m.manifest.geometry),
        ];
        for (part, schema) in both {
            if !schema.is_empty() {
                let name = format!("{}.{part}", m.id);
                let mut s = json!(schema);
                move_refs(&mut s, &format!("#/$defs/{name}"));
                defs.insert(name, s);
            }
        }
    }
    let of = |ty: &str| -> Vec<&ModuleRecord> {
        let fits = |m: &&ModuleRecord| m.module_type() == ty || m.hook(ty).is_some();
        reg.modules().filter(fits).collect()
    };
    let choice = |all: &[&ModuleRecord]| {
        let names: Vec<String> = all.iter().map(|m| module_ref(m)).collect();
        json!({"description": "A module at a version range, e.g. \"fem.ref.bdf@^1\"",
               "anyOf": [{"enum": names}, {"$ref": "#/$defs/ModuleRef"}]})
    };
    let mut slots = Vec::new();
    for (at, ty) in SLOTS {
        let all = of(ty);
        let slot = root.pointer(at).expect("the slot is in the schema");
        if all.is_empty() {
            continue;
        }
        if follow(slot, &root)["properties"].is_null() {
            slots.push((at, choice(&all)));
            continue;
        }
        let mut s = follow(slot, &root).clone();
        s["properties"]["use"] = choice(&all);
        s["anyOf"] = json!(by_module(&all, "params", &defs, |used, own| {
            json!({"properties": {"use": used, "params": own}})
        }));
        slots.push((at, s));
    }
    for (at, s) in slots {
        *root.pointer_mut(at).expect("found above") = s;
    }
    // [geometry] belongs to the mesher in use.
    root["anyOf"] = json!(by_module(&of("mesher"), "geometry", &defs, |used, own| {
        json!({"properties": {"mesher": {"properties": {"use": used}}, "geometry": own}})
    }));
    if let Some(d) = root["$defs"].as_object_mut() {
        d.extend(defs);
    }
    root["title"] = json!("Problem file of this project, with its installed modules");
    root["$id"] = json!("fem://problem/1.0/project");
    Ok(root)
}

/// Where the project's schema goes, below the project folder.
pub const PROJECT_SCHEMA: &str = ".fem/problem.schema.json";

/// `fem schema --project`: writes [`project_schema`] and says where.
pub fn write_project_schema(scope: &ModulesScope) -> Result<std::path::PathBuf, Vec<ErrorObject>> {
    let schema = project_schema(scope)?;
    let path = scope.project.join(PROJECT_SCHEMA);
    let text = serde_json::to_string_pretty(&schema).unwrap_or_default() + "\n";
    let dir = path.parent().unwrap_or(&scope.project);
    std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(&path, text))
        .map_err(|e| {
            let m = format!("{}: {e}", path.display());
            vec![ErrorObject::new(codes::PLAN_PROBLEM, m)]
        })?;
    Ok(path)
}

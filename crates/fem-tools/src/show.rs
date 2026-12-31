//! What there is to write in a problem file: `fem modules show`, `fem keys`
//! and the schema of a project, all read from the schemas and manifests that
//! `fem check` uses.

use std::fmt::Write as _;

use fem_host::ModuleRecord;
use fem_host::fit::{
    choices, fits, follow, module_ref, needed, paste, some_value, summary, toml_text,
};
use fem_ids::{ModuleId, codes};
use fem_schema::generated::hook::HookKind;
use fem_schema::generated::problem::ProblemFile;
use fem_schema::words::without_ids;
use fem_schema::{ErrorObject, Schema, suggest};
use serde_json::{Map, Value, json};

use crate::tools::{ModulesScope, Res};

/// The problem file's schema.
fn problem_schema() -> Value {
    serde_json::from_str(ProblemFile::SOURCE).expect("the problem schema is JSON")
}

fn description(s: &Value, root: &Value) -> String {
    let own = s["description"].as_str();
    let text = own.or_else(|| follow(s, root)["description"].as_str());
    without_ids(text.unwrap_or_default())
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
        // As written in the file: texts in quotes.
        return e
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join(" | ");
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
            // As written in the file: `[...]` a list, `{ ... }` a table.
            "array" if s["items"].is_object() => {
                format!("[{}, ...]", type_text(&s["items"], root))
            }
            "array" => "[...]".into(),
            "object" if s["additionalProperties"].is_object() => {
                format!(
                    "{{ <name> = {} }}",
                    type_text(&s["additionalProperties"], root)
                )
            }
            "object" => "{ ... }".into(),
            "string" => "\"text\"".into(),
            "boolean" => "true | false".into(),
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
    // The notation of the value column, once under each table.
    let legend = rows.iter().skip(1).any(|r| r[1].contains(['[', '{', '"']));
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
    if legend {
        let _ = writeln!(
            out,
            "{indent}(as written in the file: [a, b] is a list, {{ k = v }} a table, \"...\" a text)"
        );
    }
    out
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
pub(crate) fn example(m: &ModuleRecord) -> String {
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

/// One table of the problem file: its name as written, its schema, and who
/// owns what it holds (D-150).
struct Table {
    header: String,
    schema: Value,
    /// The names as asked, such as `linalg` and `default`.
    names: Vec<String>,
    /// The table is a slot: the module type (or hook) that fills it, which
    /// owns its `params`.
    slot: Option<String>,
    /// The table is a part of another slot's module, such as `[geometry]` of
    /// the mesher: the name of that slot.
    part_of: Option<String>,
}

/// Goes down `path` (`time`, `fields.space`, `linalg.default`). The names
/// under a table like `[fields]` are free: they may be given or left out.
fn table(root: &Value, path: &str) -> Res<Table> {
    let clean: String = path.chars().filter(|c| !"[] ".contains(*c)).collect();
    let mut at = root;
    let mut header = Vec::new();
    let mut list = false;
    // The node as written, before `$ref`: the owner marks stand there.
    let mut raw = &Value::Null;
    for part in clean.split('.').filter(|p| !p.is_empty()) {
        loop {
            let next = follow(&at["properties"][part], root);
            if next.is_object() {
                raw = &at["properties"][part];
                at = next;
                header.push(part.to_string());
                if at["items"].is_object() {
                    raw = &at["items"];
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
            raw = &at["additionalProperties"];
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
        raw = &at["additionalProperties"];
        at = one;
        header.push("<name>".into());
    }
    let name = header.join(".");
    let mark = |k: &str| raw[k].as_str().or(at[k].as_str()).map(String::from);
    Ok(Table {
        header: if list {
            format!("[[{name}]]")
        } else {
            format!("[{name}]")
        },
        schema: at.clone(),
        names: clean
            .split('.')
            .filter(|p| !p.is_empty())
            .map(String::from)
            .collect(),
        slot: mark("x-slot"),
        part_of: mark("x-part-of"),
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

/// The ways to write a value, for `fem keys coefficients` and the other
/// places that take one.
const VALUE_FORMS: &str = r#"
a value is one of
  45                                     a number without a unit
  "45 W/(m*K)"                           a number, a space and its unit
  { value = 45, units = "W/(m*K)" }      the same
  { expr = "1 + x[0]", units = "1" }     it varies: x[0], x[1], x[2] and t
  ["0 N/m^3", "-9.81 N/m^3"]             a vector, one entry per axis
  [["1 Pa", "0 Pa"], ["0 Pa", "2 Pa"]]   a matrix, a list of rows
  { file = "k.h5" }                      measured or computed values
"#;

/// Whether the table holds values, or is one.
fn takes_values(s: &Value, root: &Value) -> bool {
    let value = root["$defs"]["Value"].as_object();
    let is = |s: &Value| follow(s, root).as_object() == value;
    let free = &s["additionalProperties"];
    let one = free["oneOf"].as_array();
    is(s) || is(free) || one.is_some_and(|l| l.iter().any(is))
}

/// Which slots the kernel fills itself when no module is named.
fn built_in(ty: &str) -> Option<&'static str> {
    Some(match ty {
        "bc" => "the kernel fixes `value` itself",
        "element" => "the kernel has Lagrange elements",
        "quadrature" => "the kernel has Gauss rules",
        "function_space" => "the kernel numbers the unknowns itself",
        "form_compiler" => "the kernel evaluates the weak form itself",
        "formulation" => "the kernel reads the weak form itself",
        _ => return None,
    })
}

/// `fem keys [table]`, without modules or a problem file.
pub fn keys(path: Option<&str>) -> Res<String> {
    keys_with(path, true)
}

/// `pointers`: end with where the keys of a module are shown.
fn keys_with(path: Option<&str>, pointers: bool) -> Res<String> {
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
        if ty != "{ ... }" {
            let _ = writeln!(out, "  {ty}");
        }
    }
    if takes_values(&t.schema, &root) {
        out += VALUE_FORMS;
        if t.header == "[coefficients]" {
            out += "\nexample\n  [coefficients]\n  k = \"45 W/(m*K)\"\n  f = { expr = \"100*sin(pi*x[0])\", units = \"W/m^3\" }\n";
        }
    }
    if t.header == "[hooks]" {
        out += &hooks_text();
    } else if !pointers {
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
/// type (or the hook) that fits there. They are the nodes marked `x-slot`
/// in the problem schema (D-150).
fn slots(root: &Value) -> Vec<(String, String)> {
    fn walk(v: &Value, at: String, out: &mut Vec<(String, String)>) {
        match v {
            Value::Object(m) => {
                if let Some(ty) = m.get("x-slot").and_then(Value::as_str) {
                    out.push((at.clone(), ty.to_string()));
                }
                for (k, x) in m {
                    let k = k.replace('~', "~0").replace('/', "~1");
                    walk(x, format!("{at}/{k}"), out);
                }
            }
            Value::Array(l) => {
                for (i, x) in l.iter().enumerate() {
                    walk(x, format!("{at}/{i}"), out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(root, String::new(), &mut out);
    out
}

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
    let mut found = Vec::new();
    for (at, ty) in slots(&root) {
        let all = of(&ty);
        let at = at.as_str();
        let slot = root.pointer(at).expect("the slot is in the schema");
        if all.is_empty() {
            continue;
        }
        if follow(slot, &root)["properties"].is_null() {
            found.push((at.to_string(), choice(&all)));
            continue;
        }
        let mut s = follow(slot, &root).clone();
        s["properties"]["use"] = choice(&all);
        s["anyOf"] = json!(by_module(&all, "params", &defs, |used, own| {
            json!({"properties": {"use": used, "params": own}})
        }));
        found.push((at.to_string(), s));
    }
    for (at, s) in found {
        *root.pointer_mut(&at).expect("found above") = s;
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

/// What `fem keys` is asked about, beyond the table.
#[derive(Debug, Default)]
pub struct KeysQuery<'a> {
    /// The problem whose modules and values count, if any: the document
    /// with its includes and `--set` values in it, and the name of its file.
    pub problem: Option<(&'a Value, &'a str)>,
    /// A module to show in place of the one the problem file chose.
    pub use_: Option<&'a str>,
    /// Without a problem: where one was looked for.
    pub missing: Option<&'a str>,
}

/// The modules the problem file names for the slot at `names`: one for a
/// table, one for each entry of a list or of a table of named slots.
fn chosen(doc: &Value, names: &[String]) -> Vec<String> {
    let mut at = doc;
    for n in names {
        at = &at[n.as_str()];
    }
    let one = |v: &Value| v["use"].as_str().map(String::from);
    match at {
        Value::Array(l) => l.iter().filter_map(one).collect(),
        Value::Object(m) if m.contains_key("use") => one(at).into_iter().collect(),
        // `fem keys linalg`: every named one.
        Value::Object(m) => m.values().filter_map(one).collect(),
        _ => Vec::new(),
    }
}

/// The value of each key of `schema` in `given`: set, needed and missing,
/// or the default.
fn status_text(schema: &Value, given: &Map<String, Value>, file: &str) -> String {
    status_in(schema, given, &format!("in {file}"))
}

/// The same for each table under names of one's own, such as `[fields.u]`
/// and `[fields.p]` for `[fields.<name>]`.
fn named_text(t: &Table, given: &Map<String, Value>, file: &str) -> String {
    let one = |(k, v): (&String, &Value)| {
        let title = format!("in {file}, {}", t.header.replace("<name>", k));
        status_in(&t.schema, v.as_object()?, &title).into()
    };
    let all: Vec<String> = given.iter().filter_map(one).collect();
    all.concat()
}

fn status_in(schema: &Value, given: &Map<String, Value>, title: &str) -> String {
    let props = schema["properties"].as_object();
    let Some(props) = props.filter(|p| !p.is_empty()) else {
        return String::new();
    };
    let required = |k: &str| {
        let l = schema["required"].as_array();
        l.is_some_and(|l| l.iter().any(|x| x == k))
    };
    let wide = props.keys().map(|k| k.chars().count()).max().unwrap_or(0);
    let mut out = format!("\n{title}\n");
    for (k, s) in props {
        let what = match (given.get(k), s.get("default")) {
            (Some(v), _) => format!("= {}", toml_text(v)),
            (None, _) if required(k) => "missing, and it is needed".into(),
            (None, Some(d)) => format!("not set: {} by default", toml_text(d)),
            (None, None) => "not set".into(),
        };
        let _ = writeln!(out, "  {k:<wide$}  {what}");
    }
    for k in given.keys().filter(|k| !props.contains_key(*k)) {
        let _ = writeln!(
            out,
            "  {k:<wide$}  = {}  (not a key here)",
            toml_text(&given[k])
        );
    }
    out
}

/// A table to start from: what is needed with `TODO`, the rest as comments
/// with its default.
fn snippet(header: &str, schema: &Value) -> String {
    let props = schema["properties"].as_object();
    let Some(props) = props.filter(|p| !p.is_empty()) else {
        return String::new();
    };
    let required = |k: &str| {
        let l = schema["required"].as_array();
        l.is_some_and(|l| l.iter().any(|x| x == k))
    };
    let mut out = format!("\nto start from\n  {header}\n");
    let first = |s: &Value| {
        let d = description(s, schema);
        d.split(". ")
            .next()
            .unwrap_or_default()
            .trim_end_matches('.')
            .to_string()
    };
    for (k, s) in props.iter().filter(|(k, _)| required(k)) {
        let v = toml_text(&some_value(s, schema));
        let _ = writeln!(out, "  {k} = {v}   # TODO: {}", first(s));
    }
    for (k, s) in props.iter().filter(|(k, _)| !required(k)) {
        let (v, eg) = match s.get("default") {
            Some(d) => (d.clone(), ""),
            None => (some_value(s, schema), "for example; "),
        };
        let _ = writeln!(out, "  # {k} = {}   # {eg}{}", toml_text(&v), first(s));
    }
    out
}

/// `fem keys [table]` that follows each table to its owner (D-150): the
/// keys a module gives a table are shown with those of the kernel, for the
/// module that the problem file (or `--use`) chooses, or for every installed
/// module that could fill the place.
pub fn keys_resolved(scope: &ModulesScope, path: Option<&str>, q: &KeysQuery) -> Res<String> {
    let root = problem_schema();
    let Some(path) = path.filter(|p| !p.trim_matches(['[', ']', ' ']).is_empty()) else {
        return keys(None);
    };
    let t = table(&root, path)?;
    let mut out = keys_with(Some(path), false)?;
    let nothing = Value::Null;
    let (doc, file) = q.problem.unwrap_or((&nothing, "problem.toml"));
    // Who owns the keys below this table: the module of this slot (its
    // params), or of the slot this table is a part of.
    let owner = match (&t.slot, &t.part_of) {
        (Some(ty), _) => Some((ty.clone(), t.names.clone(), "params")),
        (None, Some(of)) => {
            let at = table(&root, of)?;
            at.slot
                .map(|ty| (ty, at.names, t.names.last().map_or("", |s| s.as_str())))
        }
        _ => None,
    };
    let given = |names: &[String]| {
        let mut at = doc;
        for n in names {
            at = &at[n.as_str()];
        }
        at.as_object().cloned()
    };
    let Some((ty, slot_names, part)) = owner else {
        // A table of the kernel itself.
        if let Some(u) = q.use_ {
            let m = format!("no module fills {}, so --use {u} chooses nothing", t.header);
            return Err(ErrorObject::new(codes::PLAN_PROBLEM, m)
                .with_hint("leave out --use, or name the table of a module, such as mesher"));
        }
        if let Some(g) = given(&t.names) {
            out += &match t.header.ends_with("<name>]") {
                true => named_text(&t, &g, file),
                false => status_text(&t.schema, &g, file),
            };
        }
        return Ok(out);
    };
    // `fem keys linalg` with one named table in the file: that one.
    let (mut slot_names, mut header) = (slot_names, t.header.clone());
    if header.contains("<name>") {
        let mut at = doc;
        for n in &slot_names {
            at = &at[n.as_str()];
        }
        let named = at.as_object().filter(|m| !m.contains_key("use"));
        let name = match named.map(|m| m.keys().collect::<Vec<_>>()) {
            Some(k) if k.len() == 1 => Some(k[0].clone()),
            _ => None,
        };
        if let Some(n) = name {
            header = header.replace("<name>", &n);
            slot_names.push(n);
        }
    }
    let reg = scope.registry().map_err(|mut e| e.swap_remove(0))?;
    let ids: Vec<String> = match q.use_ {
        Some(u) => vec![u.to_string()],
        None => chosen(doc, &slot_names),
    };
    let schema_of = |m: &ModuleRecord| match part {
        "geometry" => json!(m.manifest.geometry),
        _ => json!(m.manifest.parameters),
    };
    let shown = if part == "params" {
        format!("{header} params")
    } else {
        header.clone()
    };
    let candidates: Vec<&ModuleRecord> = reg
        .modules()
        .filter(|m| m.module_type() == ty || m.hook(&ty).is_some())
        .collect();
    if ids.is_empty() {
        let why = match q.problem {
            Some(_) => format!("{file} chooses no {ty} module"),
            None => {
                let looked = q.missing.unwrap_or("no problem file was given");
                format!("{looked}, to say which one is used (--problem names a file)")
            }
        };
        // Without one there is still a kernel that does it.
        let own = built_in(&ty);
        if let (Some(does), true) = (own, candidates.is_empty()) {
            let _ = writeln!(
                out,
                "\nWithout `use` {does}, and that is all most problems need; `params` are for a {ty} module, and none is installed."
            );
            if let Some(g) = given(&t.names) {
                out += &status_text(&t.schema, &g, file);
            }
            return Ok(out);
        }
        let _ = writeln!(
            out,
            "\nThe keys of {shown} are those of the {ty} module; {why}."
        );
        if candidates.is_empty() {
            let _ = writeln!(
                out,
                "No {ty} module is installed: `fem modules list` lists them."
            );
            return Ok(out);
        }
        // What the file has for the module already tells which one was meant.
        let has = match part {
            "params" => {
                let mut at = slot_names.clone();
                at.push("params".into());
                given(&at)
            }
            _ => given(&t.names),
        };
        // The keys of [geometry] are those of the mesher.
        let geometry = doc["geometry"].as_object().filter(|_| ty == "mesher");
        let (has, from) = match (has, geometry) {
            (Some(h), _) => (Value::Object(h), t.names.join(".")),
            (None, Some(g)) => (json!(g), "geometry".into()),
            (None, None) => (Value::Null, String::new()),
        };
        let own = |m: &ModuleRecord| match from.as_str() {
            "geometry" => m.manifest.geometry.clone(),
            _ => m.manifest.parameters.clone(),
        };
        let mut all: Vec<(&ModuleRecord, Option<Vec<&str>>)> = (candidates.iter())
            .map(|m| (*m, fits(&own(m), &has)))
            .collect();
        all.sort_by_key(|(_, f)| f.is_none());
        let _ = writeln!(out, "Installed modules that fit:");
        let wide = all.iter().map(|(m, _)| m.id.as_str().len()).max();
        let wide = wide.unwrap_or(0);
        for (m, fitting) in &all {
            let _ = writeln!(out, "  {:<wide$}  {}", m.id.as_str(), summary(m));
            let s = schema_of(m);
            let need: Vec<&str> = s["required"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            let mut more = Vec::new();
            if let Some(keys) = fitting {
                more.push(format!("takes what [{from}] has: {}", keys.join(", ")));
            }
            if !need.is_empty() {
                more.push(format!("needs: {}", need.join(", ")));
            }
            more.extend(choices(&m.manifest.parameters));
            for l in more {
                let _ = writeln!(out, "  {:<wide$}  {l}", "");
            }
        }
        let first = all[0].0;
        let slot = match &t.part_of {
            Some(of) => table(&root, of)?.header,
            None => header.clone(),
        };
        let mut lines = paste(&slot, first);
        if part == "geometry" {
            let schema = json!(first.manifest.geometry);
            lines += "\n\n[geometry]";
            for (k, v) in needed(&schema, &schema) {
                let _ = write!(lines, "\n{k} = {}", toml_text(&v));
            }
        }
        let lines = lines.replace('\n', "\n  ").replace("\n  \n", "\n\n");
        let _ = writeln!(out, "\nto start from\n  {lines}");
        let _ = writeln!(
            out,
            "\n`fem keys {path} --use {}` shows the keys of one in full.",
            first.id
        );
        return Ok(out);
    }
    for id in &ids {
        let m = match find(scope, id) {
            Ok(m) => m,
            Err(e) => {
                let _ = writeln!(out, "\n{id}: {}", e.message);
                if let Some(h) = &e.hint {
                    let _ = writeln!(out, "  {h}");
                }
                if !candidates.is_empty() {
                    let _ = writeln!(out, "  the installed {ty} modules:");
                }
                for m in &candidates {
                    let _ = writeln!(out, "    {:<22}  {}", m.id.as_str(), summary(m));
                }
                continue;
            }
        };
        let from = match q.use_ {
            Some(_) => "--use".to_string(),
            None => file.to_string(),
        };
        let _ = writeln!(
            out,
            "\n{shown}: the keys of {} ({ty}, chosen by {from})",
            m.label()
        );
        let s = schema_of(&m);
        let keys = keys_text(&s, &s, "  ");
        if keys.is_empty() {
            let _ = writeln!(out, "  none: it takes no {part}");
            continue;
        }
        out += &keys;
        // With a problem file: where it stands. Several of a list share the
        // values of none.
        if q.use_.is_none() && ids.len() == 1 {
            let mut at = slot_names.clone();
            if part == "params" {
                at.push("params".into());
            } else {
                at = t.names.clone();
            }
            let g = given(&at).unwrap_or_default();
            out += &status_text(&s, &g, file);
        }
        out += &match part {
            "params" => params_snippet(&header, &m, &s),
            _ => snippet(&t.header, &s),
        };
    }
    Ok(out)
}

/// The slot's table with `use` and its params as an inline table: needed
/// keys with `TODO` values, the others left out.
fn params_snippet(header: &str, m: &ModuleRecord, schema: &Value) -> String {
    let needed = needed(schema, schema);
    let lines = paste(header, m).replace('\n', "\n  ");
    let mut out = format!("\nto start from\n  {lines}\n");
    let rest: Vec<&String> = schema["properties"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(k, _)| k)
        .filter(|k| !needed.contains_key(*k))
        .collect();
    if !rest.is_empty() {
        let rest: Vec<&str> = rest.iter().map(|k| k.as_str()).collect();
        let _ = writeln!(out, "  # may also have: {}", rest.join(", "));
    }
    out
}

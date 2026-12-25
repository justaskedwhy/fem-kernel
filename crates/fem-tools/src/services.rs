//! `fem services`: the service table (D-029, D-115): what modules may ask
//! for, in which version, and who answers.

use std::fmt::Write;

use fem_ids::codes;
use fem_schema::{ErrorObject, suggest};
use serde_json::{Value, json};

use crate::tools::ModulesScope;

fn entries(scope: &ModulesScope) -> Vec<Value> {
    let core = fem_schema::services::all().map(|s| {
        json!({"name": s.name, "version": s.version, "provider": "kernel", "summary": s.summary,
               "takes": s.param_types, "required": s.required, "returns": s.returns,
               "deprecated": s.deprecated})
    });
    let mut all: Vec<Value> = core.collect();
    let (reg, _) = scope.registry_with_errors();
    let mut own: Vec<Value> = Vec::new();
    for m in reg.modules() {
        let list = m.manifest.provides.iter().flat_map(|p| &p.service);
        own.extend(list.map(|s| {
            json!({"name": s.name.to_string(), "version": s.version, "provider": m.label(),
                   "takes": s.inputs, "returns": s.outputs, "pure": s.pure == Some(true),
                   "cost": s.cost.map(|c| c.to_string())})
        }));
    }
    own.sort_by_key(|s| s["name"].to_string());
    all.extend(own);
    all
}

fn notes(s: &Value) -> String {
    let mut out = Vec::new();
    if s["pure"] == true {
        out.push("pure".to_string());
    }
    if let Some(c) = s["cost"].as_str() {
        out.push(c.to_string());
    }
    out.join(", ")
}

/// The table, or the services whose name begins with `name`.
pub fn services_json(scope: &ModulesScope, name: Option<&str>) -> Result<Vec<Value>, ErrorObject> {
    let mut all = entries(scope);
    let Some(name) = name else { return Ok(all) };
    let of = |s: &Value| s["name"].as_str().unwrap_or_default().to_string();
    let names: Vec<String> = all.iter().map(of).collect();
    all.retain(|s| {
        let own = of(s);
        // One that is named in full stands alone.
        own.starts_with(name) && (own == name || !names.iter().any(|n| n == name))
    });
    if all.is_empty() {
        let m = format!("there is no service {name}");
        let hint = match suggest(name, &names) {
            Some(s) => format!("did you mean {s}?"),
            None => "`fem services` lists them all".into(),
        };
        return Err(ErrorObject::new(codes::HOST_SERVICE_MISSING, m).with_hint(hint));
    }
    Ok(all)
}

/// The same as a table; one service alone with what it takes and gives.
pub fn services_text(scope: &ModulesScope, name: Option<&str>) -> Result<String, ErrorObject> {
    let all = services_json(scope, name)?;
    let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
    let mut out = String::new();
    if let ([s], Some(_)) = (all.as_slice(), name) {
        let _ = writeln!(out, "{} {}", text(&s["name"]), text(&s["version"]));
        let _ = writeln!(out, "  from     {}", text(&s["provider"]));
        for (label, v) in [("about", text(&s["summary"])), ("", notes(s))] {
            if !v.is_empty() {
                let _ = writeln!(out, "  {label:<8} {v}");
            }
        }
        let ports = |v: &Value| match v {
            Value::Object(m) => {
                let one = |(k, t): (&String, &Value)| format!("{k}: {}", text(t));
                m.iter().map(one).collect::<Vec<_>>().join(", ")
            }
            v => text(v),
        };
        for (label, k) in [("takes", "takes"), ("gives", "returns")] {
            let v = ports(&s[k]);
            let v = if v.is_empty() { "no objects".into() } else { v };
            let _ = writeln!(out, "  {label:<8} {v}");
        }
        let needs = s["required"].as_array().into_iter().flatten().map(text);
        let needs = needs.collect::<Vec<_>>().join(", ");
        if !needs.is_empty() {
            let _ = writeln!(out, "  {:<8} {needs}", "needs");
        }
        if let Some(new) = s["deprecated"].as_str() {
            let _ = writeln!(out, "  deprecated: use {new}");
        }
        return Ok(out);
    }
    let wide = |k: &str| all.iter().map(|s| text(&s[k]).len()).max().unwrap_or(0);
    let (name, by) = (wide("name"), wide("provider"));
    for s in &all {
        let about = match text(&s["summary"]) {
            t if t.is_empty() => notes(s),
            t => t,
        };
        let line = format!(
            "{:name$}  {:<5}  {:by$}  {about}",
            text(&s["name"]),
            text(&s["version"]),
            text(&s["provider"])
        );
        let _ = writeln!(out, "{}", line.trim_end());
    }
    Ok(out)
}

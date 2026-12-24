//! `fem explain <code>`: what a code means, what leads to it and how to fix
//! it. The kernel's codes are in the catalog, a module's in the `[[error]]`
//! list of its manifest.

use std::fmt::Write as _;

use fem_ids::{CatalogEntry, ERRORS, WARNINGS, codes};
use fem_schema::{ErrorObject, suggest};
use serde_json::{Value, json};

use crate::tools::{ModulesScope, Res};

fn section(out: &mut String, title: &str, lines: impl IntoIterator<Item = String>) {
    let lines: Vec<String> = lines.into_iter().collect();
    if lines.is_empty() {
        return;
    }
    let _ = write!(out, "\n{title}\n");
    for l in lines {
        *out += format!("  {l}").trim_end();
        out.push('\n');
    }
}

fn lines(text: &str) -> Vec<String> {
    text.lines().map(String::from).collect()
}

fn bullets(all: &[impl AsRef<str>]) -> Vec<String> {
    all.iter().map(|c| format!("- {}", c.as_ref())).collect()
}

fn kernel_text(e: &CatalogEntry) -> String {
    let kind = match e.category {
        Some(c) => format!("{}, {c}", e.level.as_str()),
        None => e.level.as_str().into(),
    };
    let x = &e.explain;
    let mut out = format!("{} ({kind})\n  {}\n", e.code, e.meaning);
    section(&mut out, "usual causes", bullets(x.causes));
    section(&mut out, "how to fix it", lines(x.fix));
    section(&mut out, "before", lines(x.before));
    section(&mut out, "after", lines(x.after));
    section(
        &mut out,
        "details in run.json and --log json",
        bullets(x.details),
    );
    section(
        &mut out,
        "see also",
        x.related.iter().map(|r| format!("fem explain {r}")),
    );
    out
}

/// An entry of a manifest's `[[error]]` list, as (text, JSON).
fn of_module(scope: &ModulesScope, code: &str) -> Res<Option<(String, Value)>> {
    let reg = scope.registry().map_err(|mut e| e.swap_remove(0))?;
    let hit = reg
        .modules()
        .find_map(|m| Some((m, m.manifest.error.iter().find(|e| e.code == code)?)));
    let Some((m, e)) = hit else { return Ok(None) };
    let meaning = e.meaning.as_deref().unwrap_or("(its module gives no text)");
    let mut out = format!(
        "{code} (error, {}), of the module {}\n  {meaning}\n",
        e.category,
        m.label()
    );
    section(&mut out, "usual causes", bullets(&e.causes));
    let text = |t: &Option<String>| lines(t.as_deref().unwrap_or_default());
    section(&mut out, "how to fix it", text(&e.fix));
    section(&mut out, "example", text(&e.example));
    Ok(Some((out, json!({"module": m.label(), "error": e}))))
}

fn missing(scope: &ModulesScope, code: &str) -> ErrorObject {
    let kernel = ERRORS.iter().chain(WARNINGS).map(|e| e.code.to_string());
    let mut all: Vec<String> = kernel.collect();
    if let Ok(reg) = scope.registry() {
        let own = reg.modules().flat_map(|m| m.manifest.error.iter());
        all.extend(own.map(|e| e.code.to_string()));
    }
    let m = format!("there is no code {code}");
    let area = code.split('.').next().unwrap_or(code);
    let near: Vec<&str> = all
        .iter()
        .filter(|c| c.split('.').next() == Some(area))
        .map(String::as_str)
        .collect();
    let hint = match suggest(code, &all) {
        Some(s) => format!("did you mean {s}?"),
        None if !near.is_empty() => format!("the codes of {area} are {}", near.join(", ")),
        None => "the code of a module needs the module installed; \
                 `fem explain` alone lists the others"
            .into(),
    };
    ErrorObject::new(codes::PLAN_PROBLEM, m).with_hint(hint)
}

/// The text for one code.
pub fn explain(scope: &ModulesScope, code: &str) -> Res<String> {
    if let Some(e) = fem_ids::catalog_entry(code) {
        return Ok(kernel_text(e));
    }
    match of_module(scope, code)? {
        Some((text, _)) => Ok(text),
        None => Err(missing(scope, code)),
    }
}

/// The same for scripts.
pub fn explain_json(scope: &ModulesScope, code: &str) -> Res<Value> {
    if let Some(e) = fem_ids::catalog_entry(code) {
        let x = &e.explain;
        return Ok(json!({
            "code": e.code.as_str(), "level": e.level.as_str(),
            "category": e.category.map(|c| c.as_str()), "meaning": e.meaning,
            "causes": x.causes, "fix": x.fix, "before": x.before, "after": x.after,
            "related": x.related, "details": x.details,
        }));
    }
    match of_module(scope, code)? {
        Some((_, v)) => Ok(v),
        None => Err(missing(scope, code)),
    }
}

/// Every code of the kernel with its meaning, for `fem explain` alone.
pub fn all_codes() -> Vec<(&'static str, &'static str, &'static str)> {
    let all = ERRORS.iter().chain(WARNINGS);
    all.map(|e| (e.code.as_str(), e.level.as_str(), e.meaning))
        .collect()
}

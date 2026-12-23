//! `space = { mixed = [...] }`: one table for several unknowns that are
//! solved together, e.g. Taylor-Hood. The unknowns have the names of the
//! equations in `weak_form`, in the order they are written; the kernel
//! runs them as fields of their own.

use fem_ids::codes;
use fem_schema::diag::locate;
use toml::{Table, Value};

use crate::diag::Diags;

/// Gives every part of a mixed field its own `[fields.<name>]`. `sources`
/// are the texts the problem comes from: a table does not remember the
/// order of its keys. Returns true when there was a mixed field.
pub(crate) fn expand(t: &mut Table, sources: &[&str], d: &mut Diags) -> bool {
    let parts_of = |f: &Value| f.get("space")?.get("mixed")?.as_array().cloned();
    let Some(fields) = t.get("fields").and_then(Value::as_table) else {
        return false;
    };
    let mut mixed = fields.iter().filter_map(|(n, f)| {
        let parts = parts_of(f).filter(|p| !p.is_empty())?;
        Some((n.clone(), f.clone(), parts))
    });
    let Some((name, field, parts)) = mixed.next() else {
        return false;
    };
    let at = format!("fields.{name}.space.mixed");
    let mut bad = |m: String| {
        d.error(codes::PLAN_PROBLEM, &at, m);
        true
    };
    if let Some((other, ..)) = mixed.next() {
        return bad(format!(
            "{name} and {other} are both mixed, so it is open which equation belongs to which; use one mixed field for all unknowns, or a table for each"
        ));
    }
    let space = field.get("space").and_then(Value::as_table);
    let beside = space.into_iter().flat_map(Table::keys);
    let beside = beside
        .filter(|k| *k != "mixed")
        .map(|k| format!("space.{k}"));
    let of_field = field.get("components").map(|_| "components".to_string());
    if let Some(k) = beside.chain(of_field).next() {
        return bad(format!(
            "{k} has no meaning next to mixed; give it in the parts"
        ));
    }
    if parts.iter().any(|p| p.get("mixed").is_some()) {
        return bad("a part of a mixed space cannot be mixed again".into());
    }
    let forms = t.get("equations").and_then(|e| e.get("weak_form"));
    let Some(forms) = forms.and_then(Value::as_table) else {
        return bad(format!(
            "the parts of a mixed space get their names from the equations: weak_form = {{ {} }}",
            (1..=parts.len())
                .map(|k| format!("name{k} = \"...\""))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    };
    let place = |key: &str| {
        let path = format!("equations.weak_form.{key}");
        let mut found = sources.iter().enumerate().filter_map(|(i, s)| {
            let l = locate("", s, &path, false)?;
            Some((i, l.line, l.column))
        });
        found.next().unwrap_or((usize::MAX, 0, 0))
    };
    let mut names: Vec<&String> = forms
        .keys()
        .filter(|k| **k == name || !fields.contains_key(*k))
        .collect();
    names.sort_by_key(|k| place(k));
    if names.len() != parts.len() {
        return bad(format!(
            "{} part(s), but weak_form has {} equation(s) for them: {names:?}",
            parts.len(),
            names.len()
        ));
    }
    let names: Vec<String> = names.into_iter().cloned().collect();

    let fields = t.get_mut("fields").and_then(Value::as_table_mut);
    let fields = fields.expect("seen above");
    fields.remove(&name);
    for (n, mut part) in names.iter().zip(parts) {
        let mut one = field.as_table().cloned().unwrap_or_default();
        // A part may have a unit of its own (D-134).
        if let Some(u) = part.as_table_mut().and_then(|p| p.remove("units")) {
            one.insert("units".into(), u);
        }
        one.insert("space".into(), part);
        fields.insert(n.clone(), Value::Table(one));
    }
    let written = t.get_mut("output").and_then(|o| o.get_mut("fields"));
    if let Some(list) = written.and_then(Value::as_array_mut) {
        let each = std::mem::take(list).into_iter();
        *list = each
            .flat_map(|f| match f.as_str() == Some(&name) {
                true => names.iter().cloned().map(Value::String).collect(),
                false => vec![f],
            })
            .collect();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const STOKES: &str = r#"
output = { fields = ["up"] }
fields.up = { units = "1", space = { mixed = [{ degree = 2 }, { degree = 1 }] } }
[equations.weak_form]
u = "..."
p = "..."
"#;

    fn expanded(text: &str) -> (Table, Vec<String>) {
        let mut t: Table = text.parse().unwrap();
        let mut d = Diags::default();
        assert!(expand(&mut t, &[text], &mut d));
        (t, d.list.0.into_iter().map(|e| e.message).collect())
    }

    #[test]
    fn parts_take_the_equations_in_order() {
        let (t, said) = expanded(STOKES);
        assert!(said.is_empty(), "{said:?}");
        let degree = |n: &str| t["fields"][n]["space"]["degree"].as_integer();
        assert_eq!((degree("u"), degree("p")), (Some(2), Some(1)));
        assert_eq!(t["fields"]["p"]["units"].as_str(), Some("1"));
        assert_eq!(t["output"]["fields"].as_array().unwrap().len(), 2);
        assert!(t["fields"].get("up").is_none());
    }

    #[test]
    fn unclear_parts_are_errors() {
        for (old, new, why) in [
            ("p = \"...\"", "", "has 1 equation"),
            (
                "[equations.weak_form]\nu = \"...\"\np",
                "[equations]\nweak_form",
                "names from the equations",
            ),
            (
                "{ degree = 1 }]",
                "{ degree = 1 }], degree = 3",
                "next to mixed",
            ),
            ("[{ degree = 2 }", "[{ mixed = [] }", "mixed again"),
        ] {
            assert!(STOKES.contains(old));
            let (_, said) = expanded(&STOKES.replace(old, new));
            assert!(said.len() == 1 && said[0].contains(why), "{said:?}");
        }
    }
}

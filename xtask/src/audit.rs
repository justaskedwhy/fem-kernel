//! `docs/audit`: `rows.md` holds every row of an audit of the design against
//! the code, `fixup*.md` what became of them. The check makes sure that no row
//! is forgotten and none is put off without a reason.

use std::collections::BTreeSet;
use std::path::Path;

/// Problems found; empty = every row is settled.
pub fn check(root: &Path) -> Vec<String> {
    let dir = root.join("docs/audit");
    let read = |p: &Path| std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()));
    let mut tables = Vec::new();
    let list = std::fs::read_dir(&dir).into_iter().flatten().flatten();
    for p in list.map(|e| e.path()) {
        let name = p.file_name().unwrap_or_default().to_string_lossy();
        if name.starts_with("fixup") {
            match read(&p) {
                Ok(t) => tables.push((name.into_owned(), t)),
                Err(e) => return vec![e],
            }
        }
    }
    tables.sort();
    match read(&dir.join("rows.md")) {
        Ok(rows) => compare(&rows, &tables),
        Err(e) => vec![e],
    }
}

fn compare(rows: &str, tables: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    let mut settled = BTreeSet::new();
    for (file, text) in tables {
        for c in cells(text) {
            let [numbers, _, item, status, notes] = &c[..] else {
                out.push(format!(
                    "docs/audit/{file}: five columns, not {}",
                    c.join(" | ")
                ));
                continue;
            };
            let numbers = numbers.split(',').map(str::trim).filter(|n| !n.is_empty());
            settled.extend(numbers.map(String::from));
            let known = ["done", "deviated", "deferred", "not done"];
            if !known.contains(&status.as_str()) {
                let known = known.join(", ");
                out.push(format!(
                    "docs/audit/{file}: {item}: the status is one of {known}"
                ));
            } else if status != "done" && notes.is_empty() {
                out.push(format!(
                    "docs/audit/{file}: {item}: {status}, but no note says why"
                ));
            }
        }
    }
    let mut all = BTreeSet::new();
    for c in cells(rows) {
        let [number, part, item, found, decision] = &c[..] else {
            out.push(format!(
                "docs/audit/rows.md: five columns, not {}",
                c.join(" | ")
            ));
            continue;
        };
        if !all.insert(number.clone()) {
            out.push(format!("docs/audit/rows.md has row {number} twice"));
        }
        if !settled.contains(number) && (found != "changed" || decision.is_empty()) {
            out.push(format!(
                "docs/audit: no fix-up says what became of row {number} ({part}): {item}"
            ));
        }
    }
    for n in settled.difference(&all) {
        out.push(format!(
            "docs/audit/rows.md has no row {n}, but a fix-up names it"
        ));
    }
    out
}

/// The cells of the rows of the first table, without its head.
fn cells(text: &str) -> Vec<Vec<String>> {
    let table = text.lines().skip_while(|l| !l.starts_with("|---")).skip(1);
    let row = |l: &str| {
        let hidden = l.replace("\\|", "\u{0}");
        let inner = hidden.trim().trim_start_matches('|');
        let inner = inner.strip_suffix('|').unwrap_or(inner);
        inner
            .split('|')
            .map(|c| c.trim().replace('\u{0}', "|"))
            .collect()
    };
    table.take_while(|l| l.starts_with('|')).map(row).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_needs_an_end() {
        let rows = "# x\n| Row | P | I | Found | D |\n|---|---|---|---|---|\n\
            | 1 | a | `x\\|y` | missing | |\n| 2 | a | b | changed | D-1 |\n\
            | 3 | a | c | changed | |\n| 4 | a | d | partial | D-2 |\n\ntext";
        let table = |t: &str| {
            let head = "| Rows | P | I | Status | Notes |\n|---|---|---|---|---|\n";
            vec![("fixup9.md".to_string(), format!("{head}{t}"))]
        };
        let good =
            "| 1, 3 | a | b | done | |\n| 4 | a | b | deferred | later |\n|  | a | e | done | |";
        assert_eq!(compare(rows, &table(good)), [""; 0]);
        let e = compare(
            rows,
            &table("| 1 | a | b | deviated | |\n| 7 | a | c | fine | |"),
        );
        let has = |m: &str| e.iter().any(|e| e.contains(m));
        assert!(
            has("no note says why") && has("the status is one of"),
            "{e:?}"
        );
        assert!(
            has("became of row 3 (a): c") && has("became of row 4"),
            "{e:?}"
        );
        assert!(has("has no row 7"), "{e:?}");
        assert_eq!(e.len(), 5, "{e:?}");
    }
}

//! `docs/deferred.md` lists every feature the kernel refuses to run, with
//! its decision and the release it is planned for. Such errors all have the
//! code `plan.not_supported`; the check finds them in the sources, so
//! nothing can be put off without a line in that file, and no line outlives
//! its error. An error type of a lower crate has the variant `NotSupported`
//! for that code.

use std::path::{Path, PathBuf};

/// The words of such an error without the code.
const PHRASES: [&str; 2] = ["not run by this kernel build", "not supported yet"];

/// Where the arguments with the message begin: the code as an argument, and
/// the variant that has it.
const MARKS: [(&str, usize); 2] = [("codes::PLAN_NOT_SUPPORTED,", 0), ("NotSupported(", 1)];

/// Problems found; empty = the file is complete.
pub fn check(root: &Path) -> Vec<String> {
    let listed = match std::fs::read_to_string(root.join("docs/deferred.md")) {
        Ok(t) => rows(&t),
        Err(e) => return vec![format!("docs/deferred.md: {e}")],
    };
    let mut files = Vec::new();
    for top in ["crates", "modules"] {
        sources(&root.join(top), &mut files);
    }
    files.sort();
    let mut out = Vec::new();
    let mut found = Vec::new();
    for f in files {
        let text = std::fs::read_to_string(&f).unwrap_or_default();
        let f = f.strip_prefix(root).unwrap_or(&f).display();
        let refused = refusals(&text);
        for (n, m) in phrases(&text) {
            if !refused.iter().any(|(_, r)| r.contains(&m)) {
                out.push(format!(
                    "{f}:{n}: this message needs the code plan.not_supported next to it: {m}"
                ));
            }
        }
        for (n, texts) in refused {
            let known = |m: &&String| listed.iter().any(|r| r.message == **m);
            match (
                texts.iter().find(known),
                texts.iter().max_by_key(|m| m.len()),
            ) {
                (Some(m), _) => found.push(m.clone()),
                (None, Some(m)) => out.push(format!(
                    "{f}:{n}: docs/deferred.md does not list this message: {m}"
                )),
                (None, None) => out.push(format!(
                    "{f}:{n}: write the message next to the code plan.not_supported"
                )),
            }
        }
    }
    for r in listed {
        if !found.contains(&r.message) {
            out.push(format!(
                "docs/deferred.md lists a message that is not in the sources: {}",
                r.message
            ));
        }
        if !r.complete {
            out.push(format!(
                "docs/deferred.md: needs a decision (D-...) and a release: {}",
                r.message
            ));
        }
    }
    out
}

struct Row {
    message: String,
    complete: bool,
}

/// The table rows `| `message` | what | decision | release |`.
fn rows(text: &str) -> Vec<Row> {
    let row = |l: &str| {
        let rest = l.strip_prefix("| `")?;
        let (message, rest) = rest.split_once("` |")?;
        let cells: Vec<&str> = rest.split('|').map(str::trim).collect();
        Some(Row {
            message: message.into(),
            complete: cells.len() >= 3 && cells[1].starts_with("D-") && !cells[2].is_empty(),
        })
    };
    text.lines().filter_map(row).collect()
}

/// Rust sources below `dir`, without tests and generated code.
pub fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(list) = std::fs::read_dir(dir) else {
        return;
    };
    for p in list.flatten().map(|e| e.path()) {
        let name = p.file_name().unwrap_or_default().to_string_lossy();
        if p.is_dir() {
            if !matches!(&*name, "tests" | "generated" | "target" | "benches") {
                sources(&p, out);
            }
        } else if name.ends_with(".rs") && !matches!(&*name, "tests.rs" | "gen_catalog.rs") {
            out.push(p);
        }
    }
}

/// Every use of the code, with its line and the texts of the call it is an
/// argument of. Patterns and definitions are none.
fn refusals(text: &str) -> Vec<(usize, Vec<String>)> {
    let text = without_comments(text);
    let mut out = Vec::new();
    for (mark, open) in MARKS {
        for (at, _) in text.match_indices(mark) {
            let path = |c: char| c.is_alphanumeric() || c == ':';
            let before = text[..at].trim_end_matches(path).trim_end();
            let inside = &text[at + mark.len()..];
            let (texts, after) = arguments(inside);
            // An arm of a match, what it gives without a text of its own,
            // and the variant itself.
            let pattern = after.starts_with("=>") || after.starts_with('|');
            let passed_on = before.ends_with("=>") && (open == 0 || texts.is_empty());
            if passed_on || (open == 1 && (pattern || inside.starts_with("String)"))) {
                continue;
            }
            out.push((text[..at].matches('\n').count() + 1, texts));
        }
    }
    out
}

/// The string literals up to the parenthesis that closes the call, and what
/// follows it.
fn arguments(text: &str) -> (Vec<String>, &str) {
    let (mut out, mut depth) = (Vec::new(), 1);
    let mut chars = text.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            '"' => {
                let mut s = String::new();
                while let Some((_, c)) = chars.next() {
                    match c {
                        '"' => break,
                        '\\' => s.extend(chars.next().map(|c| c.1)),
                        c => s.push(c),
                    }
                }
                out.push(s);
            }
            _ => {}
        }
        if depth == 0 {
            return (out, text[i + 1..].trim_start());
        }
    }
    (out, "")
}

/// The same lines, those that are only a comment empty.
fn without_comments(text: &str) -> String {
    let code = |l: &str| !l.trim_start().starts_with("//");
    let lines = text.lines().map(|l| if code(l) { l } else { "" });
    lines.collect::<Vec<_>>().join("\n")
}

/// String literals with one of the phrases, with their line numbers.
fn phrases(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (n, line) in without_comments(text).lines().enumerate() {
        // The quotes that are not escaped split a line into code and text.
        let hidden = line.replace("\\\"", "\u{0}");
        for s in hidden.split('"').skip(1).step_by(2) {
            if PHRASES.iter().any(|p| s.contains(p)) {
                out.push((n + 1, s.replace('\u{0}', "\"")));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_messages_and_rows() {
        let code = r#"
// "x not supported yet"
d.error(codes::PLAN_NOT_SUPPORTED, &format!("{n}.kind"), format!("no (b = \"{c}\")"));
return Err(E::NotSupported("cells: later".into()));
E::NotSupported(m) => m, E::NotSupported(_) => E::NotSupported(m), E::NotSupported(_) => codes::PLAN_NOT_SUPPORTED,
NotSupported(String), f("y not supported yet")"#;
        let texts = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            refusals(code),
            [
                (3, texts(&["{n}.kind", "no (b = \"{c}\")"])),
                (4, texts(&["cells: later"]))
            ]
        );
        assert_eq!(phrases(code), [(6, "y not supported yet".to_string())]);
        let r = rows("| `x` | what | D-1 | v1 |\n| `y` | what | | v1 |\ntext");
        assert_eq!(r.len(), 2);
        assert!(r[0].complete && !r[1].complete);
    }
}

//! `docs/deferred.md` lists every feature the kernel refuses to run, with
//! its decision and the release it is planned for. Such errors all use one
//! of two phrases; the check finds them in the sources, so nothing can be
//! put off without a line in that file, and no line outlives its error.

use std::path::{Path, PathBuf};

const PHRASES: [&str; 2] = ["not run by this kernel build", "not supported yet"];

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
        for (n, m) in messages(&text) {
            if !listed.iter().any(|r| r.message == m) {
                let f = f.strip_prefix(root).unwrap_or(&f).display();
                out.push(format!(
                    "{f}:{n}: docs/deferred.md does not list this message: {m}"
                ));
            }
            found.push(m);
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
fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(list) = std::fs::read_dir(dir) else {
        return;
    };
    for p in list.flatten().map(|e| e.path()) {
        let name = p.file_name().unwrap_or_default().to_string_lossy();
        if p.is_dir() {
            if !matches!(&*name, "tests" | "generated" | "target" | "benches") {
                sources(&p, out);
            }
        } else if name.ends_with(".rs") && name != "tests.rs" {
            out.push(p);
        }
    }
}

/// String literals with one of the phrases, with their line numbers.
fn messages(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim_start().starts_with("//") {
            continue;
        }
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
        let code =
            "// \"x not supported yet\"\nf(\"a (b = \\\"{c}\\\") not supported yet\", \"d\");";
        let m = messages(code);
        assert_eq!(m, [(2, "a (b = \"{c}\") not supported yet".to_string())]);
        let r = rows("| `x` | what | D-1 | v1 |\n| `y` | what | | v1 |\ntext");
        assert_eq!(r.len(), 2);
        assert!(r[0].complete && !r[1].complete);
    }
}

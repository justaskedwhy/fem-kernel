//! Every error and warning code of the catalog is raised somewhere (D-106):
//! a code in no source file is a promise nobody keeps.

use std::path::Path;

use crate::{const_name, deferred, retired};

/// Problems found; empty = every code is used, retired or planned.
pub fn check(root: &Path) -> Result<Vec<String>, String> {
    let path = root.join("schemas/error/catalog.toml");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc: toml::Table = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut code = String::new();
    let mut files = Vec::new();
    for top in ["crates", "modules"] {
        deferred::sources(&root.join(top), &mut files);
    }
    sdk(&root.join("sdk"), &mut files);
    for f in &files {
        code += &std::fs::read_to_string(f).unwrap_or_default();
    }
    let mut out = Vec::new();
    for (section, module) in [("errors", "codes"), ("warnings", "warnings")] {
        let table = doc.get(section).and_then(|v| v.as_table());
        for (c, v) in table.into_iter().flatten() {
            let used = is_used(&code, module, c);
            let planned = v.get("planned").and_then(|p| p.as_str());
            match (used, retired(v), planned) {
                (true, true, _) => out.push(format!("{c} is retired, but the sources use it")),
                (true, _, Some(p)) => out.push(format!("{c} is used: remove planned = \"{p}\"")),
                (false, false, None) => out.push(format!(
                    "{c} is in schemas/error/catalog.toml, but nothing raises it: raise it or retire it"
                )),
                _ => {}
            }
        }
    }
    Ok(out)
}

/// `codes::MESH_CHECK` in Rust; `codes.mesh.check` and `codes::mesh::check`
/// in the SDKs.
fn is_used(code: &str, module: &str, c: &str) -> bool {
    let names = [
        format!("{module}::{}", const_name(c)),
        format!("codes.{c}"),
        format!("codes::{}", c.replace('.', "::")),
    ];
    let whole = |name: &String| {
        code.match_indices(name.as_str()).any(|(i, _)| {
            let next = code[i + name.len()..].chars().next();
            !next.is_some_and(|n| n.is_ascii_alphanumeric() || n == '_')
        })
    };
    names.iter().any(whole)
}

/// Sources and module templates of the SDKs, without tests and generated
/// code.
fn sdk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for p in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let (p, name) = (p.path(), p.file_name().to_string_lossy().into_owned());
        if p.is_dir() {
            if !matches!(&*name, "tests" | "gen" | "target" | "build" | "test")
                && !name.starts_with('.')
            {
                sdk(&p, out);
            }
        } else if name != "codes.py" && [".py", ".cpp", ".hpp"].iter().any(|e| name.ends_with(e)) {
            out.push(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_is_used_under_its_whole_name() {
        let used = |code: &str| is_used(code, "codes", "mesh.check");
        assert!(used("Err(codes::MESH_CHECK)") && used("codes.mesh.check,"));
        assert!(used("fem::codes::mesh::check)"));
        assert!(!used("codes::MESH_CHECKED codes.mesh.check_all"));
    }
}

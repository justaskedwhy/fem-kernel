//! `cargo xtask`: the workspace's developer tool.
//!
//! ```text
//! cargo xtask gen     regenerate every generated file from schemas/
//! cargo xtask check   fail if any generated file differs from what gen would write,
//!                     docs/deferred.md does not list what the kernel refuses to run,
//!                     or docs/audit has a row that no fix-up settled
//! cargo xtask modules [--release] [--out DIR]
//!                     build the reference modules and put them where `fem` finds them
//! ```
//!
//! Generated files (never edit them by hand; edit the schema and run `gen`):
//!
//! - `crates/fem-ids/src/gen_catalog.rs` from `schemas/error/catalog.toml`
//! - `crates/fem-schema/src/generated/*.rs` from the JSON Schemas listed in [`SCHEMAS`]
//! - `crates/fem-units-capi/include/fem_units.h` from the crate's source
//! - the generated parts of the Python and C++ SDKs ([`sdk`])
//! - the reference pages of the user guide in `docs/book/src` ([`book`])
//!
//! CI runs `check`, so the committed code can never drift from the schemas
//! (D-070, L-07).

mod audit;
mod book;
mod codes;
mod deferred;
mod modules;
mod sdk;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

/// One schema turned into one Rust module of fem-schema.
struct SchemaSpec {
    /// Path under schemas/.
    file: &'static str,
    /// Module name under fem-schema's `generated`.
    module: &'static str,
}

/// Every schema with generated Rust types. The schema's `title` names the
/// top-level Rust type.
const SCHEMAS: &[SchemaSpec] = &[
    SchemaSpec {
        file: "error/1.0.json",
        module: "error",
    },
    SchemaSpec {
        file: "problem/1.0.json",
        module: "problem",
    },
    SchemaSpec {
        file: "manifest/1.1.json",
        module: "manifest",
    },
    SchemaSpec {
        file: "lock/1.0.json",
        module: "lock",
    },
    SchemaSpec {
        file: "msg/envelope/1.0.json",
        module: "envelope",
    },
    SchemaSpec {
        file: "hook/1.0.json",
        module: "hook",
    },
    SchemaSpec {
        file: "iface/1.0.json",
        module: "iface",
    },
    SchemaSpec {
        file: "run/1.0.json",
        module: "run",
    },
    SchemaSpec {
        file: "conformance/report/1.0.json",
        module: "conformance",
    },
    SchemaSpec {
        file: "attestation/1.0.json",
        module: "attestation",
    },
];

fn main() -> ExitCode {
    let task = std::env::args().nth(1).unwrap_or_default();
    let root = workspace_root();
    if task == "modules" {
        let args: Vec<String> = std::env::args().skip(2).collect();
        return match modules::stage(&root, &args) {
            Ok(dir) => {
                println!("reference modules are in {}", dir.display());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("xtask: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let files = match generate(&root) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("xtask: {e}");
            return ExitCode::FAILURE;
        }
    };
    match task.as_str() {
        "gen" => {
            for (path, text) in &files {
                if let Some(dir) = path.parent() {
                    std::fs::create_dir_all(dir).expect("create folder");
                }
                std::fs::write(path, text).expect("write generated file");
                println!(
                    "wrote {}",
                    path.strip_prefix(&root).unwrap_or(path).display()
                );
            }
            ExitCode::SUCCESS
        }
        "check" => {
            let mut stale = Vec::new();
            for (path, text) in &files {
                if std::fs::read_to_string(path).ok().as_deref() != Some(text.as_str()) {
                    stale.push(
                        path.strip_prefix(&root)
                            .unwrap_or(path)
                            .display()
                            .to_string(),
                    );
                }
            }
            let mut missing = deferred::check(&root);
            missing.extend(codes::check(&root).unwrap_or_else(|e| vec![e]));
            missing.extend(audit::check(&root));
            for m in &missing {
                eprintln!("{m}");
            }
            if stale.is_empty() && missing.is_empty() {
                println!("generated code is up to date");
                println!("docs/deferred.md is up to date");
                println!("every error code is raised");
                println!("every row of docs/audit is settled");
                ExitCode::SUCCESS
            } else if stale.is_empty() {
                ExitCode::FAILURE
            } else {
                eprintln!("generated code is out of date; run `cargo xtask gen` and commit:");
                for s in stale {
                    eprintln!("  {s}");
                }
                ExitCode::FAILURE
            }
        }
        _ => {
            eprintln!("usage: cargo xtask <gen|check|modules>");
            ExitCode::FAILURE
        }
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask sits in the workspace")
        .to_owned()
}

/// Every generated file: path and full contents.
fn generate(root: &Path) -> Result<BTreeMap<PathBuf, String>, String> {
    check_services(root)?;
    let mut out = BTreeMap::new();
    out.insert(
        root.join("crates/fem-ids/src/gen_catalog.rs"),
        gen_catalog(root)?,
    );
    for spec in SCHEMAS {
        let path = root
            .join("crates/fem-schema/src/generated")
            .join(format!("{}.rs", spec.module));
        out.insert(path, gen_schema(root, spec)?);
    }
    out.insert(
        root.join("crates/fem-units-capi/include/fem_units.h"),
        gen_units_header(root)?,
    );
    let schemas = sdk::Schemas::load(root)?;
    out.extend(sdk::generate(root, &schemas)?);
    out.extend(book::generate(root, &schemas)?);
    Ok(out)
}

const HEADER: &str = "// @generated by `cargo xtask gen`. Do not edit by hand.\n";

/// The C header of fem-units-capi, from its source (D-109).
fn gen_units_header(root: &Path) -> Result<String, String> {
    let dir = root.join("crates/fem-units-capi");
    let bindings = cbindgen::Builder::new()
        .with_config(cbindgen::Config::from_file(dir.join("cbindgen.toml"))?)
        .with_src(dir.join("src/lib.rs"))
        .generate()
        .map_err(|e| format!("fem-units-capi: cbindgen: {e}"))?;
    let mut text = Vec::new();
    bindings.write(&mut text);
    String::from_utf8(text).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------- catalog

fn gen_catalog(root: &Path) -> Result<String, String> {
    let path = root.join("schemas/error/catalog.toml");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc: toml::Table = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let categories = doc
        .get("categories")
        .and_then(|v| v.as_table())
        .ok_or("catalog: no [categories]")?;

    let mut src = String::new();
    writeln!(src, "{HEADER}// Source: schemas/error/catalog.toml\n").unwrap();
    src.push_str("//! Error and warning codes from the catalog (D-106).\n\n");
    src.push_str("use crate::{CatalogEntry, Category, Explain, Level};\n\n");

    let explain = explanations(&doc)?;
    for (section, is_error) in [("errors", true), ("warnings", false)] {
        let table = doc
            .get(section)
            .and_then(|v| v.as_table())
            .ok_or(format!("catalog: no [{section}]"))?;
        // BTreeMap order = sorted by code, which the binary search relies on.
        let kept = table.iter().filter(|(_, v)| !retired(v));
        let entries: BTreeMap<&String, &toml::Value> = kept.collect();
        let module = if is_error { "codes" } else { "warnings" };
        writeln!(
            src,
            "/// {} codes as constants.",
            if is_error { "Error" } else { "Warning" }
        )
        .unwrap();
        writeln!(src, "pub mod {module} {{\n    use crate::ErrorCode;\n").unwrap();
        for (code, v) in &entries {
            check_code(code)?;
            let meaning = v
                .get("meaning")
                .and_then(|m| m.as_str())
                .unwrap_or_default();
            writeln!(src, "    /// {meaning}").unwrap();
            writeln!(
                src,
                "    pub const {}: ErrorCode = ErrorCode({:?});",
                const_name(code),
                code
            )
            .unwrap();
        }
        src.push_str("}\n\n");

        let list = if is_error { "ERRORS" } else { "WARNINGS" };
        writeln!(src, "/// Every {section} entry, sorted by code.").unwrap();
        writeln!(src, "pub const {list}: &[CatalogEntry] = &[").unwrap();
        for (code, v) in &entries {
            let category = match v.get("category").and_then(|c| c.as_str()) {
                None => "None".to_string(),
                Some("inherit") => "None".to_string(),
                Some(c) => {
                    if !categories.contains_key(c) {
                        return Err(format!("catalog: {code} has unknown category {c}"));
                    }
                    format!("Some(Category::{})", camel(c))
                }
            };
            if is_error && v.get("category").is_none() {
                return Err(format!("catalog: error {code} has no category"));
            }
            let meaning = v
                .get("meaning")
                .and_then(|m| m.as_str())
                .unwrap_or_default();
            let from = v.get("from").and_then(|m| m.as_str()).unwrap_or_default();
            let level = match (is_error, v.get("level").and_then(|l| l.as_str())) {
                (true, None) => "Error",
                (false, None | Some("warning")) => "Warning",
                (false, Some("info")) => "Info",
                (_, Some(l)) => return Err(format!("catalog: {code} has the level {l}")),
            };
            let explain = &explain[code.as_str()];
            writeln!(
                src,
                "    CatalogEntry {{ code: {module}::{}, category: {category}, meaning: {meaning:?}, from: {from:?}, level: Level::{level}, explain: {explain} }},",
                const_name(code)
            )
            .unwrap();
        }
        src.push_str("];\n\n");
    }
    rustfmt(root, &src)
}

/// The `[explain]` tables as Rust, by code: one for every code in use, and
/// `related` names such codes.
fn explanations(doc: &toml::Table) -> Result<BTreeMap<&str, String>, String> {
    let live = |s: &str| doc[s].as_table().into_iter().flatten();
    let all = live("errors").chain(live("warnings"));
    let live: BTreeSet<&str> = all
        .filter(|c| !retired(c.1))
        .map(|c| c.0.as_str())
        .collect();
    let tables = doc.get("explain").and_then(|e| e.as_table());
    let tables = tables.ok_or("catalog: no [explain]")?;
    if let Some(c) = tables.keys().find(|c| !live.contains(c.as_str())) {
        return Err(format!(
            "catalog: [explain] has {c}, which is no code in use"
        ));
    }
    let mut out = BTreeMap::new();
    for code in live.iter().copied() {
        let bad = |m: &str| format!("catalog: [explain.\"{code}\"] {m}");
        let t = tables.get(code).and_then(|t| t.as_table());
        let t = t.ok_or(bad("is missing"))?;
        let known = ["causes", "fix", "before", "after", "related", "details"];
        if let Some(k) = t.keys().find(|k| !known.contains(&k.as_str())) {
            return Err(bad(&format!("has the key {k}")));
        }
        let text = |k: &str| {
            t.get(k)
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .trim_end()
        };
        let list = |k: &str| -> Vec<&str> {
            let l = t.get(k).and_then(|v| v.as_array()).into_iter().flatten();
            l.filter_map(|v| v.as_str()).collect()
        };
        if text("fix").is_empty() {
            return Err(bad("has no fix"));
        }
        if let Some(r) = list("related").iter().find(|r| !live.contains(**r)) {
            return Err(bad(&format!("names {r}, which is no code in use")));
        }
        out.insert(
            code,
            format!(
                "Explain {{ causes: &{:?}, fix: {:?}, before: {:?}, after: {:?}, related: &{:?}, details: &{:?} }}",
                list("causes"),
                text("fix"),
                text("before"),
                text("after"),
                list("related"),
                list("details"),
            ),
        );
    }
    Ok(out)
}

/// The code stays in the catalog so that nobody uses it again, and nowhere
/// else.
fn retired(entry: &toml::Value) -> bool {
    entry.get("retired").and_then(|r| r.as_bool()) == Some(true)
}

fn check_code(code: &str) -> Result<(), String> {
    let ok = code.contains('.')
        && code.split('.').all(|p| {
            !p.is_empty()
                && p.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        });
    if ok {
        Ok(())
    } else {
        Err(format!(
            "catalog: code {code:?} is not <domain>.<name> in lower case"
        ))
    }
}

fn const_name(code: &str) -> String {
    code.replace('.', "_").to_ascii_uppercase()
}

fn camel(s: &str) -> String {
    s.split('_')
        .map(|w| {
            let mut c = w.chars();
            c.next()
                .map(|f| f.to_ascii_uppercase().to_string() + c.as_str())
                .unwrap_or_default()
        })
        .collect()
}

// ---------------------------------------------------------------- services

/// The `[services]` table of catalog.toml and the `x-services` block of
/// `schemas/msg/services/core/1.0.json` must list the same services with
/// the same versions (D-115). Not code generation, but checked on every
/// `gen` and `check`.
fn check_services(root: &Path) -> Result<(), String> {
    let cpath = root.join("catalog.toml");
    let text = std::fs::read_to_string(&cpath).map_err(|e| format!("{}: {e}", cpath.display()))?;
    let doc: toml::Table =
        toml::from_str(&text).map_err(|e| format!("{}: {e}", cpath.display()))?;
    let catalog = doc
        .get("services")
        .and_then(|v| v.as_table())
        .ok_or("catalog.toml: no [services]")?;
    let spath = root.join("schemas/msg/services/core/1.0.json");
    let text = std::fs::read_to_string(&spath).map_err(|e| format!("{}: {e}", spath.display()))?;
    let schema: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", spath.display()))?;
    let listed = schema
        .get("x-services")
        .and_then(|v| v.as_object())
        .ok_or("services schema: no x-services")?;
    for (name, entry) in listed {
        let version = entry.get("version").and_then(|v| v.as_str()).unwrap_or("");
        match catalog
            .get(name)
            .and_then(|c| c.get("version"))
            .and_then(|v| v.as_str())
        {
            Some(v) if v == version => {}
            Some(v) => {
                return Err(format!(
                    "catalog.toml: service {name} has version {v}, the schema says {version}"
                ));
            }
            None => {
                return Err(format!(
                    "catalog.toml: service {name} is missing from [services]"
                ));
            }
        }
        for key in ["params", "result"] {
            let r = entry.get(key).and_then(|v| v.as_str()).unwrap_or("");
            let def = r.strip_prefix("#/$defs/").unwrap_or("");
            if schema.pointer(&format!("/$defs/{def}")).is_none() {
                return Err(format!(
                    "services schema: {name}.{key} points at missing {r:?}"
                ));
            }
        }
    }
    for name in catalog.keys() {
        if !listed.contains_key(name) {
            return Err(format!(
                "catalog.toml: service {name} is not in the services schema"
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- schemas

fn gen_schema(root: &Path, spec: &SchemaSpec) -> Result<String, String> {
    let path = root.join("schemas").join(spec.file);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    // typify reads the draft-07 layout: `definitions` instead of `$defs`.
    to_draft07(&mut value);
    // With a default typify fills in the value, and what the file does not
    // say would no longer show. The code has the defaults of a problem.
    if spec.file.starts_with("problem/") {
        without_defaults(&mut value);
    }
    let root_schema: schemars::schema::RootSchema =
        serde_json::from_value(value).map_err(|e| format!("{}: {e}", spec.file))?;
    let mut space = typify::TypeSpace::new(&typify::TypeSpaceSettings::default());
    space
        .add_root_schema(root_schema)
        .map_err(|e| format!("{}: typify: {e}", spec.file))?;
    let tokens = space
        .to_stream()
        .map_err(|e| format!("{}: typify: {e}", spec.file))?;
    let src = format!("{HEADER}// Source: schemas/{}\n\n{}", spec.file, tokens);
    rustfmt(root, &src)
}

/// Takes the `default` of every property out.
fn without_defaults(v: &mut serde_json::Value) {
    match v {
        serde_json::Value::Object(map) => {
            if let Some(serde_json::Value::Object(props)) = map.get_mut("properties") {
                for p in props.values_mut().filter_map(|p| p.as_object_mut()) {
                    p.remove("default");
                }
            }
            map.values_mut().for_each(without_defaults);
        }
        serde_json::Value::Array(list) => list.iter_mut().for_each(without_defaults),
        _ => {}
    }
}

fn to_draft07(v: &mut serde_json::Value) {
    match v {
        serde_json::Value::Object(map) => {
            map.remove("$schema");
            map.remove("$id");
            if let Some(defs) = map.remove("$defs") {
                map.insert("definitions".into(), defs);
            }
            if let Some(serde_json::Value::String(r)) = map.get_mut("$ref")
                && let Some(rest) = r.strip_prefix("#/$defs/")
            {
                *r = format!("#/definitions/{rest}");
            }
            for (_, child) in map.iter_mut() {
                to_draft07(child);
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(to_draft07),
        _ => {}
    }
}

/// Formats Rust source with the repository's rustfmt.toml, so generated
/// files pass `cargo fmt --check`.
fn rustfmt(root: &Path, src: &str) -> Result<String, String> {
    let mut child = Command::new("rustfmt")
        .arg("--edition=2024")
        .arg("--config-path")
        .arg(root.join("rustfmt.toml"))
        .arg("--emit=stdout")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run rustfmt (rustup component add rustfmt): {e}"))?;
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(src.as_bytes())
        .map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!(
            "rustfmt failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    String::from_utf8(out.stdout).map_err(|e| e.to_string())
}

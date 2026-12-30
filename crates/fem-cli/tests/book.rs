//! The user guide in `docs/book`: its links lead somewhere, its TOML has
//! only keys that exist, its Python and C++ parse, and its command lines
//! name commands and options of this `fem`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::Value;

mod support;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Where the C++ examples find their headers.
const INCLUDES: [&str; 5] = [
    "sdk/cpp/include",
    "sdk/cpp/third_party/nlohmann/include",
    "sdk/cpp/third_party/mdspan/include",
    "crates/fem-host/include",
    "crates/fem-units-capi/include",
];
const REPO: &str = "https://github.com/justaskedwhy/fem-kernel/";

struct Block {
    /// `page.md:12`.
    at: String,
    page: String,
    lang: String,
    text: String,
}

struct Book {
    /// Page path from `src/`, and its text without code blocks.
    pages: BTreeMap<String, String>,
    blocks: Vec<Block>,
}

fn walk(dir: &Path, base: &Path, out: &mut Vec<(String, String)>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            walk(&p, base, out);
        } else if p.extension().is_some_and(|e| e == "md") {
            let name = p.strip_prefix(base).unwrap().to_str().unwrap().to_string();
            out.push((name, std::fs::read_to_string(&p).unwrap()));
        }
    }
}

fn book() -> Book {
    let src = root().join("docs/book/src");
    let mut files = Vec::new();
    walk(&src, &src, &mut files);
    let mut book = Book {
        pages: BTreeMap::new(),
        blocks: Vec::new(),
    };
    for (page, text) in files {
        let mut prose = String::new();
        let mut open: Option<Block> = None;
        for (n, line) in text.lines().enumerate() {
            match (line.trim_start().strip_prefix("```"), &mut open) {
                (Some(_), Some(_)) => book.blocks.extend(open.take()),
                (Some(lang), None) => {
                    open = Some(Block {
                        at: format!("{page}:{}", n + 1),
                        page: page.clone(),
                        lang: lang.to_string(),
                        text: String::new(),
                    });
                }
                (None, Some(b)) => match line.strip_prefix("{{#include ") {
                    Some(f) => {
                        let f = src.join(&page).with_file_name(f.trim_end_matches('}'));
                        b.text += &std::fs::read_to_string(&f)
                            .unwrap_or_else(|e| panic!("{page}: {}: {e}", f.display()));
                    }
                    None => b.text += &format!("{line}\n"),
                },
                (None, None) => prose += &format!("{line}\n"),
            }
        }
        assert!(open.is_none(), "{page} has a code block without an end");
        book.pages.insert(page, prose);
    }
    book
}

/// Link targets of a page: the `y` of `[x](y)`.
fn links(prose: &str) -> Vec<&str> {
    prose
        .split("](")
        .skip(1)
        .filter_map(|r| r.split(')').next())
        .collect()
}

/// The ids mdBook gives to the headings of a page.
fn anchors(prose: &str) -> BTreeSet<String> {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut out = BTreeSet::new();
    for h in prose.lines().filter(|l| l.starts_with('#')) {
        let id: String = h
            .trim_start_matches('#')
            .trim()
            .chars()
            .filter_map(|c| match c {
                c if c.is_alphanumeric() || c == '_' || c == '-' => Some(c.to_ascii_lowercase()),
                c if c.is_whitespace() => Some('-'),
                _ => None,
            })
            .collect();
        let n = seen.entry(id.clone()).or_default();
        out.insert(if *n == 0 { id } else { format!("{id}-{n}") });
        *n += 1;
    }
    out
}

fn join(page: &str, link: &str) -> String {
    let mut at = PathBuf::from(page);
    at.pop();
    for c in Path::new(link).components() {
        match c {
            Component::ParentDir => assert!(at.pop(), "{page}: {link} leaves the book"),
            Component::CurDir => {}
            c => at.push(c),
        }
    }
    at.to_str().unwrap().to_string()
}

fn finish(wrong: &[String]) {
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

#[test]
fn links_lead_somewhere() {
    let book = book();
    let mut wrong = Vec::new();
    for (page, prose) in &book.pages {
        for link in links(prose) {
            if let Some(rest) = link.strip_prefix(REPO) {
                let path = rest
                    .strip_prefix("tree/main/")
                    .or_else(|| rest.strip_prefix("blob/main/"));
                if path.is_some_and(|p| !root().join(p).exists()) {
                    wrong.push(format!("{page}: {link} is not in the repository"));
                }
                continue;
            }
            if link.starts_with("http") {
                continue;
            }
            let (file, anchor) = link.split_once('#').unwrap_or((link, ""));
            let to = if file.is_empty() {
                page.clone()
            } else {
                join(page, file)
            };
            match book.pages.get(&to) {
                None => wrong.push(format!("{page}: there is no page {link}")),
                Some(p) if !anchor.is_empty() && !anchors(p).contains(anchor) => {
                    wrong.push(format!("{page}: there is no heading for {link}"));
                }
                Some(_) => {}
            }
        }
    }
    let listed: BTreeSet<&str> = links(&book.pages["SUMMARY.md"]).into_iter().collect();
    for page in book.pages.keys().filter(|p| *p != "SUMMARY.md") {
        if !listed.contains(page.as_str()) {
            wrong.push(format!("{page} is not in the table of contents"));
        }
    }
    finish(&wrong);
}

/// What in `v` the schema has no place for. Missing keys are fine: most
/// blocks show a part of a file.
fn unknown(v: &Value, schema: &Value, all: &Value, at: &str) -> Vec<String> {
    if let Some(r) = schema["$ref"].as_str() {
        let to = all
            .pointer(r.trim_start_matches('#'))
            .expect("a definition");
        return unknown(v, to, all, at);
    }
    for key in ["oneOf", "anyOf"] {
        if let Some(any) = schema[key].as_array() {
            let mut tries: Vec<_> = any.iter().map(|s| unknown(v, s, all, at)).collect();
            tries.sort_by_key(Vec::len);
            return tries.swap_remove(0);
        }
    }
    let kinds: Vec<&str> = match &schema["type"] {
        Value::String(s) => vec![s],
        Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    let fits = |k: &&str| match *k {
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "boolean" => v.is_boolean(),
        "integer" => v.is_i64() || v.is_u64(),
        "number" => v.is_number(),
        _ => false,
    };
    if !kinds.is_empty() && !kinds.iter().any(fits) {
        return vec![format!("{at} is {v}, not {}", kinds.join(" or "))];
    }
    if let Some(e) = schema["enum"].as_array() {
        if !e.contains(v) {
            return vec![format!("{at} cannot be {v}")];
        }
    }
    match v {
        Value::Object(m) => m
            .iter()
            .flat_map(|(k, x)| {
                let at = format!("{at}.{k}");
                if let Some(s) = schema["properties"].get(k) {
                    return unknown(x, s, all, &at);
                }
                match &schema["additionalProperties"] {
                    Value::Bool(false) => vec![format!("there is no key {at}")],
                    s @ Value::Object(_) => unknown(x, s, all, &at),
                    _ => Vec::new(),
                }
            })
            .collect(),
        Value::Array(a) => a
            .iter()
            .flat_map(|x| unknown(x, &schema["items"], all, at))
            .collect(),
        _ => Vec::new(),
    }
}

#[test]
fn toml_has_only_keys_that_exist() {
    let read = |name: &str| -> Value {
        let p = root().join("schemas").join(format!("{name}.json"));
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    };
    let (problem, manifest) = (read("problem/1.0"), read("manifest/1.1"));
    let mut wrong = Vec::new();
    let mut seen = 0;
    for b in book().blocks.iter().filter(|b| b.lang == "toml") {
        seen += 1;
        let v: Value = match toml::from_str(&b.text) {
            Ok(v) => v,
            Err(e) => {
                wrong.push(format!("{}: {e}", b.at));
                continue;
            }
        };
        // The file of trusted signers has one table and no schema.
        let signers = v.get("signers").and_then(Value::as_object);
        if signers.is_some_and(|s| s.values().all(Value::is_string)) {
            continue;
        }
        let has = |k: &str| v.get(k).is_some();
        let is_manifest = ["module", "id", "storage", "conformance"]
            .into_iter()
            .any(has)
            || b.page.starts_with("writing/") && !has("schema");
        let schema = if is_manifest { &manifest } else { &problem };
        for w in unknown(&v, schema, schema, "") {
            wrong.push(format!("{}: {w}", b.at));
        }
    }
    assert!(seen > 20, "only {seen} blocks");
    finish(&wrong);
}

/// The same for the examples in `fem explain`: what it says to write is
/// right.
#[test]
fn examples_of_error_codes_have_only_keys_that_exist() {
    let read = |name: &str| -> Value {
        let p = root().join("schemas").join(format!("{name}.json"));
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    };
    let schemas = [read("problem/1.0"), read("manifest/1.1")];
    let mut wrong = Vec::new();
    let mut seen = 0;
    for e in fem_ids::ERRORS.iter().chain(fem_ids::WARNINGS) {
        let text = e.explain.after;
        // Some show a command or a line of a program.
        if !text
            .lines()
            .any(|l| l.starts_with('[') || l.contains(" = "))
        {
            continue;
        }
        seen += 1;
        match toml::from_str::<Value>(text) {
            Ok(v) => {
                let tries = schemas.iter().map(|s| unknown(&v, s, s, ""));
                let least = tries.min_by_key(Vec::len).unwrap();
                wrong.extend(least.iter().map(|w| format!("{}: {w}", e.code)));
            }
            Err(x) => wrong.push(format!("{}: {x}", e.code)),
        }
    }
    assert!(seen > 20, "only {seen} examples");
    finish(&wrong);
}

/// Every complete problem file of the guide runs, without an error or a
/// warning, and what its `[expect]` says is so. Pages that show the file of
/// an example leave that to the test of the example.
#[test]
fn problem_files_run() {
    let dir = tempfile::tempdir().unwrap();
    for e in std::fs::read_dir(root().join("docs/book/code")).unwrap() {
        let p = e.unwrap().path();
        std::fs::copy(&p, dir.path().join(p.file_name().unwrap())).unwrap();
    }
    let mut runs = Vec::new();
    for b in &book().blocks {
        let whole = b.text.contains("schema = \"fem.problem/1.0\"") && b.text.contains("[mesher]");
        if b.lang != "toml" || !whole || b.page.starts_with("examples/") {
            continue;
        }
        let name = format!("block{}.toml", runs.len());
        std::fs::write(dir.path().join(&name), &b.text).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_fem"))
            .args(["run", &name, "--out", &name[..name.len() - 5]])
            .current_dir(dir.path())
            .env("FEM_BUILTIN_MODULES", support::modules())
            .output()
            .unwrap();
        runs.push((b.at.clone(), run));
    }
    assert!(runs.len() >= 6, "only {} problem files", runs.len());
    let mut wrong = Vec::new();
    for (at, o) in runs {
        let said = String::from_utf8_lossy(&o.stdout) + String::from_utf8_lossy(&o.stderr);
        if !o.status.success() || !said.contains("errors 0, warnings 0") {
            wrong.push(format!("{at}:\n{said}"));
        }
    }
    finish(&wrong);
}

/// Feeds `text` to a program and gives what it complains about.
fn feed(mut c: Command, text: &str) -> Option<String> {
    let mut p = c
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("{c:?}: {e}"));
    p.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
    let o = p.wait_with_output().unwrap();
    (!o.status.success()).then(|| String::from_utf8_lossy(&o.stderr).into_owned())
}

#[test]
fn python_and_cpp_parse() {
    let mut wrong = Vec::new();
    for b in &book().blocks {
        let mut c;
        let mut text = b.text.clone();
        match b.lang.as_str() {
            "python" => {
                c = Command::new("python3");
                c.args(["-c", "import ast, sys; ast.parse(sys.stdin.read())"]);
            }
            // What the pages on the types show is built by sdk/test-templates.sh.
            "cpp" if b.page.starts_with("writing/") => {
                c = Command::new("c++");
                c.args(["-std=c++20", "-fsyntax-only", "-x", "c++"]);
                for dir in INCLUDES {
                    c.arg("-I").arg(root().join(dir));
                }
                c.args(["-DFEM_MODULE_FILE=\"\"", "-"]);
                if !text.contains("#include") {
                    text = format!("#include <fem/sdk.hpp>\n{text}");
                }
            }
            _ => continue,
        }
        if let Some(e) = feed(c, &text) {
            wrong.push(format!("{}: {e}", b.at));
        }
    }
    finish(&wrong);
}

/// Names and options of the command `path`, from its `--help`.
struct Help {
    commands: BTreeSet<String>,
    options: BTreeSet<String>,
    /// It takes something that is no command, such as a file.
    arguments: bool,
}

fn help(path: &[String]) -> Help {
    let o = Command::new(env!("CARGO_BIN_EXE_fem"))
        .args(path)
        .arg("--help")
        .output()
        .unwrap();
    assert!(o.status.success(), "fem {path:?} --help");
    let text = String::from_utf8(o.stdout).unwrap();
    let mut h = Help {
        commands: BTreeSet::new(),
        options: BTreeSet::new(),
        arguments: text.lines().any(|l| l == "Arguments:"),
    };
    let mut part = "";
    // A long help has empty lines between the options.
    for line in text.lines().filter(|l| !l.is_empty()) {
        if !line.starts_with(' ') {
            part = line;
            continue;
        }
        let words = line.split_whitespace().map(|w| w.trim_matches([',', '.']));
        match part {
            // `fem --help` lists its commands in groups.
            "Commands:" | "Start:" | "Run:" | "Modules:" | "Other:" => {
                h.commands.extend(words.take(1).map(str::to_string))
            }
            // The line begins with the names: `-v, --verbose...  More …`.
            "Options:" | "Global options:" => h.options.extend(
                words
                    .take(2)
                    .filter(|w| w.starts_with('-'))
                    .map(str::to_string),
            ),
            _ => {}
        }
    }
    h.commands.remove("help");
    h
}

/// Checks a command line that begins with `fem `.
fn command_line(line: &str) -> Option<String> {
    let mut path: Vec<String> = Vec::new();
    let mut h = help(&path);
    for w in line.split_whitespace().skip(1) {
        let w = w.trim_matches(['[', ']']);
        if w == "#" || w == "|" || w == "&&" {
            break;
        }
        if w.starts_with('-') {
            let name = w.split('=').next().unwrap_or(w);
            if !h.options.contains(name) {
                return Some(format!("`{line}`: there is no option {name}"));
            }
        } else if !h.commands.is_empty() {
            if !h.commands.contains(w) && h.arguments {
                break;
            }
            if !h.commands.contains(w) {
                return Some(format!("`{line}`: there is no command {w}"));
            }
            path.push(w.to_string());
            h = help(&path);
        }
    }
    None
}

#[test]
fn command_lines_exist() {
    let book = book();
    let mut lines: BTreeSet<(String, String)> = BTreeSet::new();
    for b in book.blocks.iter().filter(|b| b.lang == "sh") {
        for l in b.text.lines().filter(|l| l.starts_with("fem ")) {
            lines.insert((l.to_string(), b.at.clone()));
        }
    }
    for (page, prose) in &book.pages {
        for l in prose.split('`').skip(1).step_by(2) {
            if l.starts_with("fem ") && !l.contains("<command>") {
                lines.insert((l.to_string(), page.clone()));
            }
        }
    }
    assert!(lines.len() > 30, "only {} command lines", lines.len());
    let wrong: Vec<String> = lines
        .iter()
        .filter_map(|(l, at)| command_line(l).map(|e| format!("{at}: {e}")))
        .collect();
    finish(&wrong);
}

#[test]
fn the_page_on_commands_is_complete() {
    let page = std::fs::read_to_string(root().join("docs/book/src/reference/cli.md")).unwrap();
    let mut wrong = Vec::new();
    let mut open: Vec<Vec<String>> = vec![Vec::new()];
    while let Some(path) = open.pop() {
        let h = help(&path);
        for c in h.commands {
            let mut p = path.clone();
            p.push(c);
            if !page.contains(&format!("fem {}", p.join(" "))) {
                wrong.push(format!("fem {} is missing", p.join(" ")));
            }
            open.push(p);
        }
        for o in h.options.iter().filter(|o| o.starts_with("--")) {
            if !["--help", "--version"].contains(&o.as_str()) && !page.contains(o.as_str()) {
                wrong.push(format!("fem {} {o} is missing", path.join(" ")));
            }
        }
    }
    finish(&wrong);
}

/// The rows of the page on reference cells, from the cells themselves.
#[test]
fn reference_cells_are_those_of_the_kernel() {
    let reg = fem_mesh::RefCellRegistry::builtin();
    let page = &book().pages["writing/reference-cells.md"];
    let mut wrong = Vec::new();
    let mut row = |name: &str, items: Vec<String>| {
        let line = format!("| `{name}` | {} |", items.join(", "));
        if !page.lines().any(|l| l == line) {
            wrong.push(format!("writing/reference-cells.md has no line\n{line}"));
        }
    };
    let digits = |e: &[u8]| e.iter().map(|v| v.to_string()).collect::<String>();
    for name in ["line", "tri", "quad", "tet", "hex", "wedge", "pyramid"] {
        let cell = reg.get(reg.resolve(name).unwrap().0);
        let dim = usize::from(cell.dim);
        let point = |v: &[f64; 3]| {
            let x: Vec<String> = v[..dim].iter().map(f64::to_string).collect();
            format!("({})", x.join(", "))
        };
        row(name, cell.vertices.iter().map(point).collect());
        for d in 1..dim {
            let of = cell.sub_entities(d as u8).iter();
            row(name, of.map(|e| digits(e)).collect());
        }
    }
    // Vertices, edges, faces and inside of an element, as numbers in pxf-1.
    for (name, order) in [
        ("line", 2),
        ("line", 3),
        ("quad", 2),
        ("quad", 3),
        ("hex", 2),
    ] {
        let cell = reg.get(reg.resolve(name).unwrap().0);
        let layout = cell.layout(order).unwrap();
        let of = layout.entity_nodes.iter().flatten().flatten();
        let line = of.map(u16::to_string).collect();
        row(&format!("{name}` | `{order}"), line);
    }
    finish(&wrong);
}

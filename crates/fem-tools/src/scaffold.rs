//! `fem new`: a module project from the templates of an SDK.
//!
//! The templates belong to the SDKs, so a new module always fits the SDK it
//! is written with; this file only finds and fills them. A template folder
//! holds `common/` and one folder per module type. Both trees are copied,
//! with the marks `@id@`, `@package@`, `@class@` and `@type@` replaced in
//! file names and contents, `@manifest@` in `fem-module.toml` replaced by
//! the type's `manifest.toml`, and a leading `dot_` in a name turned into a
//! dot.

use std::path::{Path, PathBuf};
use std::process::Command;

use fem_ids::{ModuleId, codes};
use fem_schema::ErrorObject;

type Res<T> = Result<T, ErrorObject>;

/// The languages that have templates.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Language {
    Python,
    Cpp,
}

impl Language {
    /// Where the templates are below `sdk/` in the kernel's repository.
    fn in_checkout(self) -> &'static str {
        match self {
            Language::Python => "sdk/python/fem_sdk/templates",
            Language::Cpp => "sdk/cpp/templates",
        }
    }
}

/// What `fem new` was asked for.
#[derive(Clone, Debug)]
pub struct NewModule {
    pub language: Language,
    pub module_type: String,
    pub id: String,
    /// The folder to make (default: named after the id, in the current one).
    pub out: Option<PathBuf>,
    /// The template folder (default: the one of the installed SDK).
    pub templates: Option<PathBuf>,
}

/// Makes the project and returns its folder.
pub fn new_module(new: &NewModule) -> Res<PathBuf> {
    if !is_module_id(&new.id) {
        return Err(ErrorObject::new(
            codes::PLAN_PROBLEM,
            format!("{:?} is not a module id", new.id),
        )
        .with_hint(
            "it is <publisher>.<name> in lower-case letters, digits, _ and -, e.g. mylab.my_mesher",
        ));
    }
    let id = ModuleId::new(new.id.as_str());
    fem_host::check_module_id(&id)?;
    let templates = match &new.templates {
        Some(dir) => dir.clone(),
        None => find_templates(new.language)?,
    };
    let types = template_types(&templates)?;
    let ty = new.module_type.as_str();
    if !types.iter().any(|t| t == ty) {
        return Err(ErrorObject::new(
            codes::PLAN_PROBLEM,
            format!("no template for module type {ty:?}"),
        )
        .with_hint(format!("the types are {}", types.join(", "))));
    }

    let out = new
        .out
        .clone()
        .unwrap_or_else(|| PathBuf::from(id.as_str()));
    if out.symlink_metadata().is_ok() {
        return Err(ErrorObject::new(
            codes::PLAN_PROBLEM,
            format!("{} is already there", out.display()),
        )
        .with_hint("fem new never writes over files; name another folder with --out"));
    }
    let manifest = read(&templates.join(ty).join("manifest.toml"))?;
    let marks = [
        // First, because the text it brings in may have marks too.
        ("@manifest@", manifest.trim().to_owned()),
        ("@id@", id.as_str().to_owned()),
        // What [expect] calls its numbers.
        (
            "@name@",
            id.as_str().rsplit('.').next().unwrap_or("").to_owned(),
        ),
        ("@package@", package_name(id.as_str())),
        ("@class@", class_name(id.as_str())),
        ("@type@", ty.to_owned()),
        ("@examples@", in_examples(ty)),
        ("@use@", USE.to_owned()),
    ];
    copy_tree(&templates.join("common"), &out, &marks)?;
    copy_tree(&templates.join(ty), &out, &marks)?;
    show_use(&out)?;
    Ok(out)
}

/// The types without a place in any standard example: rung 5 has nothing to
/// test for them, and `fem test --examples` says so.
pub const NOT_IN_EXAMPLES: [&str; 3] = ["bc", "formulation", "monolithic"];

/// What the table of the rungs in the README says of the standard examples.
fn in_examples(ty: &str) -> String {
    match NOT_IN_EXAMPLES.contains(&ty) {
        true => format!(
            "nothing for this type: no standard example has a `{ty}` module. Its problem in \
             `[[conformance.cases]]` and problems of your own take their place"
        ),
        false => "the standard examples with this module in them".into(),
    }
}

/// Stands for the lines of a problem file until the manifest can be read.
const USE: &str = "<how to use it>";

/// Puts what a problem file says to use this module into its README: the
/// same as in `fem modules show`.
fn show_use(module: &Path) -> Res<()> {
    let path = module.join("README.md");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Ok(());
    };
    if !text.contains(USE) {
        return Ok(());
    }
    let rec = fem_host::load_module(module, fem_host::Origin::Extra)?;
    let text = text.replace(USE, crate::show::example(&rec).trim_end());
    std::fs::write(&path, text).map_err(|e| io("write", &path, &e))
}

/// The pattern of the manifest schema: two or more parts between dots.
fn is_module_id(id: &str) -> bool {
    let part = |p: &str| {
        !p.is_empty()
            && p.bytes()
                .all(|c| matches!(c, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
    };
    id.contains('.') && id.split('.').all(part)
}

/// The module types that a template folder has.
pub fn template_types(templates: &Path) -> Res<Vec<String>> {
    let mut types: Vec<String> = entries(templates)?
        .into_iter()
        .filter(|p| p.join("manifest.toml").is_file())
        .filter_map(|p| Some(p.file_name()?.to_str()?.to_owned()))
        .collect();
    types.sort();
    Ok(types)
}

/// The templates of the installed SDK: the Python package that `python3`
/// finds, or the C++ SDK in `CMAKE_PREFIX_PATH` or a usual prefix. After
/// that, those of the source checkout this program was built in.
pub(crate) fn find_templates(language: Language) -> Res<PathBuf> {
    let installed = match language {
        Language::Python => python_package(),
        Language::Cpp => cpp_prefixes()
            .into_iter()
            .map(|p| p.join("share/FemSDK/templates"))
            .find(|p| p.is_dir()),
    };
    let checkout = || {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors()
            .map(|a| a.join(language.in_checkout()))
            .find(|p| p.is_dir())
    };
    installed.or_else(checkout).ok_or_else(|| {
        let (what, hint) = match language {
            Language::Python => (
                "the Python SDK is not installed for python3",
                "install fem-sdk in the active environment, or name its template folder with --templates",
            ),
            Language::Cpp => (
                "the C++ SDK was not found",
                "put the folder it is installed in into CMAKE_PREFIX_PATH, or name its template folder with --templates",
            ),
        };
        ErrorObject::new(codes::PLAN_PROBLEM, what).with_hint(hint)
    })
}

/// Looks the package up without importing it. The current folder is left
/// out of the search.
fn python_package() -> Option<PathBuf> {
    const FIND: &str = "import sys; sys.path = [p for p in sys.path if p]
import importlib.util
s = importlib.util.find_spec('fem_sdk')
print(s.submodule_search_locations[0] if s else '')";
    let out = Command::new("python3").args(["-c", FIND]).output().ok()?;
    let package = String::from_utf8(out.stdout).ok()?;
    let dir = Path::new(package.trim_end_matches('\n')).join("templates");
    (dir.is_absolute() && dir.is_dir()).then_some(dir)
}

fn cpp_prefixes() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("CMAKE_PREFIX_PATH")
        .map(|v| std::env::split_paths(&v).collect())
        .unwrap_or_default();
    // <prefix>/bin/fem
    let exe = std::env::current_exe().ok();
    dirs.extend(exe.and_then(|e| Some(e.parent()?.parent()?.to_path_buf())));
    dirs.extend(["/usr/local", "/opt/homebrew", "/usr"].map(PathBuf::from));
    dirs
}

/// A name for the package or library: the whole id, so that a module called
/// `mylab.json` does not hide the `json` of its language.
fn package_name(id: &str) -> String {
    let name: String = id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if name.starts_with(|c: char| c.is_ascii_digit()) {
        format!("m{name}")
    } else {
        name
    }
}

/// `mylab.my-integrator` gives `MyIntegrator`.
fn class_name(id: &str) -> String {
    let name = id.rsplit('.').next().unwrap_or(id);
    let camel: String = name
        .split(['-', '_'])
        .map(|word| {
            let mut c = word.chars();
            c.next()
                .map(|first| first.to_ascii_uppercase().to_string() + c.as_str())
                .unwrap_or_default()
        })
        .collect();
    if camel.starts_with(|c: char| c.is_ascii_alphabetic()) {
        camel
    } else {
        format!("Module{camel}")
    }
}

fn fill(text: &str, marks: &[(&str, String)]) -> String {
    marks
        .iter()
        .fold(text.to_owned(), |t, (mark, value)| t.replace(mark, value))
}

fn copy_tree(from: &Path, to: &Path, marks: &[(&str, String)]) -> Res<()> {
    std::fs::create_dir_all(to).map_err(|e| io("make", to, &e))?;
    for path in entries(from)? {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name == "manifest.toml" || name == "__pycache__" {
            continue;
        }
        let name = fill(name, marks);
        let target = match name.strip_prefix("dot_") {
            Some(rest) => to.join(format!(".{rest}")),
            None => to.join(&name),
        };
        if path.is_dir() {
            copy_tree(&path, &target, marks)?;
        } else {
            std::fs::write(&target, fill(&read(&path)?, marks))
                .map_err(|e| io("write", &target, &e))?;
        }
    }
    Ok(())
}

fn entries(dir: &Path) -> Res<Vec<PathBuf>> {
    std::fs::read_dir(dir)
        .and_then(|rd| rd.map(|e| e.map(|e| e.path())).collect())
        .map_err(|e| io("read", dir, &e))
}

fn read(path: &Path) -> Res<String> {
    std::fs::read_to_string(path).map_err(|e| io("read", path, &e))
}

fn io(verb: &str, path: &Path, e: &std::io::Error) -> ErrorObject {
    ErrorObject::new(
        codes::PLAN_PROBLEM,
        format!("cannot {verb} {}: {e}", path.display()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sdk(language: Language) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(language.in_checkout())
    }

    fn new(language: Language, ty: &str, id: &str, out: PathBuf) -> Res<PathBuf> {
        new_module(&NewModule {
            language,
            module_type: ty.into(),
            id: id.into(),
            out: Some(out),
            templates: Some(sdk(language)),
        })
    }

    #[test]
    fn names() {
        assert_eq!(package_name("mylab.my-solver"), "mylab_my_solver");
        assert_eq!(package_name("3d.mesher"), "m3d_mesher");
        assert_eq!(class_name("mylab.my-big_solver"), "MyBigSolver");
        assert_eq!(class_name("mylab.2nd"), "Module2nd");
    }

    /// Every interface has a template in both languages, and what comes out
    /// is a module the registry takes, with no mark left. That it builds and
    /// passes its test is checked by `sdk/test-templates.sh`.
    #[test]
    fn every_type_in_both_languages() {
        let mut types: Vec<String> = crate::tools::schema_files()
            .into_iter()
            .filter_map(|(p, _)| Some(p.strip_prefix("iface/")?.split_once('/')?.0.to_owned()))
            .collect();
        // Fills no stage, so it has no interface (D-147).
        types.push("provider".into());
        types.sort();
        types.dedup();
        assert_eq!(types.len(), 15, "{types:?}");

        for language in [Language::Python, Language::Cpp] {
            assert_eq!(template_types(&sdk(language)).unwrap(), types);
            let tmp = tempfile::tempdir().unwrap();
            for ty in &types {
                let id = format!("mylab.my-{ty}");
                let dir = new(language, ty, &id, tmp.path().join(ty)).unwrap();
                assert_no_marks(&dir);
                assert!(dir.join(".gitignore").is_file());
                let a = read(&sdk(Language::Python).join(ty).join("manifest.toml")).unwrap();
                let b = read(&sdk(Language::Cpp).join(ty).join("manifest.toml")).unwrap();
                assert_eq!(a, b, "{ty}: one manifest for both languages");
                // The README shows the table of the problem file the type goes
                // into; an element is no `use` of its own (B6).
                let readme = read(&dir.join("README.md")).unwrap();
                let table = match ty.as_str() {
                    "element" | "quadrature" | "function_space" => {
                        format!("[fields.u]\nspace = {{ {ty} = \"{id}@")
                    }
                    "linalg" => format!("[linalg.default]\nuse = \"{id}@"),
                    "formulation" => format!("[equations]\nuse = \"{id}@"),
                    "provider" => format!("[hooks.output.interpolate]\nuse = \"{id}@"),
                    _ => format!("use = \"{id}@"),
                };
                assert!(readme.contains(&table), "{ty}: {readme}");
                assert!(readme.contains(&format!("fem modules add {id}")), "{ty}");
            }
            let path = fem_host::SearchPath::of_project(tmp.path(), &[tmp.path().into()], true);
            let found = fem_host::Registry::scan(&path).unwrap();
            assert_eq!(found.modules().count(), 15);
        }
    }

    fn assert_no_marks(dir: &Path) {
        for p in entries(dir).unwrap() {
            assert!(!p.to_str().unwrap().contains('@'), "{}", p.display());
            if p.is_dir() {
                assert_no_marks(&p);
                continue;
            }
            let text = read(&p).unwrap();
            for mark in [
                "@id@",
                "@package@",
                "@class@",
                "@type@",
                "@manifest@",
                "@use@",
                USE,
            ] {
                assert!(!text.contains(mark), "{mark} in {}", p.display());
            }
        }
    }

    #[test]
    fn refusals() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("m");
        let code = |r: Res<PathBuf>| r.unwrap_err().code.to_string();
        for id in ["fem.mine", "ext.mine"] {
            let r = new(Language::Python, "bc", id, out.clone());
            assert_eq!(code(r), codes::REGISTRY_ID_RESERVED.as_str());
        }
        for (ty, id) in [
            ("bc", "noname"),
            ("bc", "My.Lab"),
            ("nothing", "a.b"),
            ("common", "a.b"),
        ] {
            let r = new(Language::Python, ty, id, out.clone());
            assert_eq!(code(r), codes::PLAN_PROBLEM.as_str());
        }
        assert!(!out.exists());

        std::fs::create_dir(&out).unwrap();
        std::fs::write(out.join("mine"), "x").unwrap();
        let r = new(Language::Cpp, "bc", "a.b", out.clone());
        assert_eq!(code(r), codes::PLAN_PROBLEM.as_str());
        assert_eq!(entries(&out).unwrap().len(), 1);
    }
}

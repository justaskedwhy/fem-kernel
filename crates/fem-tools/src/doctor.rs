//! `fem doctor`: what of the installation is there, and what to do about
//! what is not.

use std::path::{Path, PathBuf};

use fem_host::ModuleRecord;

use crate::scaffold::{Language, find_templates};
use crate::tools::ModulesScope;

/// How one part of the installation is.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Health {
    /// It is there.
    Ok,
    /// Not there; only some commands need it.
    Missing,
    /// Not there, and no problem runs without it.
    Bad,
}

impl Health {
    /// `ok`, `missing` or `BAD`.
    pub fn name(self) -> &'static str {
        match self {
            Health::Ok => "ok",
            Health::Missing => "missing",
            Health::Bad => "BAD",
        }
    }
}

/// One line of `fem doctor`.
#[derive(Clone, Debug)]
pub struct Finding {
    /// What was looked for.
    pub what: &'static str,
    /// How it is.
    pub health: Health,
    /// What was found.
    pub found: String,
    /// What to do about it; empty when all is well.
    pub fix: String,
}

impl Finding {
    fn ok(what: &'static str, found: impl Into<String>) -> Finding {
        Finding {
            what,
            health: Health::Ok,
            found: found.into(),
            fix: String::new(),
        }
    }

    fn not(what: &'static str, health: Health, found: impl Into<String>, fix: &str) -> Finding {
        Finding {
            what,
            health,
            found: found.into(),
            fix: fix.into(),
        }
    }
}

/// The program `name` in `PATH`, or itself when it is a path.
fn program(name: &Path) -> Option<PathBuf> {
    if name.components().count() > 1 {
        return name.is_file().then(|| name.to_path_buf());
    }
    let dirs = std::env::var_os("PATH")?;
    std::env::split_paths(&dirs)
        .map(|d| d.join(name))
        .find(|p| p.is_file())
}

fn fem() -> Finding {
    let exe = std::env::current_exe().unwrap_or_default();
    let found = format!("{} at {}", env!("CARGO_PKG_VERSION"), exe.display());
    let same = |p: PathBuf| {
        let whole = |p: &Path| std::fs::canonicalize(p).ok();
        whole(&p) == whole(&exe)
    };
    match program(Path::new("fem")) {
        Some(p) if same(p.clone()) => Finding::ok("fem", found),
        Some(p) => {
            let other = format!("{found}; `fem` alone starts {}", p.display());
            Finding::not(
                "fem",
                Health::Missing,
                other,
                "put the folder of this fem first in PATH",
            )
        }
        None => Finding::not(
            "fem",
            Health::Missing,
            format!("{found}, which is not in PATH"),
            "add its folder to PATH, so that `fem` alone starts it",
        ),
    }
}

/// Whether one of the module's drivers can start here.
fn starts(m: &ModuleRecord) -> bool {
    m.drivers().iter().any(|d| match &d.library {
        Some(l) => m.root.join(l).is_file(),
        None => d.command.first().is_some_and(|c| {
            let c = Path::new(c);
            m.root.join(c).is_file() || program(c).is_some()
        }),
    })
}

fn modules(scope: &ModulesScope) -> Vec<Finding> {
    const BUILD: &str = "build the reference modules next to fem: \
                         cargo xtask modules --release (in the kernel's repository)";
    let reg = match scope.registry() {
        Ok(r) => r,
        Err(all) => {
            let one = |e: fem_schema::ErrorObject| {
                let fix = e.hint.unwrap_or_else(|| {
                    format!("correct or remove it; see fem explain {}", e.code.as_str())
                });
                Finding::not("modules", Health::Bad, e.message, &fix)
            };
            return all.into_iter().map(one).collect();
        }
    };
    let all: Vec<&ModuleRecord> = reg.modules().collect();
    if all.is_empty() {
        return vec![Finding::not("modules", Health::Bad, "none", BUILD)];
    }
    let mut out = vec![Finding::ok(
        "modules",
        format!("{} installed (fem modules list)", all.len()),
    )];
    for ty in ["mesher", "linalg"] {
        let fits = |m: &&&ModuleRecord| m.module_type() == ty && starts(m);
        if all.iter().find(fits).is_none() {
            let found = format!("no {ty} that starts, which nearly every problem needs");
            out.push(Finding::not("modules", Health::Bad, found, BUILD));
        }
    }
    for m in all.iter().filter(|m| !starts(m)) {
        let found = format!("{} cannot start: its program is not there", m.label());
        let fix = format!("build it; its folder is {}", m.root.display());
        out.push(Finding::not("modules", Health::Missing, found, &fix));
    }
    out
}

/// A file written and read back, so that a broken library shows.
fn hdf5() -> Finding {
    let version = fem_pxf::hdf5::library_version();
    let works = || -> Result<(), String> {
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let file = dir.path().join("doctor.h5");
        fem_pxf::hdf5::append_all(&[], &file)
            .and_then(|()| fem_pxf::hdf5::mark(&file, "doctor", "ok"))
            .map_err(|e| e.to_string())
    };
    match works() {
        Ok(()) => Finding::ok("HDF5", version),
        Err(e) => Finding::not(
            "HDF5",
            Health::Bad,
            format!("{version}: {e}"),
            "check that the temporary folder (TMPDIR) can be written to",
        ),
    }
}

fn sdk(what: &'static str, language: Language, fix: &str) -> Finding {
    match find_templates(language) {
        Ok(dir) => Finding::ok(what, dir.parent().unwrap_or(&dir).display().to_string()),
        Err(e) => Finding::not(what, Health::Missing, e.message, fix),
    }
}

fn paraview() -> Finding {
    let name = std::env::var_os("FEM_PARAVIEW").unwrap_or_else(|| "paraview".into());
    match program(Path::new(&name)) {
        Some(p) => Finding::ok("ParaView", p.display().to_string()),
        None => Finding::not(
            "ParaView",
            Health::Missing,
            format!("no program {}", name.to_string_lossy()),
            "for `fem view`: install ParaView 5.12 or later, or set FEM_PARAVIEW to its program",
        ),
    }
}

/// Everything `fem doctor` looks at.
pub fn doctor(scope: &ModulesScope) -> Vec<Finding> {
    let mut all = vec![fem()];
    all.extend(modules(scope));
    all.push(hdf5());
    all.push(sdk(
        "Python SDK",
        Language::Python,
        "to write modules in Python: pip install ./sdk/python (in the kernel's repository)",
    ));
    all.push(sdk(
        "C++ SDK",
        Language::Cpp,
        "to write modules in C++: install sdk/cpp with CMake and set CMAKE_PREFIX_PATH",
    ));
    all.push(paraview());
    all
}

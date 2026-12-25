//! Builds a C++ module that comes as source, for `fem modules add`.

use std::path::{Path, PathBuf};
use std::process::Command;

use fem_host::ModuleRecord;
use fem_ids::codes;
use fem_schema::ErrorObject;
use fem_schema::generated::manifest::DriverTier;

type Res<T> = Result<T, ErrorObject>;

/// Lines of a failed build that the error shows.
const TAIL: usize = 15;

/// The files the manifest runs or loads that are in the module's folder: the
/// library of a T2 driver, a program named with a `/`.
pub fn products(rec: &ModuleRecord) -> Vec<PathBuf> {
    let drivers = rec.manifest.entry.driver.iter();
    let files = drivers.filter_map(|d| match d.tier {
        DriverTier::T2 => d.library.clone(),
        _ => d.command.first().filter(|c| c.contains('/')).cloned(),
    });
    let own = files.map(PathBuf::from).filter(|f| f.is_relative());
    own.collect()
}

/// Does the module have a CMake project whose products are not there yet?
pub fn is_needed(rec: &ModuleRecord) -> bool {
    let all = products(rec);
    rec.root.join("CMakeLists.txt").is_file() && all.iter().any(|f| !rec.root.join(f).exists())
}

/// Builds the module in a temporary folder and gives what belongs in the
/// installed copy: every product, and the shared libraries next to it. The
/// rest of a build names the folder it was made in, so it stays out.
pub fn build(rec: &ModuleRecord) -> Res<Built> {
    let products = products(rec);
    let bad = |m: String| {
        let e = ErrorObject::new(codes::PLAN_PROBLEM, m).with_module(rec.id.as_str());
        e.with_hint(
            "a C++ module needs CMake 3.24, a C++20 compiler and the FEM C++ SDK; when the SDK is in a folder of its own, set CMAKE_PREFIX_PATH to it",
        )
    };
    let work = tempfile::tempdir().map_err(|e| bad(e.to_string()))?;
    let first = products.iter().find_map(|p| p.parent());
    let first = first.filter(|p| !p.as_os_str().is_empty());
    let out = work.path().join(first.unwrap_or(Path::new("build")));
    let source = std::path::absolute(&rec.root).map_err(|e| bad(e.to_string()))?;
    let jobs = std::thread::available_parallelism().map_or(1, usize::from);
    run(Command::new("cmake")
        .arg("-S")
        .arg(&source)
        .arg("-B")
        .arg(&out)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg("-DBUILD_TESTING=OFF")
        .arg("-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON"))
    .and_then(|()| {
        let mut make = Command::new("cmake");
        run(make.arg("--build").arg(&out).args([
            "--config",
            "Release",
            "--parallel",
            &jobs.to_string(),
        ]))
    })
    .map_err(|e| bad(format!("{} does not build; {e}", rec.label())))?;
    let mut files = Vec::new();
    for p in &products {
        if !work.path().join(p).is_file() {
            return Err(bad(format!(
                "the build of {} made no {}; the manifest names it",
                rec.label(),
                p.display()
            )));
        }
        files.push(p.clone());
        let folder = p.parent().unwrap_or(Path::new(""));
        let beside = std::fs::read_dir(work.path().join(folder)).map_err(|e| bad(e.to_string()))?;
        for f in beside.flatten() {
            let name = f.file_name().to_string_lossy().into_owned();
            let shared =
                [".so", ".dylib"].iter().any(|e| name.ends_with(e)) || name.contains(".so.");
            if shared && f.path().is_file() {
                files.push(folder.join(name));
            }
        }
    }
    files.sort();
    files.dedup();
    Ok(Built { work, files })
}

/// What a build made; the folder goes when it is dropped.
pub struct Built {
    work: tempfile::TempDir,
    /// Relative to the module's folder.
    pub files: Vec<PathBuf>,
}

impl Built {
    /// Copies the products into an installed module and notes them there, so
    /// that the hash of the module stays that of its sources (D-144).
    pub fn copy_to(&self, module: &Path) -> std::io::Result<()> {
        for f in &self.files {
            let to = module.join(f);
            if let Some(p) = to.parent() {
                std::fs::create_dir_all(p)?;
            }
            std::fs::copy(self.work.path().join(f), to)?;
        }
        fem_host::registry::record_built(module, &self.files)
    }
}

/// Runs a program; the error has the last lines of what it said.
fn run(c: &mut Command) -> Result<(), String> {
    let o = c.output().map_err(|e| format!("cmake: {e}"))?;
    if o.status.success() {
        return Ok(());
    }
    let said = [o.stdout, o.stderr].concat();
    let said = String::from_utf8_lossy(&said);
    let lines: Vec<&str> = said.lines().filter(|l| !l.trim().is_empty()).collect();
    let tail = &lines[lines.len().saturating_sub(TAIL)..];
    Err(format!("cmake says:\n{}", tail.join("\n")))
}

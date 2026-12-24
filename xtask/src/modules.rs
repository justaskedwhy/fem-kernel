//! `cargo xtask modules`: builds every reference module and lays out one
//! folder per module (manifest, library and the
//! data of its conformance cases) in `target/share/fem/modules`,
//! where a `fem` binary in `target/<profile>` looks for the modules it
//! ships with.

use std::path::{Path, PathBuf};
use std::process::Command;

/// One module: its folder in `modules/` and its cargo package.
struct Source {
    dir: PathBuf,
    package: String,
}

fn sources(root: &Path) -> Result<Vec<Source>, String> {
    let list = root.join("modules");
    let mut out = Vec::new();
    for e in std::fs::read_dir(&list).map_err(|e| format!("{}: {e}", list.display()))? {
        let dir = e.map_err(|e| e.to_string())?.path();
        let manifest = dir.join("Cargo.toml");
        if !dir.join("fem-module.toml").exists() || !manifest.exists() {
            continue;
        }
        let text = std::fs::read_to_string(&manifest).map_err(|e| e.to_string())?;
        let doc: toml::Table = text
            .parse()
            .map_err(|e| format!("{}: {e}", manifest.display()))?;
        let package = doc["package"]["name"]
            .as_str()
            .ok_or("a package without a name")?
            .to_string();
        out.push(Source { dir, package });
    }
    out.sort_by(|a, b| a.package.cmp(&b.package));
    Ok(out)
}

/// Builds and stages; gives the folder that holds the modules.
pub fn stage(root: &Path, args: &[String]) -> Result<PathBuf, String> {
    let (mut release, mut out) = (false, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--release" => release = true,
            "--out" => out = Some(PathBuf::from(it.next().ok_or("--out needs a folder")?)),
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target"));
    let out = out.unwrap_or_else(|| target.join("share/fem/modules"));
    let list = sources(root)?;
    let mut cmd = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.current_dir(root).args(["build", "--locked", "--lib"]);
    for s in &list {
        cmd.args(["-p", &s.package]);
    }
    if release {
        cmd.arg("--release");
    }
    if !cmd.status().map_err(|e| e.to_string())?.success() {
        return Err("the reference modules do not build".into());
    }
    let built = target.join(if release { "release" } else { "debug" });
    let (prefix, suffix) = (std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
    for s in &list {
        let name = s.dir.file_name().ok_or("a module folder without a name")?;
        let to = out.join(name);
        std::fs::create_dir_all(&to).map_err(|e| format!("{}: {e}", to.display()))?;
        let lib = format!("{prefix}{}{suffix}", s.package.replace('-', "_"));
        for (from, file) in [
            (s.dir.join("fem-module.toml"), "fem-module.toml"),
            (built.join(&lib), lib.as_str()),
        ] {
            replace(&from, &to.join(file))?;
        }
        // Problems and data `fem conform` tests it with.
        let cases = s.dir.join("conformance");
        if cases.is_dir() {
            let to = to.join("conformance");
            let io = |e: std::io::Error| format!("{}: {e}", to.display());
            std::fs::create_dir_all(&to).map_err(io)?;
            for e in std::fs::read_dir(&cases).map_err(io)? {
                let from = e.map_err(io)?.path();
                let name = from.file_name().ok_or("a file without a name")?;
                replace(&from, &to.join(name))?;
            }
        }
    }
    Ok(out)
}

/// Copies next to the target, then renames: a running `fem` may have the
/// old library mapped.
fn replace(from: &Path, to: &Path) -> Result<(), String> {
    let tmp = to.with_extension(format!("tmp{}", std::process::id()));
    std::fs::copy(from, &tmp).map_err(|e| format!("{}: {e}", from.display()))?;
    std::fs::rename(&tmp, to).map_err(|e| format!("{}: {e}", to.display()))
}

//! What the end-to-end tests share.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The staged reference modules, built once per test run.
pub fn modules() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("modules");
        let out = Command::new(env!("CARGO"))
            .current_dir(root())
            .args(["xtask", "modules", "--out"])
            .arg(&dir)
            .output()
            .expect("cargo runs");
        assert!(
            out.status.success(),
            "cargo xtask modules: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        dir
    })
}

pub fn text(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

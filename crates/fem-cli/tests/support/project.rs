//! A project with test modules next to the reference modules.
#![allow(dead_code)] // not every test file uses all of it

use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;

use super::{modules, root, text};

const TEST: &str = env!("CARGO_BIN_EXE_fem-cli-test-module");

/// A project folder with test modules.
pub struct Project(tempfile::TempDir);

impl Project {
    pub fn new() -> Project {
        Project(tempfile::tempdir().expect("a folder"))
    }

    /// Adds the test module under an id; `extra` ends its manifest.
    pub fn module(self, id: &str, ty: &str, extra: &str) -> Project {
        let dir = self.0.path().join("modules").join(id);
        std::fs::create_dir_all(&dir).unwrap();
        let t = format!(
            "manifest_version = 1\n[module]\nid = \"{id}\"\nversion = \"0.1.0\"\ntype = \"{ty}\"\n\
             license = \"Apache-2.0\"\n[interface]\nimplements = [\"{ty}/1\"]\n\
             [[entry.driver]]\ntier = \"T1\"\ncommand = [\"{TEST}\", \"t1\"]\n{extra}"
        );
        std::fs::write(dir.join("fem-module.toml"), t).unwrap();
        self
    }

    pub fn path(&self) -> &Path {
        self.0.path()
    }

    pub fn fem(&self, name: &str, problem: &str, args: &[&str]) -> Output {
        let file = self.path().join(format!("{name}.toml"));
        std::fs::write(&file, problem).unwrap();
        Command::new(env!("CARGO_BIN_EXE_fem"))
            .env("FEM_BUILTIN_MODULES", modules())
            .args(["run", "--dev", "--out", name, "--project"])
            .arg(self.path())
            .arg(&file)
            .args(args)
            .output()
            .expect("fem runs")
    }

    /// `fem` with these arguments in the project, whose settings are its own.
    pub fn command(&self, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_fem"));
        c.env("FEM_BUILTIN_MODULES", modules())
            .env("HOME", self.path())
            .current_dir(self.path())
            .args(args);
        c
    }

    /// `fem check` of a problem.
    pub fn check(&self, problem: &str) -> Output {
        std::fs::write(self.path().join("checked.toml"), problem).unwrap();
        let mut c = self.command(&["check", "checked.toml", "--dev"]);
        c.output().expect("fem runs")
    }

    /// What `fem` with these arguments prints; it must succeed.
    pub fn cli(&self, args: &[&str]) -> String {
        let o = self.command(args).output().expect("fem runs");
        assert!(o.status.success(), "{args:?}:\n{}", text(&o));
        text(&o)
    }

    /// The last output of a run whose name begins with `name`, a field or
    /// a field at the nodes (`u_nodes`).
    pub fn field(&self, run: &str, name: &str) -> Vec<f64> {
        let path = self.path().join("runs").join(run).join("results.h5");
        let names = fem_pxf::hdf5::names(&path).unwrap();
        let own =
            |n: &&String| n.trim_end_matches(|c: char| c.is_ascii_digit()) == format!("{name}_");
        let last = names.iter().rfind(own);
        let last = last.unwrap_or_else(|| panic!("no {name} among {names:?}"));
        let a = fem_shm::Allocator::new(std::sync::Arc::new(fem_shm::NoopHook));
        let o = fem_pxf::hdf5::read_named(&path, Some(last), &a).unwrap();
        o.array("values").unwrap().to_vec().unwrap()
    }

    /// Runs a problem that must succeed; gives its report.
    pub fn run(&self, name: &str, problem: &str) -> Value {
        let o = self.fem(name, problem, &[]);
        assert!(o.status.success(), "{name}:\n{}", text(&o));
        let r = self.path().join("runs").join(name).join("report.json");
        serde_json::from_slice(&std::fs::read(r).unwrap()).unwrap()
    }

    /// Runs a problem that must fail; gives what it said.
    pub fn refused(&self, name: &str, problem: &str) -> String {
        let o = self.fem(name, problem, &[]);
        // Its folder, so that a test can refuse several problems.
        let _ = std::fs::remove_dir_all(self.path().join("runs").join(name));
        assert!(!o.status.success(), "{name} ran:\n{}", text(&o));
        text(&o)
    }
}

pub fn example(file: &str) -> String {
    std::fs::read_to_string(root().join("examples").join(file)).unwrap()
}

/// `text` with one part replaced, which must be there.
pub fn with(text: &str, old: &str, new: &str) -> String {
    assert!(text.contains(old), "no {old:?} in the problem");
    text.replace(old, new)
}

//! What this computer knows about modules (D-105, D-169): the contents that
//! were tested or accepted here, and which content a version had when it was
//! first added.
//!
//! A `modules.lock` travels with a project, so whoever wrote a module can
//! also write there that it passed the tests. This list stays at home:
//! `~/.fem/known-modules`, one line for every fact,
//! `<hash> <id@version> <how>`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use fem_ids::codes;
use fem_schema::ErrorObject;

use crate::registry::{ModuleRecord, home_dir};

/// The file, below the home folder.
pub const KNOWN_MODULES: &str = ".fem/known-modules";

/// Why a content may run here.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Trust {
    /// It passed the conformance tests on this computer.
    Tested,
    /// The user said so: `fem modules trust`.
    Accepted,
    /// A signer whom the user trusts tested it (D-116).
    Attested,
}

impl Trust {
    fn as_str(self) -> &'static str {
        match self {
            Trust::Tested => "tested",
            Trust::Accepted => "accepted",
            Trust::Attested => "attested",
        }
    }
}

/// The word of the lines about versions; those let nothing run.
const ADDED: &str = "added";

/// The list `~/.fem/known-modules`.
#[derive(Clone, Debug, Default)]
pub struct KnownModules {
    path: Option<PathBuf>,
    trusted: BTreeSet<String>,
    versions: BTreeMap<String, String>,
}

impl KnownModules {
    /// Reads the list at `path`; a missing file is an empty list, and a line
    /// that this kernel does not understand lets nothing run.
    pub fn load(path: &Path) -> KnownModules {
        let mut known = KnownModules {
            path: Some(path.to_path_buf()),
            ..KnownModules::default()
        };
        for line in std::fs::read_to_string(path).unwrap_or_default().lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            if let [hash, label, how] = words[..] {
                known.note(hash, label, how);
            }
        }
        known
    }

    /// The user's list. Without a home folder it is empty and stays so.
    pub fn user() -> KnownModules {
        match home_dir() {
            Some(h) => KnownModules::load(&h.join(KNOWN_MODULES)),
            None => KnownModules::default(),
        }
    }

    /// Whether the line is new.
    fn note(&mut self, hash: &str, label: &str, how: &str) -> bool {
        match how {
            // The first one counts.
            ADDED if self.versions.contains_key(label) => false,
            ADDED => {
                self.versions.insert(label.into(), hash.into());
                true
            }
            "tested" | "accepted" | "attested" => self.trusted.insert(hash.into()),
            _ => false,
        }
    }

    fn add(&mut self, hash: &str, label: &str, how: &str) -> Result<(), ErrorObject> {
        if !self.note(hash, label, how) {
            return Ok(());
        }
        let Some(path) = &self.path else {
            let m = "there is no home folder to keep the list of known modules in";
            return Err(ErrorObject::new(codes::PXF_IO, m).with_hint("set HOME"));
        };
        // One write at the end of the file, for others that add at the same
        // time.
        let write = || {
            if let Some(d) = path.parent() {
                std::fs::create_dir_all(d)?;
            }
            let mut o = std::fs::OpenOptions::new();
            let mut f = o.create(true).append(true).open(path)?;
            f.write_all(format!("{hash} {label} {how}\n").as_bytes())
        };
        write().map_err(|e| ErrorObject::new(codes::PXF_IO, format!("{}: {e}", path.display())))
    }

    /// May these files run here?
    pub fn trusts(&self, rec: &ModuleRecord) -> bool {
        self.trusted.contains(&rec.run_hash.to_hex())
    }

    /// Lets the module run on this computer as it is now.
    pub fn trust(&mut self, rec: &ModuleRecord, how: Trust) -> Result<(), ErrorObject> {
        self.add(&rec.run_hash.to_hex(), &rec.label(), how.as_str())
    }

    /// Refuses a module whose version was added here before with other
    /// content (`registry.version_reused`).
    pub fn check_version(&self, rec: &ModuleRecord) -> Result<(), ErrorObject> {
        let (label, hash) = (rec.label(), rec.hash.to_hex());
        match self.versions.get(&label) {
            Some(h) if *h != hash => Err(ErrorObject::new(
                codes::REGISTRY_VERSION_REUSED,
                format!(
                    "{label} was added on this computer before with other content (hash {}, now {}); a changed module needs a new version",
                    h.get(..12).unwrap_or(h),
                    &hash[..12]
                ),
            )
            .with_module(rec.id.as_str())
            .with_hint(format!(
                "raise the version in its fem-module.toml; while you work on the module, run it from its own folder with `--module-dir {} --dev`",
                rec.root.display()
            ))),
            _ => Ok(()),
        }
    }

    /// Notes which content this version has.
    pub fn record_version(&mut self, rec: &ModuleRecord) -> Result<(), ErrorObject> {
        self.add(&rec.hash.to_hex(), &rec.label(), ADDED)
    }
}

//! Attestations (D-016, D-116): a signed conformance result that travels
//! with a module, so that a lab can take over the result of someone it
//! trusts in place of running the tests again.
//!
//! `fem modules attest` signs the report of the last `fem conform`. Whoever
//! adds the module takes the result over when the key is in their
//! `~/.fem/trusted-signers.toml`, which only they write:
//!
//! ```toml
//! [signers]
//! "Example lab" = "<public key, hex>"
//! ```

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use fem_host::registry::{ATTESTATION_FILE, CONFORMANCE_SUITE, home_dir};
use fem_host::{KnownModules, ModuleRecord, Origin, Trust};
use fem_ids::codes;
use fem_schema::generated::lock::LockedModuleConformance;
use fem_schema::{Attestation, ConformanceReport, ErrorObject};
use ring::signature::{ED25519, Ed25519KeyPair, KeyPair, UnparsedPublicKey};
use serde_json::{Value, json};

use crate::conformance::{CONFORMANCE_DIR, loosened, module_folder, reached};
use crate::tools::{ModulesScope, Res};

/// The keys a person trusts, below their home folder.
pub const TRUSTED: &str = ".fem/trusted-signers.toml";

fn bad(m: String) -> ErrorObject {
    ErrorObject::new(codes::HOST_NOT_CONFORMANT, m)
}

fn io(p: &Path, e: std::io::Error) -> ErrorObject {
    ErrorObject::new(codes::PXF_IO, format!("{}: {e}", p.display()))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    let s = s.trim();
    let two = |k: usize| u8::from_str_radix(s.get(k..k + 2)?, 16).ok();
    let even = s.len() % 2 == 0;
    even.then(|| (0..s.len()).step_by(2).map(two).collect())?
}

/// What is signed: the document without its signature, with sorted keys.
fn signed_bytes(a: &Value) -> Vec<u8> {
    let mut a = a.clone();
    if let Some(m) = a.as_object_mut() {
        m.remove("signature");
    }
    serde_json::to_vec(&fem_pxf::canonical_json(&a)).unwrap_or_default()
}

/// Reads the private key, or makes one that only its owner can read.
fn key_pair(path: &Path, new: bool) -> Res<Ed25519KeyPair> {
    let broken = || bad(format!("{} is not a key of this program", path.display()));
    if new {
        let rng = ring::rand::SystemRandom::new();
        let made = Ed25519KeyPair::generate_pkcs8(&rng).map_err(|_| broken())?;
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let mut f = o.open(path).map_err(|e| io(path, e))?;
        writeln!(f, "{}", hex(made.as_ref())).map_err(|e| io(path, e))?;
    }
    let text = std::fs::read_to_string(path).map_err(|e| {
        let e = io(path, e);
        e.with_hint("--new-key makes a key in this file; keep it to yourself")
    })?;
    let der = unhex(&text).ok_or_else(broken)?;
    Ed25519KeyPair::from_pkcs8(&der).map_err(|_| broken())
}

/// The report of the last `fem conform` on exactly these files.
fn report_of(scope: &ModulesScope, m: &ModuleRecord) -> Res<(ConformanceReport, &'static str)> {
    let file = format!("{}@{}.json", m.id, m.version);
    let path = scope.project.join(CONFORMANCE_DIR).join(file);
    let run = |why: String| {
        bad(why).with_hint(format!(
            "run `fem conform {} --level strict` first, from this project folder",
            m.root.display()
        ))
    };
    let text = std::fs::read_to_string(&path)
        .map_err(|_| run(format!("there is no conformance report of {}", m.label())))?;
    let r: ConformanceReport = fem_schema::from_json(&text)
        .map_err(|e| ErrorObject::new(e.code(), format!("{}: {e}", path.display())))?;
    if *r.module.tree_hash != m.hash.to_hex() {
        let why = format!("the files of {} changed since they were tested", m.label());
        return Err(run(why));
    }
    match reached(&r) {
        Some(level) => Ok((r, level)),
        None => Err(run(format!("{} did not pass the tests", m.label()))),
    }
}

/// `fem modules attest`: writes `attestation.json` into the module's folder.
/// Gives the file and the public key.
pub fn modules_attest(
    scope: &ModulesScope,
    module: &str,
    key: &Path,
    signer: &str,
    new_key: bool,
) -> Res<(PathBuf, String)> {
    let m = fem_host::load_module(&module_folder(scope, module)?, Origin::Extra)?;
    let (report, level) = report_of(scope, &m)?;
    let pair = key_pair(key, new_key)?;
    let public = hex(pair.public_key().as_ref());
    let mut a = json!({
        "attestation_version": 1, "module": m.id.as_str(), "version": m.version.to_string(),
        "tree_hash": m.hash.to_hex(), "suite": report.suite, "level": level, "loosened": loosened(&report),
        "signer": signer, "signed": report.started, "key": public,
    });
    a["signature"] = json!(hex(pair.sign(&signed_bytes(&a)).as_ref()));
    let own: Attestation = fem_schema::from_value(a.clone())
        .map_err(|e| ErrorObject::new(e.code(), format!("attestation: {e}")))?;
    let path = m.root.join(ATTESTATION_FILE);
    let text = serde_json::to_string_pretty(&own).unwrap_or_default() + "\n";
    std::fs::write(&path, text).map_err(|e| io(&path, e))?;
    Ok((path, public))
}

/// What an attestation is worth here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Attested {
    /// There is none.
    None,
    /// It counts: a signer of `~/.fem/trusted-signers.toml`, by the name
    /// given there, the level and how many tolerances were loosened for it.
    Trusted(String, String, u64),
    /// Signed as it should be, by someone who is not in that file: name and
    /// key.
    Unknown(String, String),
    /// It does not fit the files, or the signature is wrong: why.
    Wrong(String),
}

fn trusted() -> BTreeMap<String, String> {
    let path = home_dir().map(|h| h.join(TRUSTED));
    let text = path.and_then(|p| std::fs::read_to_string(p).ok());
    let t: toml::Table = text.and_then(|t| t.parse().ok()).unwrap_or_default();
    let all = t.get("signers").and_then(|s| s.as_table());
    let all = all.into_iter().flatten();
    all.filter_map(|(k, v)| Some((v.as_str()?.trim().to_lowercase(), k.clone())))
        .collect()
}

/// Looks at the `attestation.json` of a module.
pub fn attested(m: &ModuleRecord) -> Attested {
    let Ok(text) = std::fs::read_to_string(m.root.join(ATTESTATION_FILE)) else {
        return Attested::None;
    };
    let a: Attestation = match fem_schema::from_json(&text) {
        Ok(a) => a,
        Err(e) => return Attested::Wrong(e.to_string()),
    };
    let value: Value = serde_json::from_str(&text).unwrap_or_default();
    let (key, sig) = (unhex(&a.key), unhex(&a.signature));
    let (key, sig) = (key.unwrap_or_default(), sig.unwrap_or_default());
    let key = UnparsedPublicKey::new(&ED25519, key);
    if key.verify(&signed_bytes(&value), &sig).is_err() {
        return Attested::Wrong("the signature does not fit".into());
    }
    if *a.module != *m.id.as_str()
        || a.version != m.version.to_string()
        || *a.tree_hash != m.hash.to_hex()
    {
        return Attested::Wrong("it is for other files than these".into());
    }
    let major = |v: &str| v.split('.').next().map(str::to_string);
    if major(&a.suite) != major(CONFORMANCE_SUITE) {
        return Attested::Wrong(format!(
            "it is for version {} of the tests, this kernel has {CONFORMANCE_SUITE}",
            a.suite
        ));
    }
    match trusted().get(a.key.as_str()) {
        Some(name) => Attested::Trusted(name.clone(), a.level.to_string(), a.loosened.unwrap_or(0)),
        None => Attested::Unknown(a.signer.to_string(), a.key.to_string()),
    }
}

/// Takes the result of a trusted signer over into `modules.lock` for the
/// installed module `id`; the tests need not run then.
pub fn accept_attestation(scope: &ModulesScope, id: &str) -> Res<Attested> {
    let m = crate::show::find(scope, id)?;
    let what = attested(&m);
    if let Attested::Trusted(name, level, loosened) = &what {
        let mut lock = scope.lock()?;
        let c: LockedModuleConformance = serde_json::from_value(json!({
            "kernel_api": fem_host::KERNEL_API, "suite": CONFORMANCE_SUITE, "level": level, "loosened": loosened,
            "passed": true, "tree_hash": m.hash.to_hex(), "attested_by": name,
        }))
        .map_err(|e| ErrorObject::new(codes::SCHEMA_INVALID, format!("lock record: {e}")))?;
        lock.pin(&m);
        lock.set_conformance(&m.id, c);
        lock.save(&scope.lock_path())?;
        KnownModules::user().trust(&m, Trust::Attested)?;
    }
    Ok(what)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_breaks_the_signature() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("key");
        let pair = key_pair(&file, true).unwrap();
        assert_eq!(
            key_pair(&file, false).unwrap().public_key().as_ref(),
            pair.public_key().as_ref()
        );
        assert!(key_pair(&file, true).is_err(), "a key is never overwritten");
        let mut a = json!({"b": 1, "a": "x", "signature": "not part of it"});
        let sig = pair.sign(&signed_bytes(&a));
        let key = UnparsedPublicKey::new(&ED25519, pair.public_key().as_ref());
        a["signature"] = json!("something else");
        assert!(key.verify(&signed_bytes(&a), sig.as_ref()).is_ok());
        a["b"] = json!(2);
        assert!(key.verify(&signed_bytes(&a), sig.as_ref()).is_err());
    }

    #[test]
    fn hex_there_and_back() {
        assert_eq!(unhex(&hex(&[0, 255, 16])), Some(vec![0, 255, 16]));
        assert_eq!(unhex("0"), None);
        assert_eq!(unhex("zz"), None);
        assert_eq!(unhex("é1"), None);
    }
}

//! `fem modules info`: a module as something installed: where it is from,
//! whether it may run, what it runs on, and its own errors. What it computes
//! is `fem modules show`.

use std::fmt::Write;

use fem_host::{KnownModules, LockState, Origin, UpdatePolicy, check_lock};
use serde_json::{Value, json};

use crate::attest::{Attested, attested};
use crate::show::find;
use crate::tools::{ModulesScope, Res};

/// The same for scripts.
pub fn info_json(scope: &ModulesScope, id: &str) -> Res<Value> {
    let m = find(scope, id)?;
    let lock = scope.lock()?;
    let entry = lock.get(&m.id);
    let state = match check_lock(&lock, &m, UpdatePolicy::Locked) {
        _ if m.origin == Origin::Builtin => "part of the kernel".to_string(),
        _ if m.stale_build => "the source changed after the build".into(),
        Ok(LockState::Ok) if !KnownModules::user().trusts(&m) => {
            format!(
                "ok, but not accepted on this computer: `fem modules trust {}`",
                m.id
            )
        }
        Ok(LockState::Ok) => "ok".into(),
        Ok(LockState::Unpinned) => "not in modules.lock".into(),
        Ok(LockState::NotConformant) => "pinned, but it did not pass the conformance tests".into(),
        Err(e) => e.message,
    };
    let attestation = match attested(&m) {
        Attested::None => Value::Null,
        Attested::Trusted(name, level, loosened) => {
            json!({"signer": name, "level": level, "loosened": loosened, "trusted": true})
        }
        Attested::Unknown(name, key) => json!({"signer": name, "key": key, "trusted": false}),
        Attested::Wrong(why) => json!({"wrong": why}),
    };
    let man = &m.manifest;
    let provides = man.provides.iter();
    let services = provides.clone().flat_map(|p| &p.service).map(|s| {
        json!({"name": s.name.to_string(), "version": s.version, "pure": s.pure == Some(true),
               "cost": s.cost.map(|c| c.to_string())})
    });
    let hooks = provides.clone().flat_map(|p| &p.hook);
    let drivers = m
        .drivers()
        .iter()
        .map(|d| json!({"tier": d.tier.to_string(), "command": d.command, "library": d.library}));
    Ok(json!({
        "module": m.id.as_str(), "version": m.version.to_string(), "type": m.module_type(),
        "license": m.license, "authors": man.module.authors, "folder": m.root,
        "found_in": format!("{:?}", m.origin).to_lowercase(),
        "hash": m.hash.to_hex(), "built": m.built, "lock": state,
        "source": entry.and_then(|e| e.source.as_ref()),
        "conformance": entry.and_then(|e| e.conformance.as_ref()),
        "attestation": attestation,
        "interfaces": man.interface.implements, "kernel_api": man.interface.kernel_api,
        "drivers": drivers.collect::<Vec<_>>(),
        "asks_for": fem_host::services::requires_of(&m),
        "services": services.collect::<Vec<_>>(),
        "hooks": hooks.map(|h| h.name.to_string()).collect::<Vec<_>>(),
        "operators": m.operators().map(|o| o.id).collect::<Vec<_>>(),
        "deterministic": m.capability("deterministic") != Some(&json!(false)),
        "memory_hint": man.memory.as_ref().and_then(|x| x.hint.as_ref()),
        "tests": man.tests,
        "errors": man.error,
    }))
}

/// `fem modules info <id>`.
pub fn info_text(scope: &ModulesScope, id: &str) -> Res<String> {
    let v = info_json(scope, id)?;
    let text = |v: &Value| match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        v => v.to_string(),
    };
    let list = |v: &Value| {
        let all = v.as_array().into_iter().flatten().map(text);
        all.collect::<Vec<_>>().join(", ")
    };
    let mut out = String::new();
    let mut line = |label: &str, v: String| {
        if !v.is_empty() {
            let _ = writeln!(out, "{label:<13} {v}");
        }
    };
    line(
        "module",
        format!("{}@{}", text(&v["module"]), text(&v["version"])),
    );
    line("type", text(&v["type"]));
    line("license", text(&v["license"]));
    line("authors", list(&v["authors"]));
    line(
        "folder",
        format!("{} ({})", text(&v["folder"]), text(&v["found_in"])),
    );
    let s = &v["source"];
    if s.is_object() {
        line(
            "source",
            format!("git+{}, commit {}", text(&s["git"]), text(&s["commit"])),
        );
    }
    line("hash", text(&v["hash"]));
    line("built here", list(&v["built"]));
    line("lock", text(&v["lock"]));
    let c = &v["conformance"];
    if c.is_object() {
        let verdict = if c["passed"] == true {
            "passed"
        } else {
            "failed"
        };
        let mut t = format!(
            "{verdict} {}, suite {}",
            text(&c["level"]),
            text(&c["suite"])
        );
        if let Some(by) = c["attested_by"].as_str() {
            let _ = write!(t, ", as {by} attests");
        }
        line("conformance", t);
    }
    let a = &v["attestation"];
    line(
        "attestation",
        match a["wrong"].as_str() {
            _ if a.is_null() => String::new(),
            Some(why) => format!("does not count: {why}"),
            None if a["trusted"] == true => {
                format!(
                    "{} by {}, whom you trust",
                    text(&a["level"]),
                    text(&a["signer"])
                )
            }
            None => format!(
                "by {}, not in ~/{} (key {})",
                text(&a["signer"]),
                crate::attest::TRUSTED,
                text(&a["key"])
            ),
        },
    );
    line("implements", list(&v["interfaces"]));
    line("kernel api", text(&v["kernel_api"]));
    for d in v["drivers"].as_array().into_iter().flatten() {
        let how = match list(&d["command"]) {
            c if c.is_empty() => text(&d["library"]),
            c => c.replace(", ", " "),
        };
        line("runs as", format!("{} {how}", text(&d["tier"])));
    }
    line("asks for", list(&v["asks_for"]));
    for s in v["services"].as_array().into_iter().flatten() {
        let mut t = format!("{} {}", text(&s["name"]), text(&s["version"]));
        if s["pure"] == true {
            t += ", pure";
        }
        if let Some(c) = s["cost"].as_str() {
            t += &format!(", {c}");
        }
        line("service", t);
    }
    line("hooks", list(&v["hooks"]));
    line("operators", list(&v["operators"]));
    if v["deterministic"] == false {
        line(
            "results",
            "may differ from run to run (deterministic = false)".into(),
        );
    }
    line("memory hint", text(&v["memory_hint"]));
    let t = &v["tests"];
    line("tests", text(&t["conformance"]));
    line("own tests", list(&t["extra"]));
    let errors = v["errors"].as_array().cloned().unwrap_or_default();
    if errors.is_empty() {
        out += "errors        none of its own\n";
        return Ok(out);
    }
    out += "errors of its own (fem explain <code>)\n";
    for e in &errors {
        let _ = writeln!(
            out,
            "  {:<32}  {:<18}  {}",
            text(&e["code"]),
            text(&e["category"]),
            text(&e["meaning"])
        );
    }
    Ok(out)
}

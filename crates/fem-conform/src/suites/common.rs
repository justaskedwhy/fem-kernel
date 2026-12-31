//! The ten tests every module takes (D-116).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use fem_host::{CallSpec, Host, Tier};
use fem_ids::{Category, category_of, codes};
use fem_schema::generated::iface::CapabilityType;
use fem_schema::{ErrorObject, iface};
use fem_units::Unit;
use serde_json::{Map, Value, json};

use crate::ctx::{
    Case, Ctx, R, Record, Rig, Sample, contract, ensure, fail, innermost, is_leak, skip,
};
use crate::{Level, Test, always, problems};

/// `conform.common.*`.
pub const TESTS: &[Test] = &[
    Test {
        id: "conform.common.001",
        purpose: "The answer to initialize names the module, its version and its interface",
        level: Level::Basic,
        needs: always,
        expects: codes::SCHEMA_INVALID,
        causes: "The answer lacks a field, or was not updated together with fem-module.toml. The SDKs fill it in from the manifest.",
        run: descriptor,
    },
    Test {
        id: "conform.common.002",
        purpose: "Every capability in the manifest is known and has a value in range",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "A misspelt key in [capabilities], or a value the interface does not know. The docs of the module type list them.",
        run: capabilities,
    },
    Test {
        id: "conform.common.003",
        purpose: "Unknown methods and malformed params are refused with an error object",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "The module answers a method it does not know, or a param of the wrong type makes it crash or is taken as if it were right.",
        run: refusals,
    },
    Test {
        id: "conform.common.004",
        purpose: "Every error the module returns is one of the error catalog",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "A code that is not in the catalog, or a category that is not the one of its code. `fem conform --list` prints no codes; the reference in the user guide does.",
        run: errors,
    },
    Test {
        id: "conform.common.005",
        purpose: "A cancelled call ends within the grace period and shutdown within its own",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "A long loop that never asks whether the call was cancelled, or threads and files that keep the process alive after shutdown.",
        run: cancel,
    },
    Test {
        id: "conform.common.006",
        purpose: "No lease stays open after a call",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "lease.acquire without lease.release on some way out of the function, usually on an error.",
        run: leases,
    },
    Test {
        id: "conform.common.007",
        purpose: "Outputs have the units that [ports] in the manifest declares",
        level: Level::Basic,
        needs: declares_units,
        expects: codes::HOST_PORT_UNITS,
        causes: "The unit is missing on the array, or it is written in another scale: the kernel never converts values.",
        run: units,
    },
    Test {
        id: "conform.common.008",
        purpose: "The same inputs give the same bytes",
        level: Level::Basic,
        needs: deterministic,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "A sum over threads in the order they finish, a random start vector without a fixed seed, or iteration over a hash map. A module that cannot help it says deterministic = false.",
        run: determinism,
    },
    Test {
        id: "conform.common.009",
        purpose: "Every service the module calls is in its [requires.services]",
        level: Level::Basic,
        needs: always,
        expects: codes::HOST_SERVICE_MISSING,
        causes: "A service call was added without its line in the manifest.",
        run: services,
    },
    Test {
        id: "conform.common.010",
        purpose: "The case's problem has its known answer",
        level: Level::Strict,
        needs: answer_here,
        expects: codes::EXPECT_FAILED,
        causes: "A result that keeps to the interface and is wrong; or [expect] in the problem of [[conformance.cases]] has the wrong value.",
        run: answer,
    },
];

fn answer_here(cx: &Ctx) -> Result<(), String> {
    match cx.module.module_type().as_str() {
        ty @ ("postprocessor" | "monolithic" | "bc") => {
            Err(format!("a test of the type {ty} does this"))
        }
        _ => Ok(()),
    }
}

/// The problem of a case with the module in its slot.
fn own_problem(cx: &Ctx, case: &Case) -> R<Option<toml::Table>> {
    if case.problem.is_none() {
        return Ok(None);
    }
    let ty = cx.module.module_type();
    let mut p = cx.problem(case)?;
    if !p.contains_key("expect") {
        return Ok(None);
    }
    if ty == "formulation" {
        return Ok(Some(super::formulation::answering(cx, case, p)));
    }
    let op = if p.contains_key("eigen") {
        "eigen"
    } else {
        "solve"
    };
    let module = cx.reference();
    match problems::fill(&mut p, &ty, &module, &case.params, op) {
        true => Ok(Some(p)),
        false => contract(format!(
            "[expect] in the problem of the case cannot be checked: the problem has no place for \
             a module of type {ty}"
        )),
    }
}

fn answer(cx: &mut Ctx) -> R {
    super::answers(cx, own_problem)
}

/// A program of tier T0 knows no protocol: it runs one operation, and its exit
/// code says whether it could.
fn files_only(rig: &Rig) -> bool {
    let i = rig.host.instance(rig.id);
    i.is_some_and(|i| i.tier() == Tier::T0)
}

fn descriptor(cx: &mut Ctx) -> R {
    let params = cx.cases[0].params.clone();
    let rig = cx.rig(&params)?;
    if files_only(&rig) {
        cx.done(rig);
        return skip("a T0 program is started for its operations only");
    }
    let calls = cx.calls();
    let Some(Ok(r)) = calls.first().map(|c| &c.outcome) else {
        return contract("no answer to initialize");
    };
    let v = &r.result;
    let m = &cx.module;
    for (key, want) in [
        ("module", m.id.to_string()),
        ("version", m.version.to_string()),
    ] {
        if v[key].as_str() != Some(&want) {
            let e = format!("initialize: {key} is {}, the manifest says {want}", v[key]);
            return fail(codes::SCHEMA_INVALID, e);
        }
    }
    let api = v["kernel_api"].as_str().unwrap_or_default();
    if api.split('.').next() != fem_host::KERNEL_API.split('.').next() {
        let e = format!("initialize: kernel_api is {}", v["kernel_api"]);
        return fail(codes::SCHEMA_UNSUPPORTED_VERSION, e);
    }
    if let Some(i) = v["interface"].as_str() {
        let own = i.split(['/', '@']).next();
        if own != Some(m.module_type().as_str()) {
            let e = format!(
                "initialize: interface is {i}, the module is a {}",
                m.module_type()
            );
            return fail(codes::SCHEMA_INVALID, e);
        }
    }
    // It may narrow the capabilities of the manifest, never widen them.
    for (k, v) in v["capabilities"].as_object().into_iter().flatten() {
        let wider = match (v, m.capability(k)) {
            (Value::Array(a), Some(Value::Array(b))) => a.iter().any(|x| !b.contains(x)),
            (Value::Bool(a), b) => *a && b != Some(&Value::Bool(true)),
            _ => false,
        };
        if wider {
            return contract(format!(
                "initialize claims {k} = {v}, more than the manifest"
            ));
        }
    }
    cx.done(rig);
    Ok(())
}

/// Keys every module may have on top of those of its interface.
const HOST_KEYS: [(&str, Kind); 3] = [
    ("stateful", Kind::Is(CapabilityType::Bool)),
    ("cancel_grace_s", Kind::Seconds),
    ("shutdown_grace_s", Kind::Seconds),
];

#[derive(Copy, Clone)]
enum Kind {
    Is(CapabilityType),
    Seconds,
}

fn capabilities(cx: &mut Ctx) -> R {
    let ty = cx.module.module_type();
    // A provider has no interface, and so no capabilities of its own.
    let own = iface::descriptor(&ty).map(|i| i.capabilities.clone());
    let of_type = own.unwrap_or_default();
    for (key, v) in &cx.module.manifest.capabilities {
        let own = HOST_KEYS.iter().find(|(k, _)| k == key);
        let (kind, values) = match (of_type.get(key), own) {
            (Some(c), _) => (Kind::Is(c.type_), c.values.clone()),
            (None, Some((_, t))) => (*t, vec![]),
            (None, None) => {
                let known: Vec<&str> = of_type.keys().map(String::as_str).collect();
                let known = known.join(", ");
                return contract(format!("{ty} has no capability {key}; it has {known}"));
            }
        };
        let text = |v: &Value| {
            v.as_str()
                .is_some_and(|s| values.is_empty() || values.iter().any(|x| x == s))
        };
        let list = |f: &dyn Fn(&Value) -> bool| v.as_array().is_some_and(|a| a.iter().all(f));
        let ok = match kind {
            Kind::Seconds => v.as_f64().is_some_and(|n| n >= 0.0),
            Kind::Is(CapabilityType::Bool) => v.is_boolean(),
            Kind::Is(CapabilityType::Int) => v.as_i64().is_some_and(|n| n >= 0),
            Kind::Is(CapabilityType::String | CapabilityType::Enum) => text(v),
            Kind::Is(CapabilityType::StringXx | CapabilityType::EnumXx) => list(&text),
            Kind::Is(CapabilityType::IntXx) => list(&|x| x.as_i64().is_some_and(|n| n >= 0)),
            Kind::Is(CapabilityType::Table) => v.is_object() || v.is_string(),
        };
        let kind = match kind {
            Kind::Is(k) => k.to_string(),
            Kind::Seconds => "seconds".into(),
        };
        ensure(ok, || {
            let of = match values.is_empty() {
                true => kind,
                false => format!("{kind} of {}", values.join(", ")),
            };
            format!("capability {key} = {v} is not a value of its type ({of})")
        })?;
    }
    Ok(())
}

/// The first operation of the sample with the params the module had then.
fn first_run(s: &Sample) -> R<(Map<String, Value>, Record)> {
    let mut params = Map::new();
    for c in &s.calls {
        match c.method.as_str() {
            "configure" => params = c.params.clone(),
            "run" => return Ok((params, c.clone())),
            _ => {}
        }
    }
    contract("the test problems never called the module")
}

/// The scalar params of an operation, each with a value of the wrong type.
fn malformed(ty: &str, op: &str) -> Vec<(String, Value)> {
    let Some(o) = crate::ctx::operation(ty, op) else {
        return vec![];
    };
    let mut v: Vec<(String, Value)> = Vec::new();
    for (k, t) in &o.params {
        let t = t.to_string();
        match t.trim_end_matches('?') {
            "number" | "int" => v.push((k.clone(), json!("not a number"))),
            "string" | "string[]" => v.push((k.clone(), json!({"not": "text"}))),
            _ => {}
        }
    }
    for (k, t) in o.inputs.iter().flat_map(|p| p.iter()) {
        if t.to_string() == "Params" {
            v.push((k.clone(), json!(5)));
        }
    }
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

fn refusals(cx: &mut Ctx) -> R {
    let s = cx.sample()?;
    let (params, good) = first_run(&s)?;
    let rig = cx.rig(&params)?;
    let t0 = files_only(&rig);
    let unknown = CallSpec {
        method: "no_such_method".into(),
        ..CallSpec::default()
    };
    for spec in [unknown, CallSpec::run("no_such_operation")] {
        let what = spec.operation.clone().unwrap_or(spec.method.clone());
        match rig.host.call(rig.id, spec) {
            Ok(_) => return contract(format!("the module answers {what} as if it had it")),
            Err(_) if t0 => {}
            Err(e) => {
                let e = innermost(&e);
                if e.code.as_str() != codes::MODULE_NOT_IMPLEMENTED.0 {
                    return contract(format!(
                        "{what} is refused with {} ({}), not {}",
                        e.code.as_str(),
                        e.message,
                        codes::MODULE_NOT_IMPLEMENTED.0
                    ));
                }
            }
        }
    }
    let op = good.name().to_string();
    for (key, bad) in malformed(&cx.module.module_type(), &op) {
        // An optional param the kernel left out is still a param.
        let mut spec = good.spec();
        spec.params.insert(key.clone(), bad.clone());
        match rig.host.call(rig.id, spec) {
            Ok(_) => return contract(format!("{op} takes {key} = {bad} as if it were right")),
            Err(_) if t0 => {}
            Err(e) => {
                let inner = innermost(&e);
                let kind = inner.category();
                let named = inner.message.contains(&key)
                    || inner.location.is_some()
                    || format!("{:?}", inner.details).contains(&key);
                ensure(
                    matches!(kind, Category::InvalidParams | Category::InvalidInput) && named,
                    || {
                        format!(
                            "{op} with {key} = {bad} fails with {} ({}); a malformed param is an error of category invalid_params that names it",
                            inner.code.as_str(),
                            inner.message
                        )
                    },
                )?;
            }
        }
    }
    cx.done(rig);
    Ok(())
}

fn errors(cx: &mut Ctx) -> R {
    // The refusals make some errors; whether they are the right ones is
    // another test's business.
    let _ = refusals(cx);
    let s = cx.sample()?;
    let made = cx.calls();
    let all = s.calls.iter().chain(&made);
    for e in all.filter_map(|c| c.outcome.as_ref().err()) {
        let mut e = Some(e);
        while let Some(x) = e {
            let code = x.code.as_str();
            let known = super::cataloged(code);
            ensure(known, || {
                format!("{code} is not in the error catalog: {}", x.message)
            })?;
            // Codes that take the category of their cause have none.
            if let Some(c) = category_of(code) {
                ensure(
                    c == x.category() || code == codes::HOST_MODULE_ERROR.0,
                    || {
                        format!(
                            "{code} has category {:?}, the catalog says {c:?}",
                            x.category()
                        )
                    },
                )?;
            }
            e = x.cause.as_deref();
        }
    }
    Ok(())
}

fn grace(cx: &Ctx, key: &str, default: f64) -> Duration {
    let s = cx.module.capability(key).and_then(Value::as_f64);
    Duration::from_secs_f64(s.unwrap_or(default))
}

fn alive(host: &Host, id: fem_host::InstanceId) -> bool {
    let ping = CallSpec {
        method: "no_such_method".into(),
        ..CallSpec::default()
    };
    match host.call(id, ping) {
        Ok(_) => true,
        Err(e) => {
            let c = innermost(&e).code.as_str().to_string();
            !c.starts_with("transport.")
        }
    }
}

fn cancel(cx: &mut Ctx) -> R {
    let s = cx.sample()?;
    let (params, _) = first_run(&s)?;
    let flag = Arc::new(AtomicU8::new(0));
    let rig = cx.rig_with(&params, |hc| hc.cancel = Some(flag.clone()))?;
    flag.store(2, Ordering::Relaxed);
    let most = grace(cx, "cancel_grace_s", 2.0);
    let runs = s.calls.iter().filter(|c| c.method == "run");
    for c in runs.take(5) {
        let t = Instant::now();
        // It may end first, or fail for the state it lacks: only the time
        // counts.
        let _ = rig.host.call(rig.id, c.spec());
        ensure(t.elapsed() <= most, || {
            format!(
                "{} went on for {:.1?} after it was cancelled",
                c.name(),
                t.elapsed()
            )
        })?;
    }
    flag.store(0, Ordering::Relaxed);
    // A T0 program is stopped by ending its process.
    ensure(files_only(&rig) || alive(&rig.host, rig.id), || {
        format!("the module did not answer the cancel within {most:?} and was stopped")
    })?;
    let most = grace(cx, "shutdown_grace_s", 5.0);
    let t = Instant::now();
    rig.host.shutdown_all();
    ensure(t.elapsed() < most, || {
        format!("shutdown took {:.1?}, allowed {most:?}", t.elapsed())
    })
}

fn leases(cx: &mut Ctx) -> R {
    let s = cx.sample()?;
    match s.warnings.iter().find(|w| is_leak(w)) {
        Some(w) => Err(contract::<()>(w.message.clone()).unwrap_err()),
        None => Ok(()),
    }
}

fn declares_units(cx: &Ctx) -> Result<(), String> {
    let ports = cx.module.manifest.ports.as_ref();
    let mut outs = ports.into_iter().flat_map(|p| p.outputs.values());
    match outs.any(|p| !p.units.is_empty()) {
        true => Ok(()),
        false => Err("the manifest declares no units of outputs".into()),
    }
}

fn units(cx: &mut Ctx) -> R {
    let s = cx.sample()?;
    let Some(ports) = cx.module.manifest.ports.as_ref() else {
        return skip("no [ports]");
    };
    let mut seen = false;
    for c in &s.calls {
        for (port, p) in &ports.outputs {
            for o in c.outputs(port) {
                for (path, want) in &p.units {
                    let have = o.get(path).and_then(|a| a.unit());
                    let want_unit = Unit::parse(want).map_err(|e| {
                        ErrorObject::new(codes::UNITS_SYNTAX, format!("{want}: {e}"))
                    })?;
                    if o.get(path).is_some() && have != Some(want_unit) {
                        let have = have.map_or("no unit".to_string(), |u| u.to_string());
                        let m = format!("output {port}/{path} has {have}, [ports] says {want}");
                        return fail(codes::HOST_PORT_UNITS, m);
                    }
                    seen = true;
                }
            }
        }
    }
    match seen {
        true => Ok(()),
        false => skip("the test problems make none of the outputs with declared units"),
    }
}

fn deterministic(cx: &Ctx) -> Result<(), String> {
    match cx.capability("deterministic") {
        Value::Bool(false) => Err("the module says deterministic = false".into()),
        _ => Ok(()),
    }
}

/// A result without what differs from run to run: times and paths.
fn timeless(v: &Value) -> Value {
    match v {
        Value::Object(m) => m
            .iter()
            .filter(|(k, _)| {
                let k = k.as_str();
                !(k == "metrics"
                    || k == "seconds"
                    || k == "call"
                    || k == "producer"
                    || k.contains("time_s")
                    || k.ends_with("_s"))
            })
            .map(|(k, v)| (k.clone(), timeless(v)))
            .collect::<Map<_, _>>()
            .into(),
        Value::Array(a) => a.iter().map(timeless).collect::<Vec<_>>().into(),
        _ => v.clone(),
    }
}

/// What a call gave back: its result and a hash per output array.
fn fingerprint(c: &Record) -> R<(Value, BTreeMap<String, String>)> {
    let r = match &c.outcome {
        Ok(r) => r,
        Err(e) => return Ok((json!(innermost(e).code.as_str()), BTreeMap::new())),
    };
    let mut hashes = BTreeMap::new();
    for (port, o) in &r.outputs {
        hashes.insert(port.clone(), timeless(o.meta()).to_string());
        for (path, a) in o.arrays() {
            let h = blake3::hash(a.read()?.bytes()).to_hex().to_string();
            hashes.insert(format!("{port}/{}", path.as_str()), h);
        }
    }
    Ok((timeless(&r.result), hashes))
}

fn determinism(cx: &mut Ctx) -> R {
    let a = cx.sample()?;
    let b = cx.sample_again()?;
    ensure(a.calls.len() == b.calls.len(), || {
        format!(
            "{} calls the first time, {} the second",
            a.calls.len(),
            b.calls.len()
        )
    })?;
    for (x, y) in a.calls.iter().zip(&b.calls) {
        let ((rx, hx), (ry, hy)) = (fingerprint(x)?, fingerprint(y)?);
        let name = x.name();
        ensure(rx == ry, || {
            format!("{name} answered {rx} the first time and {ry} the second")
        })?;
        for (k, h) in &hx {
            ensure(hy.get(k) == Some(h), || {
                format!("{k} of {name} differs between two calls with the same inputs")
            })?;
        }
    }
    Ok(())
}

fn services(cx: &mut Ctx) -> R {
    let s = match cx.sample() {
        Ok(s) => s.calls.clone(),
        // The refused service may be what stopped the problem.
        Err(e) if cx.calls().iter().all(|c| c.undeclared.is_empty()) => return Err(e),
        Err(_) => cx.calls(),
    };
    match s.iter().flat_map(|c| &c.undeclared).next() {
        Some(name) => fail(
            codes::HOST_SERVICE_MISSING,
            format!("the module calls {name}, which is not in its [requires.services]"),
        ),
        None => Ok(()),
    }
}

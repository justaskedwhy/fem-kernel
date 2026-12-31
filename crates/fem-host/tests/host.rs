//! fem-host end to end: real module processes (the test module binary),
//! a T2 library built from `tests/t2/test_t2.c`, the lock, services,
//! batches, nesting, leases and the hash check.

#![allow(clippy::result_large_err)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use fem_host::plugs::{CompiledKernel, ModuleElement, ModuleOperator, vector};
use fem_host::*;
use fem_pxf::PxfObject;
use fem_runtime::{Runtime, RuntimeConfig};
use fem_shm::{Allocator, LeaseArbiter, NoopHook};
use serde_json::{Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_fem-host-test-module");

struct Mod<'a> {
    id: &'a str,
    ty: &'a str,
    tier: &'a str,
    requires: &'a [&'a str],
    provides: &'a [(&'a str, &'a str, &'a str)],
    extra: &'a str,
}

impl Default for Mod<'_> {
    fn default() -> Self {
        Mod {
            id: "test.a",
            ty: "postprocessor",
            tier: "T1",
            requires: &[],
            provides: &[],
            extra: "",
        }
    }
}

fn write_module(root: &Path, m: &Mod<'_>, lib: Option<&Path>) -> PathBuf {
    let dir = root.join(m.id);
    std::fs::create_dir_all(&dir).unwrap();
    let mut t = format!(
        "manifest_version = 1\n[module]\nid = \"{}\"\nversion = \"0.1.0\"\ntype = \"{}\"\nlicense = \"Apache-2.0\"\n\n[interface]\nimplements = [\"{}/1\"]\n\n",
        m.id, m.ty, m.ty
    );
    match (m.tier, lib) {
        ("T2", Some(l)) => {
            let dst = dir.join("libtest_t2.so");
            std::fs::copy(l, &dst).unwrap();
            t += "[[entry.driver]]\ntier = \"T2\"\nlibrary = \"libtest_t2.so\"\nsymbol = \"fem_module_open_v1\"\n\n";
        }
        ("T0", _) => {
            t += &format!(
                "[[entry.driver]]\ntier = \"T0\"\ncommand = [\"{BIN}\", \"t0\", \"{{dir}}\"]\n\n"
            )
        }
        _ => t += &format!("[[entry.driver]]\ntier = \"T1\"\ncommand = [\"{BIN}\", \"t1\"]\n\n"),
    }
    if !m.requires.is_empty() {
        t += "[requires.services]\n";
        for r in m.requires {
            t += &format!("\"{r}\" = \">=1.0\"\n");
        }
        t += "\n";
    }
    for (name, ins, outs) in m.provides {
        t += &format!(
            "[[provides.service]]\nname = \"{name}\"\nversion = \"1.0\"\ninputs = {{ {ins} }}\noutputs = {{ {outs} }}\n\n"
        );
    }
    t += m.extra;
    std::fs::write(dir.join(MANIFEST_FILE), t).unwrap();
    dir
}

/// The record `fem conform` leaves when a module passed.
fn passed(r: &ModuleRecord) -> fem_schema::generated::lock::LockedModuleConformance {
    serde_json::from_value(json!({
        "suite": CONFORMANCE_SUITE,
        "level": "basic",
        "passed": true,
        "kernel_api": KERNEL_API,
        "tree_hash": r.hash.to_hex(),
    }))
    .unwrap()
}

fn runtime() -> Arc<Runtime> {
    Runtime::new(RuntimeConfig::with_cores(2)).unwrap()
}

fn alloc() -> Arc<Allocator> {
    Arc::new(Allocator::new(Arc::new(NoopHook)))
}

struct Env {
    _tmp: tempfile::TempDir,
    root: PathBuf,
}

impl Env {
    fn new() -> Env {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_path_buf();
        Env { _tmp: tmp, root }
    }

    fn modules(&self) -> PathBuf {
        self.root.join("modules")
    }

    /// A host over every module in `modules/`, all pinned as conformant
    /// unless `dev`.
    fn host(&self, dev: bool, tweak: impl FnOnce(&mut HostConfig)) -> Arc<Host> {
        let reg = Registry::scan(&SearchPath::only(&[self.modules()], Origin::Project)).unwrap();
        let mut lock = ModulesLock::empty();
        let mut cfg = HostConfig::new(self.root.join("run"));
        cfg.known = KnownModules::load(&self.root.join("known"));
        if !dev {
            for r in reg.modules() {
                lock.pin(r);
                lock.set_conformance(&r.id, passed(r));
                cfg.known.trust(r, Trust::Tested).unwrap();
            }
        }
        cfg.dev = dev;
        cfg.lock = Some(lock);
        tweak(&mut cfg);
        Arc::new(Host::new(cfg, reg, runtime(), alloc()))
    }
}

fn t2_library(dir: &Path, scale: &str) -> PathBuf {
    t2_with(dir, "SCALE", scale)
}

fn t2_with(dir: &Path, define: &str, value: &str) -> PathBuf {
    let inc = Path::new(env!("CARGO_MANIFEST_DIR")).join("include");
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/t2/test_t2.c");
    let out = dir.join(format!(
        "libtest_t2_{define}_{}.so",
        value.replace('.', "_")
    ));
    let mut cmd = std::process::Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()));
    cmd.args(["-shared", "-fPIC", "-pthread", "-O1", "-o"])
        .arg(&out)
        .arg(format!("-I{}", inc.display()))
        .arg(format!("-D{define}={value}"))
        .arg(&src);
    if cfg!(target_os = "macos") {
        cmd.args(["-undefined", "dynamic_lookup"]);
    }
    let st = cmd
        .status()
        .expect("a C compiler (cc) for the T2 test module");
    assert!(st.success(), "building the T2 test module failed");
    out
}

fn vals(o: &PxfObject) -> Vec<f64> {
    o.array("values").unwrap().to_vec().unwrap()
}

fn input(host: &Host, v: &[f64]) -> Arc<PxfObject> {
    Arc::new(vector(host.allocator(), v).unwrap())
}

#[test]
fn the_same_module_on_t0_t1_and_t2_gives_identical_results() {
    let env = Env::new();
    let lib = t2_library(&env.root, "1.0");
    for (id, tier) in [("test.t0", "T0"), ("test.t1", "T1"), ("test.t2", "T2")] {
        write_module(
            &env.modules(),
            &Mod {
                id,
                tier,
                ..Mod::default()
            },
            Some(&lib),
        );
    }
    let host = env.host(false, |_| {});
    let x = [1.0, -2.5, 3.25, 0.0];
    let mut results = Vec::new();
    for (id, tier) in [
        ("test.t0", Tier::T0),
        ("test.t1", Tier::T1),
        ("test.t2", Tier::T2),
    ] {
        let inst = host.start(&format!("{id}@0.1"), id, json!({})).unwrap();
        assert_eq!(host.instance(inst).unwrap().tier(), tier);
        let out = host
            .call(
                inst,
                CallSpec::run("scale")
                    .input("x", input(&host, &x))
                    .output("y", "Vector"),
            )
            .unwrap();
        results.push(vals(out.output("y").unwrap()));
    }
    assert_eq!(results[0], vec![3.0, -4.0, 7.5, 1.0]);
    assert_eq!(results[0], results[1]);
    assert_eq!(results[1], results[2]);
    host.shutdown_all();
}

/// A library runs on as many threads as call it, a process on one (D-111).
#[test]
fn threads_call_copies_of_a_library_and_take_turns_with_a_process() {
    let env = Env::new();
    let lib = t2_library(&env.root, "1.0");
    let service = double_service("test.b").0;
    let asks: &[&str] = &[&service];
    for (id, tier, requires) in [
        ("test.t1", "T1", &[][..]),
        ("test.t2", "T2", &[][..]),
        ("test.asks", "T2", asks),
    ] {
        let m = Mod {
            id,
            tier,
            requires,
            ..Mod::default()
        };
        write_module(&env.modules(), &m, Some(&lib));
    }
    let host = env.host(true, |_| {});
    let start = |id: &str| {
        host.start(&format!("{id}@0.1"), id, json!({"k": 1}))
            .unwrap()
    };
    let both = |id, spec: &(dyn Fn() -> CallSpec + Sync)| {
        let turns = fem_host::formulation::Turns::default();
        std::thread::scope(|s| {
            let calls = [0, 1].map(|_| s.spawn(|| turns.call(&host, id, spec()).unwrap()));
            calls.map(|c| c.join().unwrap())
        })
    };
    let t2 = start("test.t2");
    let meet = || {
        let mut c = CallSpec::run("meet");
        c.deadline = Some(Duration::from_secs(20));
        c
    };
    for r in both(t2, &meet) {
        assert_eq!(r.result["met"], true, "the calls did not run at once");
    }
    // The copy got the same params.
    assert_eq!(host.instances().len(), 2);
    let log = host.call_log();
    let told: Vec<_> = log.iter().filter(|c| c.method == "configure").collect();
    assert_eq!(told.len(), 2);
    assert_eq!(told[0].params, told[1].params);
    // One process, or a library whose services take one call at a time.
    assert!(host.takes_copies(t2) && !host.takes_copies(start("test.asks")));
    let t1 = start("test.t1");
    let before = host.instances().len();
    let x = input(&host, &[1.0]);
    let scale = || {
        CallSpec::run("scale")
            .input("x", x.clone())
            .output("y", "Vector")
    };
    for r in both(t1, &scale) {
        assert_eq!(vals(r.output("y").unwrap()), [3.0]);
    }
    assert_eq!(host.instances().len(), before);
    host.shutdown_all();
}

fn double_service(id: &str) -> (String, &'static str, &'static str) {
    (
        format!("ext.{id}.double"),
        "x = \"Vector\"",
        "y = \"Vector\"",
    )
}

#[test]
fn a_module_calls_an_ext_service_of_another_module() {
    let env = Env::new();
    let (svc, i, o) = double_service("test.b");
    write_module(
        &env.modules(),
        &Mod {
            id: "test.a",
            requires: &[&svc],
            ..Mod::default()
        },
        None,
    );
    write_module(
        &env.modules(),
        &Mod {
            id: "test.b",
            provides: &[(&svc, i, o)],
            ..Mod::default()
        },
        None,
    );
    let host = env.host(false, |_| {});
    let b = host.start("test.b@0.1", "b", json!({})).unwrap();
    assert_eq!(host.register_module_services(b).unwrap(), vec![svc.clone()]);
    let a = host.start("test.a@0.1", "a", json!({})).unwrap();
    let out = host
        .call(
            a,
            CallSpec::run("ask")
                .param("method", json!(svc))
                .param("args", json!({"x": "$input:x"}))
                .input("x", input(&host, &[1.0, 2.0])),
        )
        .unwrap();
    // The module got the result object with its header and read it back.
    let ans = &out.result["answer"];
    assert!(ans["ref"].as_str().unwrap().starts_with("obj:"));
    assert_eq!(ans["type"], "Vector");
    assert!(
        ans["header"]["arrays"]["values"]["ref"]
            .as_str()
            .unwrap()
            .starts_with("shm://")
    );
    let log = host.call_log();
    assert!(log.iter().any(|c| c.method == svc && c.ok));
    assert!(
        log.iter()
            .any(|c| c.method == format!("run:{svc}") && c.parent.is_some())
    );
    host.shutdown_all();
}

#[test]
fn a_service_missing_at_plan_time_is_reported() {
    let env = Env::new();
    write_module(
        &env.modules(),
        &Mod {
            id: "test.a",
            requires: &["ext.nobody.x", "core.vector.norm"],
            ..Mod::default()
        },
        None,
    );
    let host = env.host(false, |_| {});
    let rec = host.registry().resolve("test.a@0.1").unwrap().clone();
    let errs = host.services().check_requires(&rec);
    assert_eq!(errs.len(), 2);
    assert!(
        errs.iter()
            .all(|e| e.code.as_str() == "plan.service_missing")
    );
    assert!(errs[1].message.contains("ext.nobody.x") || errs[0].message.contains("ext.nobody.x"));
    // And at run time: an undeclared service is refused.
    let a = host.start("test.a@0.1", "a", json!({})).unwrap();
    let e = host
        .call(
            a,
            CallSpec::run("ask")
                .param("method", json!("core.linalg.eigen"))
                .param("args", json!({})),
        )
        .unwrap_err();
    assert_eq!(e.code.as_str(), "host.module_error");
    assert_eq!(
        e.cause.as_ref().unwrap().code.as_str(),
        "host.service_missing"
    );
}

fn norm_service() -> Arc<dyn ServiceProvider> {
    FnService::new("core.vector.norm", |cx, args| {
        let v = vals(&*cx.object(&args["x"])?);
        Ok(json!({"value": v.iter().map(|x| x * x).sum::<f64>().sqrt()}))
    })
}

fn combine_service() -> Arc<dyn ServiceProvider> {
    FnService::new("core.vector.combine", |cx, args| {
        let mut acc: Vec<f64> = Vec::new();
        for t in args["terms"].as_array().unwrap() {
            let c = t[0].as_f64().unwrap();
            let v = vals(&*cx.object(&t[1])?);
            acc.resize(v.len(), 0.0);
            for (a, x) in acc.iter_mut().zip(v) {
                *a += c * x;
            }
        }
        Ok(cx.reply_obj(Arc::new(vector(cx.host.allocator(), &acc).unwrap())))
    })
}

#[test]
fn a_batch_runs_in_order_with_refs_and_stops_at_the_first_error() {
    let env = Env::new();
    write_module(
        &env.modules(),
        &Mod {
            id: "test.a",
            requires: &["core.vector.combine", "core.vector.norm", "core.vector.dot"],
            ..Mod::default()
        },
        None,
    );
    let host = env.host(false, |_| {});
    host.register_service(combine_service()).unwrap();
    host.register_service(norm_service()).unwrap();
    let a = host.start("test.a@0.1", "a", json!({})).unwrap();
    let batch = json!({"requests": [
        {"id": "s", "method": "core.vector.combine", "params": {"terms": [[3.0, {"$ref": "x"}]]}},
    ]});
    // A $ref to an entry that does not exist: refused before anything runs.
    let e = host
        .call(a, CallSpec::run("batch").param("batch", batch))
        .unwrap_err();
    assert_eq!(e.cause.as_ref().unwrap().code.as_str(), "batch.bad_ref");
    // A good batch: 3x, then |3x|; then a failing entry and a skipped one.
    let x = input(&host, &[3.0, 4.0]);
    let batch = json!({"requests": [
        {"id": "s", "method": "core.vector.combine", "params": {"terms": [[3.0, "$X"]]}, "keep": true},
        {"id": "n", "method": "core.vector.norm", "params": {"x": {"$ref": "s"}}},
        {"id": "d", "method": "core.vector.dot", "params": {"x": {"$ref": "s"}, "y": {"$ref": "s"}}},
        {"id": "n2", "method": "core.vector.norm", "params": {"x": {"$ref": "s"}}}
    ]});
    let mut text = batch.to_string();
    text = text.replace("\"$X\"", "\"$input:x\"");
    let out = host
        .call(
            a,
            CallSpec::run("ask")
                .param("method", json!("batch"))
                .param("args", serde_json::from_str::<Value>(&text).unwrap())
                .input("x", x),
        )
        .unwrap();
    let r = &out.result["answer"]["results"];
    assert_eq!(r[0]["status"], "ok");
    assert_eq!(r[1]["status"], "ok");
    assert!((r[1]["result"]["value"].as_f64().unwrap() - 15.0).abs() < 1e-12);
    assert_eq!(r[2]["status"], "error");
    assert_eq!(r[2]["error"]["code"], "host.service_missing");
    assert_eq!(r[3]["status"], "skipped");
    // Each entry was logged as its own service call.
    let n = host
        .call_log()
        .iter()
        .filter(|c| c.method.starts_with("core.vector"))
        .count();
    assert_eq!(n, 3);
    // Over the entry limit.
    let host2 = env.host(false, |c| c.batch_max_entries = 1);
    host2.register_service(norm_service()).unwrap();
    let a2 = host2.start("test.a@0.1", "a", json!({})).unwrap();
    let two = json!({"requests": [
        {"id": "a", "method": "core.vector.norm", "params": {"x": "obj:1"}},
        {"id": "b", "method": "core.vector.norm", "params": {"x": "obj:1"}}
    ]});
    let e = host2
        .call(a2, CallSpec::run("batch").param("batch", two))
        .unwrap_err();
    assert_eq!(e.cause.as_ref().unwrap().code.as_str(), "batch.too_many");
}

fn chain_modules(env: &Env, n: usize) -> Vec<String> {
    let names: Vec<String> = (0..n).map(|i| format!("test.c{i}")).collect();
    let svcs: Vec<String> = names.iter().map(|id| format!("ext.{id}.next")).collect();
    let all: Vec<&str> = svcs.iter().map(String::as_str).collect();
    for (i, id) in names.iter().enumerate() {
        let provides = [(svcs[i].as_str(), "", "")];
        write_module(
            &env.modules(),
            &Mod {
                id,
                requires: &all,
                provides: &provides,
                ..Mod::default()
            },
            None,
        );
    }
    svcs
}

#[test]
fn nested_services_stop_at_the_depth_limit_with_the_chain() {
    let env = Env::new();
    let svcs = chain_modules(&env, 5);
    let host = env.host(false, |c| c.max_depth = 3);
    let mut ids = Vec::new();
    for i in 0..5 {
        let id = host
            .start(&format!("test.c{i}@0.1"), &format!("c{i}"), json!({}))
            .unwrap();
        host.register_module_services(id).unwrap();
        ids.push(id);
    }
    // Within the limit: c0 -> c1 -> c2 -> c3 (depth 3).
    let out = host
        .call(
            ids[0],
            CallSpec::run("chain").param("rest", json!([svcs[1], svcs[2], svcs[3]])),
        )
        .unwrap();
    assert_eq!(out.result["depth"], 3);
    // One more level: refused, naming the whole chain.
    let e = host
        .call(
            ids[0],
            CallSpec::run("chain").param("rest", json!([svcs[1], svcs[2], svcs[3], svcs[4]])),
        )
        .unwrap_err();
    let mut inner = &e;
    while inner.code.as_str() != "host.nesting_depth" {
        inner = inner
            .cause
            .as_deref()
            .expect("a nesting_depth error in the causes");
    }
    let chain = inner.details["chain"].as_array().unwrap();
    assert!(chain.len() >= 5, "{chain:?}");
    assert!(
        inner.message.contains("c0.chain -> ext.test.c1.next"),
        "{}",
        inner.message
    );
    // A cycle: c0 -> c1 -> c0.
    let e = host
        .call(
            ids[0],
            CallSpec::run("chain").param("rest", json!([svcs[1], svcs[0]])),
        )
        .unwrap_err();
    let s = serde_json::to_string(&e).unwrap();
    assert!(s.contains("host.service_cycle"), "{s}");
    let warned = |h: &Host, code: &str| h.warnings().iter().any(|w| w.code.as_str() == code);
    assert!(!warned(&host, "host.lease_leak"));
    // Three quarters of the limit.
    let host = env.host(false, |c| c.max_depth = 4);
    let mut ids = Vec::new();
    for i in 0..4 {
        let id = host.start(&format!("test.c{i}@0.1"), &format!("c{i}"), json!({}));
        ids.push(id.unwrap());
        host.register_module_services(ids[i]).unwrap();
    }
    let two = CallSpec::run("chain").param("rest", json!([svcs[1], svcs[2]]));
    host.call(ids[0], two).unwrap();
    assert!(!warned(&host, "host.nesting_deep"));
    let three = CallSpec::run("chain").param("rest", json!([svcs[1], svcs[2], svcs[3]]));
    host.call(ids[0], three).unwrap();
    assert!(warned(&host, "host.nesting_deep"));
}

#[test]
fn leases_left_open_are_ended_and_warned_even_after_a_crash() {
    let env = Env::new();
    write_module(&env.modules(), &Mod::default(), None);
    let host = env.host(false, |_| {});
    let a = host.start("test.a@0.1", "a", json!({})).unwrap();
    let x = input(&host, &[1.0, 2.0, 3.0]);
    host.call(a, CallSpec::run("leak").input("x", x.clone()))
        .unwrap();
    let w = host.warnings();
    assert_eq!(w.len(), 1);
    assert_eq!(w[0].code.as_str(), "host.lease_leak");
    let seg = x.array("values").unwrap().segment().clone();
    assert!(host.allocator().leases().is_empty(), "no guard left");
    // Crash in the middle of a call while holding a lease.
    let e = host
        .call(a, CallSpec::run("crash_with_lease").input("x", x.clone()))
        .unwrap_err();
    assert_eq!(e.code.as_str(), "transport.closed", "{e:?}");
    assert_eq!(host.warnings().len(), 2);
    assert_eq!(host.arbiter().count(1), 0);
    assert!(host.allocator().leases().is_empty());
    // The segment is free again.
    assert!(
        host.arbiter()
            .acquire(99, 0, &seg, fem_shm::LeaseMode::Read)
            .is_some()
    );
    host.arbiter().release_all(99);
}

#[test]
fn the_hash_check_catches_a_module_writing_to_an_input() {
    let env = Env::new();
    let lib = t2_library(&env.root, "1.0");
    write_module(&env.modules(), &Mod::default(), None);
    write_module(
        &env.modules(),
        &Mod {
            id: "test.t2",
            tier: "T2",
            ..Mod::default()
        },
        Some(&lib),
    );
    let host = env.host(false, |_| {});
    // T2 code shares the kernel's memory: no OS seal protects a heap
    // object, so the re-hash after the call is what catches it (D-065).
    let t2 = host.start("test.t2@0.1", "t2", json!({})).unwrap();
    let e = host
        .call(
            t2,
            CallSpec::run("tamper").input("x", input(&host, &[1.0, 2.0])),
        )
        .unwrap_err();
    assert_eq!(e.code.as_str(), "host.input_modified", "{e:?}");
    assert_eq!(e.details["port"], "x");
    host.call(
        t2,
        CallSpec::run("scale")
            .input("x", input(&host, &[1.0]))
            .output("y", "Vector"),
    )
    .unwrap();
    // T1: on Linux the memfd seal refuses the writable mapping; on macOS
    // (no seals) the module writes and the hash check catches it.
    let t1 = host.start("test.a@0.1", "a", json!({})).unwrap();
    let x =
        Arc::new(fem_host::host::to_shared(host.allocator(), &input(&host, &[1.0, 2.0])).unwrap());
    let os_sealed = x.array("values").unwrap().segment().is_os_sealed();
    let e = host
        .call(t1, CallSpec::run("tamper").input("x", x))
        .unwrap_err();
    if os_sealed {
        assert_eq!(e.code.as_str(), "host.module_error", "{e:?}");
        assert!(e.message.contains("mmap"), "{e:?}");
    } else {
        assert_eq!(e.code.as_str(), "host.input_modified", "{e:?}");
    }
}

/// The kernel's lists belong to the thread of the call; with four threads
/// in `log` and `alloc` they broke.
#[test]
fn only_the_thread_of_the_call_may_ask_the_kernel() {
    let env = Env::new();
    let lib = t2_library(&env.root, "1.0");
    let m = Mod {
        id: "test.t2",
        tier: "T2",
        ..Mod::default()
    };
    write_module(&env.modules(), &m, Some(&lib));
    let host = env.host(false, |_| {});
    let t2 = host.start("test.t2@0.1", "t2", json!({})).unwrap();
    // The module itself says "ok": a log line has no way to fail.
    let e = host.call(t2, CallSpec::run("stray")).unwrap_err();
    assert_eq!(e.code.as_str(), "host.wrong_thread", "{e:?}");
    assert!(e.message.contains("called log from a thread"), "{e:?}");
    // The next call works.
    let x = input(&host, &[1.0]);
    host.call(
        t2,
        CallSpec::run("scale").input("x", x).output("y", "Vector"),
    )
    .unwrap();
}

/// A module keeps write access to what it returned.
#[test]
fn an_output_that_changes_later_is_an_error() {
    let env = Env::new();
    let lib = t2_library(&env.root, "1.0");
    let m = Mod {
        id: "test.t2",
        tier: "T2",
        ..Mod::default()
    };
    write_module(&env.modules(), &m, Some(&lib));
    for check in [true, false] {
        let host = env.host(false, |c| c.hash_outputs = check);
        let t2 = host.start("test.t2@0.1", "t2", json!({})).unwrap();
        let scale = || {
            let x = input(&host, &[1.0, 2.0]);
            host.call(
                t2,
                CallSpec::run("scale").input("x", x).output("y", "Vector"),
            )
        };
        let kept = scale().unwrap();
        let second = scale().unwrap();
        let late = host.call(t2, CallSpec::run("late"));
        if check {
            let e = late.unwrap_err();
            assert_eq!(e.code.as_str(), "host.output_modified", "{e:?}");
            assert_eq!(e.details["port"], "y");
        } else {
            late.unwrap();
        }
        // It is said once.
        host.compare_outputs().unwrap();
        assert_eq!(vals(&kept.outputs[0].1), [3.0, 5.0]);
        assert_eq!(vals(&second.outputs[0].1), [4.0, 5.0]);
        drop(second);
        host.call(
            t2,
            CallSpec::run("scale")
                .input("x", input(&host, &[1.0]))
                .output("y", "Vector"),
        )
        .unwrap();
    }
}

/// D-098 for a library, which cannot be killed: it asks, and stops itself.
#[test]
fn a_t2_module_without_service_calls_stops_at_its_deadline_and_when_the_user_says_so() {
    use std::sync::atomic::{AtomicU8, Ordering};
    let env = Env::new();
    let lib = t2_library(&env.root, "1.0");
    let m = Mod {
        id: "test.t2",
        tier: "T2",
        ..Mod::default()
    };
    write_module(&env.modules(), &m, Some(&lib));
    let ctrl_c = Arc::new(AtomicU8::new(0));
    let host = env.host(false, |c| c.cancel = Some(ctrl_c.clone()));
    let t2 = host.start("test.t2@0.1", "t2", json!({})).unwrap();

    let mut wait = CallSpec::run("wait");
    wait.deadline = Some(Duration::from_millis(50));
    let e = host.call(t2, wait).unwrap_err();
    assert_eq!(e.code.as_str(), "transport.timeout", "{e:?}");

    // The first Ctrl-C lets the step finish, the second one stops the call.
    ctrl_c.store(1, Ordering::Relaxed);
    let second = std::thread::spawn({
        let ctrl_c = ctrl_c.clone();
        move || {
            std::thread::sleep(Duration::from_millis(50));
            ctrl_c.store(2, Ordering::Relaxed);
        }
    });
    let t0 = Instant::now();
    let e = host.call(t2, CallSpec::run("wait")).unwrap_err();
    assert_eq!(e.code.as_str(), "runtime.cancelled", "{e:?}");
    assert!(t0.elapsed() >= Duration::from_millis(40));
    second.join().unwrap();
}

/// D-092, D-098: the second Ctrl-C cancels a running process, and ends one
/// that does not answer.
#[test]
fn the_second_ctrl_c_stops_running_processes() {
    use std::sync::atomic::{AtomicU8, Ordering};
    let env = Env::new();
    write_module(&env.modules(), &Mod::default(), None);
    let t0_module = Mod {
        id: "test.t0",
        tier: "T0",
        ..Mod::default()
    };
    let dir = write_module(&env.modules(), &t0_module, None);
    let path = dir.join(MANIFEST_FILE);
    let text = std::fs::read_to_string(&path).unwrap();
    let line = text.lines().find(|l| l.starts_with("command")).unwrap();
    std::fs::write(&path, text.replace(line, "command = [\"sleep\", \"30\"]")).unwrap();

    // Ctrl-C twice, 100 ms after the call began.
    let stop = |grace_ms: u64, module: &str, sleep_ms: u64| {
        let ctrl_c = Arc::new(AtomicU8::new(0));
        let host = env.host(false, |c| {
            c.cancel = Some(ctrl_c.clone());
            c.cancel_grace = Duration::from_millis(grace_ms);
        });
        let id = host
            .start(module, "m", json!({"step_sleep_ms": sleep_ms}))
            .unwrap();
        let user = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            ctrl_c.store(2, Ordering::Relaxed);
        });
        let t = Instant::now();
        let e = host.call(id, CallSpec::run("step")).unwrap_err();
        user.join().unwrap();
        assert_eq!(e.code.as_str(), "runtime.cancelled", "{e:?}");
        let again = host.call(id, CallSpec::run("step")).unwrap_err();
        (t.elapsed(), again.code.to_string())
    };
    // It answers within the grace time and lives on.
    let (t, again) = stop(10_000, "test.a@0.1", 400);
    assert!(t < Duration::from_secs(5), "{t:?}");
    assert_eq!(again, "runtime.cancelled");
    // It does not answer.
    let (t, again) = stop(200, "test.a@0.1", 30_000);
    assert!(t < Duration::from_secs(5), "{t:?}");
    assert_eq!(again, "transport.closed");
    // Nobody can ask a T0 program.
    let (t, _) = stop(200, "test.t0@0.1", 0);
    assert!(t < Duration::from_secs(5), "{t:?}");
}

#[test]
fn a_hash_mismatch_blocks_the_run_and_dev_mode_runs_it_with_a_warning() {
    let env = Env::new();
    let dir = write_module(&env.modules(), &Mod::default(), None);
    let reg = Registry::scan(&SearchPath::only(&[env.modules()], Origin::Project)).unwrap();
    let mut lock = ModulesLock::empty();
    for r in reg.modules() {
        lock.pin(r);
        lock.set_conformance(&r.id, passed(r));
    }
    // The files change after the lock was written.
    std::fs::write(dir.join("extra.txt"), "edited").unwrap();
    let reg = Registry::scan(&SearchPath::only(&[env.modules()], Origin::Project)).unwrap();
    let mk = |dev: bool| {
        let mut cfg = HostConfig::new(env.root.join("run"));
        cfg.dev = dev;
        cfg.lock = Some(lock.clone());
        Host::new(cfg, reg.clone(), runtime(), alloc())
    };
    let strict = mk(false);
    let e = strict.start("test.a@0.1", "a", json!({})).unwrap_err();
    assert_eq!(e.code.as_str(), "host.lock_mismatch");
    let dev = mk(true);
    dev.start("test.a@0.1", "a", json!({})).unwrap();
    assert_eq!(dev.warnings()[0].code.as_str(), "registry.unpinned");
    // Not in the lock at all, and not dev: refused (D-116).
    let mut cfg = HostConfig::new(env.root.join("run"));
    cfg.lock = Some(ModulesLock::empty());
    let none = Host::new(cfg, reg.clone(), runtime(), alloc());
    assert_eq!(
        none.start("test.a@0.1", "a", json!({}))
            .unwrap_err()
            .code
            .as_str(),
        "host.not_conformant"
    );
}

/// The lock comes with the project, so it alone lets nothing run (D-169).
#[test]
fn a_lock_that_says_passed_needs_the_word_of_this_computer() {
    let env = Env::new();
    for id in ["test.a", "test.b"] {
        write_module(
            &env.modules(),
            &Mod {
                id,
                ..Mod::default()
            },
            None,
        );
    }
    let nothing = env.root.join("nothing");
    let host = env.host(false, |c| c.known = KnownModules::load(&nothing));
    let e = host.start("test.a@0.1", "a", json!({})).unwrap_err();
    assert_eq!(e.code.as_str(), "host.not_trusted");
    let m = "this project brings 2 modules that have not run here: test.a, test.b";
    assert_eq!(e.message, m);
    assert!(e.hint.unwrap().contains("fem modules trust test.a test.b"));
    // One word for one of them.
    let host = env.host(false, |c| {
        let reg = Registry::scan(&SearchPath::only(&[env.modules()], Origin::Project)).unwrap();
        c.known = KnownModules::load(&nothing);
        let a = reg.resolve("test.a@0.1").unwrap();
        c.known.trust(a, Trust::Accepted).unwrap();
    });
    host.start("test.a@0.1", "a", json!({})).unwrap();
    let e = host.start("test.b@0.1", "b", json!({})).unwrap_err();
    assert!(
        e.message
            .ends_with("1 module that has not run here: test.b")
    );
}

#[test]
fn a_library_of_another_abi_is_refused_before_it_is_called() {
    let env = Env::new();
    let m = Mod {
        id: "test.t2",
        tier: "T2",
        ..Mod::default()
    };
    for (define, value, says) in [
        ("ABI", "1", "was built for version 1 of the module ABI"),
        ("SHORT", "8", "gives a fem_module_v1 of"),
    ] {
        let lib = t2_with(&env.root, define, value);
        write_module(&env.modules(), &m, Some(&lib));
        let host = env.host(false, |_| {});
        let e = host.start("test.t2@0.1", "t2", json!({})).unwrap_err();
        assert_eq!(e.code.as_str(), "host.abi_version");
        assert!(e.message.contains(says), "{}", e.message);
    }
    // Nor is one that is only a link in the module's folder.
    let lib = t2_library(&env.root, "1.0");
    let dir = write_module(&env.modules(), &m, Some(&lib));
    std::fs::remove_file(dir.join("libtest_t2.so")).unwrap();
    std::os::unix::fs::symlink(&lib, dir.join("libtest_t2.so")).unwrap();
    let host = env.host(false, |_| {});
    let e = host.start("test.t2@0.1", "t2", json!({})).unwrap_err();
    assert!(e.message.contains("is a link to a file outside"), "{e:?}");
}

#[test]
fn a_t2_kernel_that_disagrees_with_the_reference_evaluator_is_rejected() {
    use fem_form::{CellBatch, GeomView, LocalKernel, OutKind, RefKernel, Symbols, parse_form};
    let env = Env::new();
    let good = t2_library(&env.root, "1.0");
    let bad = t2_library(&env.root, "1.01");
    let mut syms = Symbols::new(2, 2);
    syms.trial("u", 1, fem_units::Unit::ONE).test("v", "u");
    let form = parse_form("u*v*dx", &syms).unwrap();
    let reference = RefKernel::new(&form, &[0], OutKind::Matrix).unwrap();
    // One unit square cell, 2x2 Gauss points, Q1 basis.
    let g = 0.5 / 3f64.sqrt();
    let pts = [
        [0.5 - g, 0.5 - g],
        [0.5 + g, 0.5 - g],
        [0.5 - g, 0.5 + g],
        [0.5 + g, 0.5 + g],
    ];
    let mut phi = Vec::new();
    let mut dphi = Vec::new();
    for [x, y] in pts {
        phi.extend_from_slice(&[(1. - x) * (1. - y), x * (1. - y), (1. - x) * y, x * y]);
        dphi.extend_from_slice(&[-(1. - y), -(1. - x), 1. - y, -x, -y, 1. - x, y, x]);
    }
    let w = [0.25; 4];
    let detj = [1.0; 4];
    let jinv: Vec<f64> = (0..4).flat_map(|_| [1.0, 0.0, 0.0, 1.0]).collect();
    let x: Vec<f64> = pts.iter().flat_map(|p| [p[0], p[1]]).collect();
    let basis = fem_form::BasisView {
        ndofs: 4,
        block: 1,
        dim: 2,
        values: &phi,
        derivs: &dphi,
    };
    let bases = vec![basis; reference.needs().fields.len()];
    let batch = CellBatch {
        items: Default::default(),
        n_cells: 1,
        n_qp: 4,
        qweights: &w,
        basis: &bases,
        geom: GeomView {
            gdim: 2,
            dim: 2,
            x: &x,
            detj: &detj,
            jinv: &jinv,
            normal: &[],
            h: &[],
        },
        coeffs: &[],
        time: 0.0,
        minus: None,
        qp_state: None,
    };
    let id = || fem_ids::ModuleId::new("test.compiler");
    let k = CompiledKernel::open(id(), &good, &reference, &batch, 1e-12).unwrap();
    let mut out = vec![0.0; 16];
    k.eval(&batch, fem_form::LocalOut::Matrix(&mut out))
        .unwrap();
    assert!(
        (out.iter().sum::<f64>() - 1.0).abs() < 1e-12,
        "mass matrix sums to the area"
    );
    let e = CompiledKernel::open(id(), &bad, &reference, &batch, 1e-6).unwrap_err();
    assert_eq!(e.code.as_str(), "form.kernel_mismatch");
}

#[test]
fn module_elements_and_operators_back_the_kernel_plugs() {
    use fem_space::Element;
    let env = Env::new();
    write_module(
        &env.modules(),
        &Mod {
            id: "test.q1",
            ty: "element",
            ..Mod::default()
        },
        None,
    );
    let extra = "[[provides.operator]]\nname = \"ext.test.op.square\"\nargs = [{ shape = \"scalar\", units = \"1\" }]\nresult = { shape = \"scalar\", units = \"1\" }\nlinear = false\nallow_fd = true\neval_service = \"ext.test.op.square.eval\"\n";
    write_module(
        &env.modules(),
        &Mod {
            id: "test.op",
            provides: &[(
                "ext.test.op.square.eval",
                "args = \"Vector\"",
                "result = \"Vector\"",
            )],
            extra,
            ..Mod::default()
        },
        None,
    );
    let host = env.host(false, |_| {});
    let q1 = host.start("test.q1@0.1", "q1", json!({})).unwrap();
    let reg = fem_mesh::RefCellRegistry::builtin();
    let (quad, _, _) = reg.resolve("quad").unwrap();
    let quad = reg.get(quad).clone();
    // It answers with order 1 whatever the call asks for.
    let e = ModuleElement::new(host.clone(), q1, quad.clone(), 2).unwrap_err();
    assert_eq!(e.code.as_str(), "host.port_type", "{e:?}");
    assert!(e.message.contains("order 1"), "{}", e.message);
    let el = ModuleElement::new(host.clone(), q1, quad.clone(), 1).unwrap();
    assert_eq!(el.ndofs(), 4);
    let lag = fem_space::Lagrange::on(quad, 1).unwrap();
    let pts = [[0.2, 0.3, 0.0], [0.9, 0.1, 0.0]];
    let mut a = fem_space::BasisTable::default();
    let mut b = fem_space::BasisTable::default();
    el.tabulate(&pts, 1, &mut a).unwrap();
    lag.tabulate(&pts, 1, &mut b).unwrap();
    for (x, y) in a.values.iter().zip(&b.values) {
        assert!((x - y).abs() < 1e-14);
    }
    for (x, y) in a.derivs.iter().zip(&b.derivs) {
        assert!((x - y).abs() < 1e-14);
    }
    let op = host.start("test.op@0.1", "op", json!({})).unwrap();
    host.register_module_services(op).unwrap();
    let m = ModuleOperator::new(host.clone(), "ext.test.op.square").unwrap();
    let mut out = [0.0; 3];
    fem_form::OpEval::eval(&m, 3, &[&[1.0, -2.0, 0.5]], &mut out).unwrap();
    assert_eq!(out, [1.0, 4.0, 0.25]);
}

/// D-035, D-102: a T0 module keeps files, a process answers `checkpoint`,
/// and one that does not know the call keeps nothing.
#[test]
fn a_module_gets_its_state_back() {
    let env = Env::new();
    for tier in ["T0", "T1"] {
        let m = Mod {
            id: &format!("test.{}", tier.to_lowercase()),
            ty: "linalg",
            tier,
            ..Mod::default()
        };
        write_module(&env.modules(), &m, None);
    }
    let kept = env.root.join("kept");
    let host = env.host(false, |c| c.run_dir = env.root.join("first"));
    let start = |h: &Host, id: &str| {
        h.start(
            &format!("{id}@^0.1"),
            "linalg.default",
            json!({"counting": true}),
        )
    };
    let id = start(&host, "test.t0").unwrap();
    assert!(
        !host.save_state(id, &kept).unwrap().kept,
        "nothing kept yet"
    );
    let state = env.root.join("first/modules/linalg.default/test.t0.state");
    std::fs::create_dir_all(state.join("sub")).unwrap();
    std::fs::write(state.join("sub/factor"), "42").unwrap();
    assert!(host.save_state(id, &kept).unwrap().kept);
    assert!(!kept.join("configure.json").exists());
    let again = env.host(false, |c| c.run_dir = env.root.join("second"));
    let id = start(&again, "test.t0").unwrap();
    again.load_state(id, &kept).unwrap();
    let file = env
        .root
        .join("second/modules/linalg.default/test.t0.state/sub/factor");
    assert_eq!(std::fs::read_to_string(file).unwrap(), "42");

    let id = start(&host, "test.t1").unwrap();
    let kept = env.root.join("kept1");
    assert!(host.save_state(id, &kept).unwrap().kept);
    let text = std::fs::read_to_string(kept.join("state.json")).unwrap();
    assert_eq!(text, r#"{"data":{"count":0}}"#);
    host.load_state(id, &kept).unwrap();
    let plain = host
        .start("test.t1@^0.1", "linalg.other", json!({}))
        .unwrap();
    assert!(!host.save_state(plain, &kept).unwrap().kept);
    host.shutdown_all();
}

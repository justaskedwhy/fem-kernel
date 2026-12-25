//! Hooks of the kind `event` (D-148), with one that only this test has.

#![allow(clippy::result_large_err)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fem_exec::Diags;
use fem_exec::events::tell;
use fem_host::{Host, HostConfig, Origin, Registry, SearchPath};
use fem_plan::resolve::{SlotUse, subscribers};
use fem_runtime::{Runtime, RuntimeConfig};
use fem_schema::ErrorObject;
use fem_schema::generated::problem::HookSlot;
use fem_shm::{Allocator, NoopHook};
use serde_json::{Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_fem-exec-test-module");
const HOOK: &str = "test.heard";

struct Rig {
    _tmp: tempfile::TempDir,
    heard: PathBuf,
    host: Host,
    alloc: Arc<Allocator>,
}

impl Rig {
    /// `test.a`, `test.b` and `test.c` hear the hook, `test.deaf` does not.
    fn new() -> Rig {
        fem_schema::hook::add_for_tests(
            HOOK,
            "hook = \"test.heard/1.0\"\nkind = \"event\"\nsummary = \"For tests\"\n\
             when = \"The test says so\"\nparams = { step = \"int\" }\n\
             inputs = { x = \"Vector\" }\noutputs = {}\n",
        );
        let tmp = tempfile::tempdir().unwrap();
        for id in ["test.a", "test.b", "test.c", "test.deaf"] {
            let hears = id != "test.deaf";
            write_module(&tmp.path().join("modules").join(id), id, hears);
        }
        let path = SearchPath::only(&[tmp.path().join("modules")], Origin::Project);
        let mut cfg = HostConfig::new(tmp.path().join("run"));
        cfg.dev = true;
        let rt = Runtime::new(RuntimeConfig::with_cores(1)).unwrap();
        let alloc = Arc::new(Allocator::new(Arc::new(NoopHook)));
        let host = Host::new(cfg, Registry::scan(&path).unwrap(), rt, alloc.clone());
        Rig {
            heard: tmp.path().join("heard"),
            _tmp: tmp,
            host,
            alloc,
        }
    }

    /// The table `[hooks.test.heard]`, with FILE for where to note.
    fn find(&self, table: &str) -> (Vec<SlotUse>, Diags) {
        let table = table.replace("FILE", &format!("{:?}", self.heard));
        let slot: HookSlot = toml::from_str(&table).unwrap();
        let mut d = Diags::default();
        (subscribers(&self.host, HOOK, &slot, &mut d), d)
    }

    fn tell(&self, to: &[SlotUse], steps: std::ops::Range<u64>) -> Result<(), ErrorObject> {
        let x = vector(&self.alloc, &[1.5, -2.0]);
        let inputs = [("x".to_string(), x)];
        let mut started = HashMap::new();
        for step in steps {
            let params = json!({"step": step}).as_object().unwrap().clone();
            tell(&self.host, HOOK, to, &mut started, &params, &inputs)?;
        }
        Ok(())
    }

    fn notes(&self) -> Vec<Value> {
        let t = std::fs::read_to_string(&self.heard).unwrap_or_default();
        t.lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}

fn vector(a: &Allocator, v: &[f64]) -> Arc<fem_pxf::PxfObject> {
    Arc::new(fem_host::plugs::vector(a, v).unwrap())
}

fn write_module(dir: &Path, id: &str, hears: bool) {
    std::fs::create_dir_all(dir).unwrap();
    let mut t = format!(
        "manifest_version = 1\n[module]\nid = \"{id}\"\nversion = \"0.1.0\"\n\
         type = \"provider\"\nlicense = \"Apache-2.0\"\n[interface]\n\
         implements = [\"provider/1\"]\n[[entry.driver]]\ntier = \"T1\"\n\
         command = [\"{BIN}\", \"t1\"]\n"
    );
    if hears {
        t += "[[provides.hook]]\nname = \"test.heard\"\n";
    }
    std::fs::write(dir.join(fem_host::MANIFEST_FILE), t).unwrap();
}

#[test]
fn an_event_reaches_every_module_in_the_order_of_the_problem_file() {
    let rig = Rig::new();
    let (all, d) = rig.find(
        "use = [\"test.c@^0.1\", \"test.a@^0.1\", \"test.b@^0.1\"]\n\
         [params.\"test.a\"]\nto = FILE\nsay = \"mine\"\n\
         [params.\"test.b\"]\nto = FILE\n[params.\"test.c\"]\nto = FILE\n",
    );
    assert!(!d.has_errors(), "{}", d.render());
    let slots: Vec<&str> = all.iter().map(|u| u.slot.as_str()).collect();
    assert_eq!(
        slots,
        [
            "hooks.test.heard[0]",
            "hooks.test.heard[1]",
            "hooks.test.heard[2]"
        ]
    );
    rig.tell(&all, 0..2).unwrap();
    // What one returns, `step = 1000`, does not reach the next.
    let note = |by: &str, step: u64| {
        let say = if by == "test.a" {
            json!("mine")
        } else {
            json!(null)
        };
        json!({"by": by, "say": say, "step": step, "x": [1.5, -2.0]})
    };
    let want: Vec<Value> = (0..2)
        .flat_map(|s| ["test.c", "test.a", "test.b"].map(|m| note(m, s)))
        .collect();
    assert_eq!(rig.notes(), want);
}

#[test]
fn an_event_takes_one_module_or_none() {
    let rig = Rig::new();
    let (one, d) = rig.find("use = \"test.b@^0.1\"\nparams = { to = FILE }");
    assert!(!d.has_errors(), "{}", d.render());
    rig.tell(&one, 0..1).unwrap();
    assert_eq!(rig.notes().len(), 1);
    rig.tell(&[], 0..1).unwrap();
    assert_eq!(rig.notes().len(), 1);
}

#[test]
fn an_error_ends_an_event() {
    let rig = Rig::new();
    let (all, _) = rig.find(
        "use = [\"test.a@^0.1\", \"test.b@^0.1\", \"test.c@^0.1\"]\n\
         [params.\"test.a\"]\nto = FILE\n[params.\"test.b\"]\nfail = true\n\
         [params.\"test.c\"]\nto = FILE\n",
    );
    let e = rig.tell(&all, 0..1).unwrap_err();
    assert!(e.message.contains("this one fails"), "{}", e.message);
    let by: Vec<Value> = rig.notes().iter().map(|n| n["by"].clone()).collect();
    assert_eq!(by, ["test.a"]);
}

#[test]
fn the_inputs_of_an_event_are_read_only() {
    let rig = Rig::new();
    let (all, _) = rig.find(
        "use = [\"test.a@^0.1\", \"test.b@^0.1\"]\n\
         [params.\"test.a\"]\nto = FILE\nwrite = true\n[params.\"test.b\"]\nto = FILE\n",
    );
    assert!(rig.tell(&all, 0..1).is_err());
    let changed = |n: &Value| n["x"] != json!([1.5, -2.0]);
    assert!(!rig.notes().iter().any(changed), "{:?}", rig.notes());
}

#[test]
fn mistakes_in_the_table_of_an_event() {
    let rig = Rig::new();
    let code = |table: &str| {
        let (_, d) = rig.find(table);
        assert!(d.has_errors(), "{table}");
        d.render()
    };
    let e = code("use = [\"test.a@^0.1\", \"test.deaf@^0.1\"]");
    assert!(
        e.contains("plan.hook_missing") && e.contains("test.deaf"),
        "{e}"
    );
    let e = code("use = [\"test.a@^0.1\"]\n[params.\"test.b\"]\nto = \"x\"");
    assert!(e.contains("plan.unused_key") && e.contains("test.b"), "{e}");
    let e = code("use = \"test.a@^0.1\"\nfallback = \"test.b@^0.1\"");
    assert!(
        e.contains("plan.unused_key") && e.contains("fallback"),
        "{e}"
    );
    let e = code("use = [\"test.none@^0.1\"]");
    assert!(e.contains("plan.module_missing"), "{e}");
}

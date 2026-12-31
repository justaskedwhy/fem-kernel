//! T1 and T0 round trips against real child processes: the echo module
//! built from `src/bin/echo_module.rs`, the same module written with the
//! Python SDK (`fem_sdk.testing.echo`), and a shell script for T0.
//!
//! The Python tests need an interpreter that has the SDK:
//! `FEM_TEST_PYTHON=python3 cargo test -p fem-transport -- --ignored python`.

use std::sync::{Arc, RwLock};
use std::time::Duration;

use fem_ids::{ModuleId, codes};
use fem_pxf::{DType, PxfBuilder, types};
use fem_shm::{Allocator, Backing, NoopHook, SegmentSpec, ShmError};
use fem_transport::*;
use serde_json::{Value, json};

fn rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
}

fn rust_echo() -> Vec<String> {
    vec![env!("CARGO_BIN_EXE_fem-echo-module").into()]
}

fn python_echo() -> Vec<String> {
    let python = std::env::var("FEM_TEST_PYTHON").expect("FEM_TEST_PYTHON names an interpreter");
    vec![python, "-m".into(), "fem_sdk.testing.echo".into()]
}

/// Held for writing by the test that counts this process's descriptors, and
/// for reading by the others, which open some.
static DESCRIPTORS: RwLock<()> = RwLock::new(());

/// Runs each test against both echo modules.
macro_rules! echo_tests {
    ($($lock:ident $name:ident),* $(,)?) => {
        mod rust {
            $(#[test] fn $name() {
                let _g = super::DESCRIPTORS.$lock().unwrap_or_else(|e| e.into_inner());
                super::$name(super::rust_echo());
            })*
        }
        mod python {
            $(#[test] #[ignore = "needs FEM_TEST_PYTHON"] fn $name() {
                let _g = super::DESCRIPTORS.$lock().unwrap_or_else(|e| e.into_inner());
                super::$name(super::python_echo());
            })*
        }
    };
}

echo_tests!(
    read every_message_kind_round_trips,
    read shared_segments_reach_the_module_by_descriptor,
    write many_segments_shared_and_closed_leak_no_descriptors,
    read a_noisy_module_still_talks,
    read a_crash_mid_call_is_noticed_with_stderr,
    read killed_mid_call_and_deadlines,
);

fn spec(dir: &std::path::Path, command: Vec<String>) -> SpawnSpec {
    SpawnSpec {
        module: ModuleId::new("test.echo"),
        command,
        cwd: dir.to_path_buf(),
        env: vec![],
        threads: 2,
    }
}

struct Doubler {
    logs: usize,
}

impl Handler for Doubler {
    fn request(&mut self, method: &str, params: Value) -> Reply {
        match method {
            "core.test.double" => Reply::ok(json!(params["x"].as_f64().unwrap() * 2.0)),
            m => Reply::err(RpcError::method_not_found(m)),
        }
    }
    fn notification(&mut self, _m: &ModuleId, method: &str, _p: Value) {
        if method == "log" {
            self.logs += 1;
        }
    }
}

fn every_message_kind_round_trips(command: Vec<String>) {
    let dir = tempfile::tempdir().unwrap();
    rt().block_on(async {
        let mut p = ModuleProcess::spawn(spec(dir.path(), command))
            .await
            .unwrap();
        let init = p
            .initialize(json!({"kernel_api": "1.0.0", "pxf": ["1.0"]}))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(init["module"], "test.echo");

        let r = p
            .call("echo", json!({"a": [1, 2, 3]}), None, &mut NoServices)
            .await
            .unwrap();
        assert_eq!(r.unwrap(), json!({"a": [1, 2, 3]}));

        // The module calls back into the kernel mid-call.
        let mut h = Doubler { logs: 0 };
        let r = p
            .call("ask", json!({"x": 21.0}), None, &mut h)
            .await
            .unwrap();
        assert_eq!(r.unwrap(), json!(42.0));
        assert_eq!(h.logs, 1);

        // A module error is a result, not a transport failure.
        let r = p
            .call("nope", json!({}), None, &mut NoServices)
            .await
            .unwrap();
        assert_eq!(r.unwrap_err().code, -32601);

        p.notify("$/cancel", json!({"id": 99})).await.unwrap();
        assert_eq!(p.shutdown(Duration::from_secs(5)).await.unwrap(), Some(0));
    });
}

fn shared_segments_reach_the_module_by_descriptor(command: Vec<String>) {
    let dir = tempfile::tempdir().unwrap();
    let alloc = Allocator::new(Arc::new(NoopHook));
    rt().block_on(async {
        let mut p = ModuleProcess::spawn(spec(dir.path(), command))
            .await
            .unwrap();
        let seg = alloc
            .alloc(SegmentSpec {
                bytes: 8 * 4,
                backing: Backing::Shared,
            })
            .unwrap();
        seg.try_write()
            .unwrap()
            .as_mut_slice::<f64>()
            .unwrap()
            .copy_from_slice(&[1.0, 2.0, 3.5, 4.0]);
        // memfd seals exist on Linux only; macOS relies on hash checks (D-065).
        match seg.seal() {
            Ok(()) | Err(ShmError::SealUnsupported) => {}
            Err(e) => panic!("seal failed: {e}"),
        }
        p.share(&seg).await.unwrap();
        p.share(&seg).await.unwrap(); // second time: nothing sent
        let name = fem_pxf::shm::segment_name(&seg);
        let r = p
            .call("sum", json!({"name": name}), None, &mut NoServices)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(r["sum"], 10.5);

        let heap = alloc
            .alloc(SegmentSpec {
                bytes: 8,
                backing: Backing::Heap,
            })
            .unwrap();
        assert_eq!(
            p.share(&heap).await.unwrap_err().code(),
            codes::TRANSPORT_FD_PASS
        );
        p.shutdown(Duration::from_secs(5)).await.unwrap();
    });
}

fn many_segments_shared_and_closed_leak_no_descriptors(command: Vec<String>) {
    let dir = tempfile::tempdir().unwrap();
    let alloc = Allocator::new(Arc::new(NoopHook));
    let count = |p: &str| std::fs::read_dir(p).map(|d| d.count()).unwrap();
    let kernel_before = count("/dev/fd");
    rt().block_on(async {
        let mut p = ModuleProcess::spawn(spec(dir.path(), command))
            .await
            .unwrap();
        let base = p
            .call("fd_count", json!({}), None, &mut NoServices)
            .await
            .unwrap()
            .unwrap()["fds"]
            .as_u64()
            .unwrap();
        for _ in 0..10 {
            let segs: Vec<_> = (0..1000)
                .map(|_| {
                    alloc
                        .alloc(SegmentSpec {
                            bytes: 64,
                            backing: Backing::Shared,
                        })
                        .unwrap()
                })
                .collect();
            for s in &segs {
                p.share(s).await.unwrap();
            }
            for s in &segs {
                p.close_segment(s.id()).await.unwrap();
            }
        }
        assert_eq!(p.shared_count(), 0);
        let after = p
            .call("fd_count", json!({}), None, &mut NoServices)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(after["segments"], 0);
        assert_eq!(after["fds"].as_u64().unwrap(), base, "module side");
        p.shutdown(Duration::from_secs(5)).await.unwrap();
    });
    assert!(count("/dev/fd") <= kernel_before + 2, "kernel side");
}

fn a_noisy_module_still_talks(command: Vec<String>) {
    let dir = tempfile::tempdir().unwrap();
    rt().block_on(async {
        let mut p = ModuleProcess::spawn(spec(dir.path(), command))
            .await
            .unwrap();
        let r = p
            .call("spam", json!({}), None, &mut NoServices)
            .await
            .unwrap();
        assert_eq!(r.unwrap()["done"], true);
        let r = p
            .call("echo", json!({"x": 1}), None, &mut NoServices)
            .await
            .unwrap();
        assert_eq!(r.unwrap()["x"], 1);
        p.shutdown(Duration::from_secs(5)).await.unwrap();
    });
}

fn a_crash_mid_call_is_noticed_with_stderr(command: Vec<String>) {
    let dir = tempfile::tempdir().unwrap();
    rt().block_on(async {
        let mut p = ModuleProcess::spawn(spec(dir.path(), command))
            .await
            .unwrap();
        let e = p
            .call("crash", json!({}), None, &mut NoServices)
            .await
            .unwrap_err();
        assert_eq!(e.code(), codes::TRANSPORT_CLOSED);
        match &e {
            TransportError::Closed { code, stderr, .. } => {
                assert_eq!(*code, Some(3));
                assert!(
                    stderr.iter().any(|l| l.contains("about to crash")),
                    "{stderr:?}"
                );
            }
            other => panic!("{other}"),
        }
    });
}

fn killed_mid_call_and_deadlines(command: Vec<String>) {
    let dir = tempfile::tempdir().unwrap();
    rt().block_on(async {
        let mut p = ModuleProcess::spawn(spec(dir.path(), command))
            .await
            .unwrap();
        let e = p
            .call(
                "hang",
                json!({}),
                Some(Duration::from_millis(200)),
                &mut NoServices,
            )
            .await
            .unwrap_err();
        assert_eq!(e.code(), codes::TRANSPORT_TIMEOUT);
        // Kill it from outside while a call waits: noticed at once.
        let pid = p.pid().unwrap() as i32;
        let killer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            std::process::Command::new("kill")
                .args(["-9", &pid.to_string()])
                .status()
                .unwrap();
        });
        let t = std::time::Instant::now();
        let e = p
            .call("hang", json!({}), None, &mut NoServices)
            .await
            .unwrap_err();
        killer.await.unwrap();
        assert_eq!(e.code(), codes::TRANSPORT_CLOSED);
        assert!(t.elapsed() < Duration::from_secs(4));
        match e {
            TransportError::Closed { signal, .. } => assert_eq!(signal, Some(9)),
            other => panic!("{other}"),
        }
    });
}

#[test]
fn spawn_failure_names_the_command() {
    let dir = tempfile::tempdir().unwrap();
    rt().block_on(async {
        let mut s = spec(dir.path(), vec![]);
        s.command = vec!["/no/such/program".into()];
        let e = ModuleProcess::spawn(s).await.unwrap_err();
        assert_eq!(e.code(), codes::TRANSPORT_SPAWN);
        assert!(e.to_string().contains("/no/such/program"));
    });
}

#[test]
fn t0_round_trip_with_a_shell_script() {
    let dir = tempfile::tempdir().unwrap();
    let alloc = Allocator::new(Arc::new(NoopHook));
    let mut b = PxfBuilder::of::<types::Vector>(&alloc, json!({}));
    let s = b
        .array(
            "values",
            DType::F64,
            &[3],
            Some(fem_units::Unit::parse("m").unwrap()),
        )
        .unwrap();
    b.fill_from(s, &[1.0, 2.0, 3.0]).unwrap();
    let v = Arc::new(b.finish().unwrap());
    let hash = v.content_hash();
    let script = dir.path().join("module.sh");
    std::fs::write(
        &script,
        "#!/bin/sh\nset -e\ntest -f \"$2\"\ncp \"$1\" \"$3\"\necho '{\"metrics\": {\"wall_time_s\": 0.1}}' > \"$4\"\necho done\n",
    )
    .unwrap();
    let call = T0Call {
        module: fem_ids::ModuleId::new("test.echo"),
        command: vec![
            "sh".into(),
            script.display().to_string(),
            "{input.u}".into(),
            "{request}".into(),
            "{output.v}".into(),
            "{response}".into(),
        ],
        dir: dir.path().join("call1"),
        params: json!({"operation": "copy"}),
        inputs: vec![("u".into(), v)],
        outputs: vec!["v".into()],
        optional: vec!["w".into()],
        env: vec![],
    };
    rt().block_on(async {
        let out = t0::run(&call, &alloc).await.unwrap();
        assert_eq!(out.outputs[0].1.content_hash(), hash);
        assert_eq!(out.response.unwrap()["metrics"]["wall_time_s"], 0.1);

        let mut missing = call.clone();
        missing.outputs = vec!["w".into()];
        missing.dir = dir.path().join("call2");
        let e = t0::run(&missing, &alloc).await.unwrap_err();
        assert_eq!(e.code(), codes::TRANSPORT_T0_MISSING_OUTPUT);

        let mut failing = call.clone();
        failing.command = vec!["sh".into(), "-c".into(), "echo boom >&2; exit 2".into()];
        failing.dir = dir.path().join("call3");
        let e = t0::run(&failing, &alloc).await.unwrap_err();
        assert_eq!(e.code(), codes::TRANSPORT_T0_FAILED);
        assert!(e.to_string().contains("boom"));
    });
}

/// Whether the process still runs; a zombie does not.
#[cfg(target_os = "linux")]
fn runs(pid: u64) -> bool {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap_or_default();
    let state = stat.rsplit(')').next().unwrap_or_default().trim().chars();
    state.clone().next().is_some_and(|c| c != 'Z' && c != 'X')
}

#[cfg(target_os = "linux")]
fn ends(pid: u64) -> bool {
    (0..100).any(|_| {
        std::thread::sleep(Duration::from_millis(20));
        !runs(pid)
    })
}

/// [12-3]: a letter that is not UTF-8 closed the module's stderr, and a line
/// without an end was kept whole.
#[test]
fn odd_output_is_read_to_the_end() {
    let _g = DESCRIPTORS.read().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    rt().block_on(async {
        let mut p = ModuleProcess::spawn(spec(dir.path(), rust_echo()))
            .await
            .unwrap();
        let r = p.call("odd_output", json!({}), None, &mut NoServices).await;
        r.unwrap().unwrap();
        let e = p.call("crash", json!({}), None, &mut NoServices).await;
        let TransportError::Closed { stderr, .. } = e.unwrap_err() else {
            panic!("not closed");
        };
        let text = |l: &str| stderr.iter().any(|x| x == l);
        assert!(text("L\u{fffd}nge = 3") && text("after"), "{stderr:.100?}");
        let long = stderr.iter().map(String::len).max().unwrap();
        assert!((MAX_LINE..MAX_LINE + 100).contains(&long), "{long}");
    });
}

/// [12-4]: the clock started after the request was sent, and the cancel
/// message waited for the same reader without a limit.
#[test]
fn a_deadline_counts_while_a_large_request_is_sent() {
    let _g = DESCRIPTORS.read().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let large = json!({"text": "x".repeat(4 << 20)});
    let soon = Some(Duration::from_millis(200));
    rt().block_on(async {
        let mut p = ModuleProcess::spawn(spec(dir.path(), rust_echo()))
            .await
            .unwrap();
        // It reads again within the grace: the frame is finished, the late
        // answer is taken, and the process can be used as before.
        let deaf = json!({"ms": 600});
        p.call("deaf", deaf, None, &mut NoServices)
            .await
            .unwrap()
            .unwrap();
        let e = p.call("echo", large.clone(), soon, &mut NoServices).await;
        assert_eq!(e.unwrap_err().code(), codes::TRANSPORT_TIMEOUT);
        let alive = p
            .cancel_pending(Duration::from_secs(20), &mut NoServices)
            .await;
        assert!(alive.unwrap());
        let r = p.call("echo", json!({"x": 1}), None, &mut NoServices).await;
        assert_eq!(r.unwrap().unwrap()["x"], 1);
        // It does not.
        let deaf = json!({"ms": 60_000});
        p.call("deaf", deaf, None, &mut NoServices)
            .await
            .unwrap()
            .unwrap();
        let t = std::time::Instant::now();
        let e = p.call("echo", large.clone(), soon, &mut NoServices).await;
        assert_eq!(e.unwrap_err().code(), codes::TRANSPORT_TIMEOUT);
        let alive = p
            .cancel_pending(Duration::from_millis(300), &mut NoServices)
            .await;
        assert!(!alive.unwrap());
        p.kill().await;
        assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
    });
}

/// [12-5]: what a module started went on after it.
#[test]
#[cfg(target_os = "linux")]
fn what_a_module_started_ends_with_it() {
    let _g = DESCRIPTORS.read().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    rt().block_on(async {
        for how in ["kill", "drop", "shutdown"] {
            let mut p = ModuleProcess::spawn(spec(dir.path(), rust_echo()))
                .await
                .unwrap();
            let r = p
                .call("start_other", json!({}), None, &mut NoServices)
                .await;
            let other = r.unwrap().unwrap()["pid"].as_u64().unwrap();
            assert!(runs(other));
            match how {
                "kill" => p.kill().await,
                "drop" => drop(p),
                _ => drop(p.shutdown(Duration::from_secs(5)).await.unwrap()),
            }
            assert!(ends(other), "{how}");
        }
        // T0: the call is given up while a program of its script runs.
        let alloc = Allocator::new(Arc::new(NoopHook));
        let pid = dir.path().join("pid");
        let script = format!("sleep 300 & echo $! > {}; wait", pid.display());
        let call = T0Call {
            module: ModuleId::new("test.t0"),
            command: vec!["sh".into(), "-c".into(), script],
            dir: dir.path().join("call"),
            params: json!({}),
            inputs: vec![],
            outputs: vec![],
            optional: vec![],
            env: vec![],
        };
        let run = tokio::time::timeout(Duration::from_millis(500), t0::run(&call, &alloc));
        assert!(run.await.is_err());
        let other = std::fs::read_to_string(&pid).unwrap();
        assert!(ends(other.trim().parse().unwrap()));
    });
}

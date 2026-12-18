use super::*;
use fem_ids::TaskId;
use std::sync::atomic::{AtomicUsize, Ordering};

fn spec(id: u32, mode: TaskMode) -> TaskSpec {
    TaskSpec {
        id: TaskId(id),
        name: "test",
        mode,
    }
}

fn rt(cores: usize, determinism: Determinism) -> Arc<Runtime> {
    Runtime::new(RuntimeConfig {
        determinism,
        ..RuntimeConfig::with_cores(cores)
    })
    .unwrap()
}

/// Random-looking floats with very different magnitudes, so the order of
/// additions changes the rounded sum.
fn data(n: usize) -> Vec<f64> {
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let m = (x % 1_000_000) as f64 / 1000.0;
            let e = ((x >> 32) % 30) as i32 - 15;
            m * 10f64.powi(e) * if x & 1 == 0 { 1.0 } else { -1.0 }
        })
        .collect()
}

fn parallel_sum(rt: &Runtime, v: Arc<Vec<f64>>, cores: usize) -> f64 {
    rt.submit(
        spec(1, TaskMode::Parallel { max_cores: cores }),
        move |ctx| Ok(ctx.par_reduce(v.len(), |r| v[r].iter().sum::<f64>(), |a, b| a + b)),
    )
    .wait()
    .unwrap()
}

#[test]
fn par_reduce_is_bit_identical_run_to_run() {
    let v = Arc::new(data(100_003));
    let rt = rt(4, Determinism::FixedThreads);
    let first = parallel_sum(&rt, v.clone(), 4);
    for _ in 0..20 {
        assert_eq!(parallel_sum(&rt, v.clone(), 4).to_bits(), first.to_bits());
    }
}

#[test]
fn full_determinism_is_bit_identical_for_any_thread_count() {
    let v = Arc::new(data(50_000));
    let mut bits = Vec::new();
    for cores in 1..=16 {
        let rt = rt(cores, Determinism::Full { chunk: 1024 });
        bits.push(parallel_sum(&rt, v.clone(), cores).to_bits());
    }
    assert!(bits.windows(2).all(|w| w[0] == w[1]), "{bits:?}");
}

#[test]
fn fixed_threads_merges_parts_in_order() {
    // Concatenation is not commutative: any out-of-order merge shows.
    let rt = rt(4, Determinism::FixedThreads);
    let s = rt
        .submit(spec(1, TaskMode::Parallel { max_cores: 4 }), |ctx| {
            Ok(ctx.par_reduce(
                40,
                |r| r.map(|i| format!("{i},")).collect::<String>(),
                |a, b| a + &b,
            ))
        })
        .wait()
        .unwrap();
    let expected: String = (0..40).map(|i| format!("{i},")).collect();
    assert_eq!(s, expected);
}

#[test]
fn par_reduce_on_empty_range() {
    let rt = rt(2, Determinism::FixedThreads);
    let s = rt
        .submit(spec(1, TaskMode::Single), |ctx| {
            Ok(ctx.par_reduce(0, |r| r.len(), |a, b| a + b))
        })
        .wait();
    assert_eq!(s, Ok(0));
}

#[test]
fn par_for_visits_every_index_once() {
    let rt = rt(3, Determinism::FixedThreads);
    let n = 10_000;
    let hits: Arc<Vec<AtomicUsize>> = Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
    let h = hits.clone();
    rt.submit(spec(1, TaskMode::Parallel { max_cores: 3 }), move |ctx| {
        ctx.par_for(n, |r| {
            for i in r {
                h[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        Ok(())
    })
    .wait()
    .unwrap();
    assert!(hits.iter().all(|c| c.load(Ordering::Relaxed) == 1));
}

#[test]
fn budget_is_never_exceeded() {
    let rt = rt(4, Determinism::FixedThreads);
    let in_use = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    let mut refused = 0;
    for i in 0..200u32 {
        let (in_use, peak) = (in_use.clone(), peak.clone());
        let mode = if i % 3 == 0 {
            TaskMode::Parallel { max_cores: 3 }
        } else {
            TaskMode::Single
        };
        let h = rt.submit(spec(i, mode), move |ctx| {
            let now = in_use.fetch_add(ctx.cores(), Ordering::SeqCst) + ctx.cores();
            peak.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_micros(200));
            in_use.fetch_sub(ctx.cores(), Ordering::SeqCst);
            Ok(ctx.cores())
        });
        handles.push(h);
        assert!(rt.free_cores() <= 4);
    }
    for h in handles {
        match h.wait() {
            Ok(c) => assert!((1..=3).contains(&c)),
            Err(TaskError::Refused { .. }) => refused += 1,
            Err(e) => panic!("{e}"),
        }
    }
    assert!(
        peak.load(Ordering::SeqCst) <= 4,
        "peak {}",
        peak.load(Ordering::SeqCst)
    );
    assert!(refused > 0, "the stress test should hit a full budget");
    // Every core came back.
    let t0 = std::time::Instant::now();
    while rt.free_cores() != 4 && t0.elapsed().as_secs() < 5 {
        std::thread::yield_now();
    }
    assert_eq!(rt.free_cores(), 4);
}

#[test]
fn refused_task_has_budget_code() {
    let rt = rt(1, Determinism::FixedThreads);
    let (tx, rx) = crossbeam_channel::bounded::<()>(0);
    let busy = rt.submit(spec(1, TaskMode::Single), move |_| {
        rx.recv().ok();
        Ok(())
    });
    let refused = rt.submit(spec(2, TaskMode::Single), |_| Ok(()));
    let err = refused.wait().unwrap_err();
    assert_eq!(err.code().as_str(), "runtime.budget");
    tx.send(()).unwrap();
    busy.wait().unwrap();
}

#[test]
fn panicking_task_reports_and_pool_keeps_working() {
    let rt = rt(2, Determinism::FixedThreads);
    let err = rt
        .submit(
            spec(1, TaskMode::Parallel { max_cores: 2 }),
            |ctx| -> Result<(), TaskError> {
                ctx.par_for(100, |r| {
                    if r.contains(&57) {
                        panic!("boom at 57");
                    }
                });
                Ok(())
            },
        )
        .wait()
        .unwrap_err();
    assert!(
        matches!(&err, TaskError::Panicked { message } if message.contains("boom")),
        "{err:?}"
    );
    assert_eq!(err.code().as_str(), "runtime.panicked");
    assert_eq!(
        rt.submit(spec(2, TaskMode::Single), |_| Ok(5)).wait(),
        Ok(5)
    );
    let t0 = std::time::Instant::now();
    while rt.free_cores() != 2 && t0.elapsed().as_secs() < 5 {
        std::thread::yield_now();
    }
    assert_eq!(rt.free_cores(), 2);
}

#[test]
fn cancelled_task_returns_cancelled() {
    let rt = rt(2, Determinism::FixedThreads);
    let (started_tx, started_rx) = crossbeam_channel::bounded(1);
    let h = rt.submit(
        spec(1, TaskMode::Single),
        move |ctx| -> Result<(), TaskError> {
            started_tx.send(()).unwrap();
            loop {
                if ctx.is_cancelled() {
                    return Err(TaskError::Cancelled);
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        },
    );
    started_rx.recv().unwrap();
    h.cancel();
    let err = h.wait().unwrap_err();
    assert_eq!(err, TaskError::Cancelled);
    assert_eq!(err.code().as_str(), "runtime.cancelled");
}

#[test]
fn task_failure_carries_its_code() {
    let rt = rt(1, Determinism::FixedThreads);
    let err = rt
        .submit(spec(1, TaskMode::Single), |_| -> Result<(), TaskError> {
            Err(TaskError::Failed {
                code: fem_ids::codes::ASSEMBLY_NONFINITE,
                message: "NaN in cell 4".into(),
            })
        })
        .wait()
        .unwrap_err();
    assert_eq!(err.code().as_str(), "assembly.nonfinite");
}

#[test]
fn try_result_polls() {
    let rt = rt(1, Determinism::FixedThreads);
    let (tx, rx) = crossbeam_channel::bounded::<()>(0);
    let mut h = rt.submit(spec(1, TaskMode::Single), move |_| {
        rx.recv().ok();
        Ok(3)
    });
    assert!(h.try_result().is_none());
    tx.send(()).unwrap();
    let t0 = std::time::Instant::now();
    loop {
        if let Some(r) = h.try_result() {
            assert_eq!(r, Ok(3));
            break;
        }
        assert!(t0.elapsed().as_secs() < 5);
        std::thread::yield_now();
    }
}

#[test]
fn io_threads_run_futures() {
    let rt = rt(2, Determinism::FixedThreads);
    let t = rt.io().spawn(async {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        41 + 1
    });
    assert_eq!(t.wait(), Ok(42));
    let t = rt.io().spawn(async { panic!("io boom") });
    let r: Result<(), _> = t.wait();
    assert!(matches!(r, Err(TaskError::Panicked { .. })));
}

#[test]
fn config_validation() {
    let ok = RuntimeConfig::with_cores(4);
    assert!(ok.validate().is_ok());
    assert_eq!(ok.io_threads, 2);
    assert_eq!(RuntimeConfig::with_cores(1).io_threads, 1);
    let bad = |c: RuntimeConfig| {
        let e = Runtime::new(c).unwrap_err();
        assert_eq!(e.code().as_str(), "runtime.invalid_config");
    };
    bad(RuntimeConfig {
        cores: 0,
        ..ok.clone()
    });
    bad(RuntimeConfig {
        io_threads: 0,
        ..ok.clone()
    });
    bad(RuntimeConfig {
        io_threads: 5,
        ..ok.clone()
    });
    bad(RuntimeConfig {
        module_reserve: 4,
        ..ok.clone()
    });
    bad(RuntimeConfig {
        determinism: Determinism::Full { chunk: 0 },
        ..ok.clone()
    });
    bad(RuntimeConfig {
        affinity: Affinity::List(vec![0]),
        ..ok.clone()
    });
    assert!(RuntimeConfig::auto().cores >= 1);
}

#[test]
fn module_reserve_shrinks_the_kernel_budget() {
    let rt = Runtime::new(RuntimeConfig {
        module_reserve: 1,
        ..RuntimeConfig::with_cores(3)
    })
    .unwrap();
    assert_eq!(rt.budget_cores(), 2);
    assert_eq!(rt.free_cores(), 2);
}

#[test]
fn affinity_parsing() {
    assert_eq!(Affinity::parse("off").unwrap(), Affinity::Off);
    assert_eq!(Affinity::parse("compact").unwrap(), Affinity::Compact);
    assert_eq!(
        Affinity::parse("0-3,8").unwrap(),
        Affinity::List(vec![0, 1, 2, 3, 8])
    );
    assert!(Affinity::parse("3-1").is_err());
    assert!(Affinity::parse("x").is_err());
    // Pinning on is accepted everywhere (ignored where unsupported).
    let rt = Runtime::new(RuntimeConfig {
        affinity: Affinity::Compact,
        ..RuntimeConfig::with_cores(2)
    })
    .unwrap();
    assert_eq!(
        rt.submit(spec(1, TaskMode::Single), |_| Ok(1)).wait(),
        Ok(1)
    );
}

#[test]
fn parts_cut_as_documented() {
    use crate::reduce::parts;
    assert_eq!(
        parts(10, 3, Determinism::FixedThreads),
        vec![0..3, 3..6, 6..10]
    );
    assert_eq!(parts(2, 8, Determinism::FixedThreads), vec![0..1, 1..2]);
    assert_eq!(
        parts(10, 3, Determinism::Full { chunk: 4 }),
        vec![0..4, 4..8, 8..10]
    );
    assert_eq!(
        parts(10, 16, Determinism::Full { chunk: 4 }),
        vec![0..4, 4..8, 8..10]
    );
    assert!(parts(0, 3, Determinism::FixedThreads).is_empty());
}

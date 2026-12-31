use std::sync::Arc;

use fem_ids::{HistoryId, ModuleId, codes, warnings};
use fem_pxf::{ArrayMeta, DType, PxfBuilder, PxfObject, types};
use fem_runtime::{Runtime, RuntimeConfig, TaskCtx, TaskMode, TaskSpec};
use fem_shm::{Backing, SegmentSpec};
use fem_units::Unit;
use serde_json::json;

use crate::*;

fn with_ctx<R: Send + 'static>(cores: usize, f: impl FnOnce(&TaskCtx) -> R + Send + 'static) -> R {
    let rt = Runtime::new(RuntimeConfig::with_cores(cores)).unwrap();
    let spec = TaskSpec {
        id: fem_ids::TaskId(1),
        name: "test",
        mode: TaskMode::Parallel { max_cores: cores },
    };
    rt.submit(spec, move |ctx| Ok(f(ctx))).wait().unwrap()
}

fn store(limit: u64) -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = StoreConfig::new(dir.path().join("spill"), dir.path().join("cache"));
    cfg.limit = limit;
    cfg.history_chunk_bytes = 4 * 8 * 3; // tiny chunks: 4 entries of 3 values
    (dir, Store::new(cfg).unwrap())
}

fn vector(s: &Store, vals: &[f64]) -> PxfObject {
    let mut b = PxfBuilder::of::<types::Vector>(s.allocator(), json!({}));
    let slot = b
        .array(
            "values",
            DType::F64,
            &[vals.len()],
            Some(Unit::parse("m").unwrap()),
        )
        .unwrap();
    b.fill_from(slot, vals).unwrap();
    b.finish().unwrap()
}

fn entry(n: usize) -> ArrayMeta {
    ArrayMeta {
        dtype: DType::F64,
        shape: [n].into_iter().collect(),
        unit: Some(Unit::parse("m").unwrap()),
    }
}

#[test]
fn budget_counts_segments_in_and_out() {
    let (_d, mut s) = store(1 << 20);
    assert_eq!(s.budget().used(), 0);
    let v = vector(&s, &[1.0; 100]);
    let used = s.budget().used();
    assert!(used >= 800, "{used}");
    let id = s.put(v, Owner::Kernel("mesh")).unwrap();
    s.drop_ref(id).unwrap();
    assert_eq!(s.budget().used(), 0, "freed when the last reference went");
    assert!(s.budget().peak() >= used);
}

#[test]
fn budget_accounting_under_many_threads() {
    // The real allocator on real threads; `budget.rs` has the loom models.
    let budget = Budget::new(1 << 30, 0.85);
    let alloc = Arc::new(fem_shm::Allocator::new(StoreHook::new(budget.clone())));
    let hs: Vec<_> = (0..8)
        .map(|t| {
            let a = alloc.clone();
            std::thread::spawn(move || {
                for i in 0..200 {
                    let seg = a
                        .alloc(SegmentSpec {
                            bytes: 64 * (1 + (i + t) % 7),
                            backing: Backing::Heap,
                        })
                        .unwrap();
                    drop(seg);
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    assert_eq!(budget.used(), 0);
    assert!(budget.peak() >= 64);
}

#[test]
fn put_deduplicates_by_content() {
    let (_d, mut s) = store(1 << 20);
    let a = s
        .put(vector(&s, &[1.0, 2.0]), Owner::Kernel("mesh"))
        .unwrap();
    let b = s
        .put(vector(&s, &[1.0, 2.0]), Owner::Kernel("mesh"))
        .unwrap();
    let c = s
        .put(vector(&s, &[1.0, 3.0]), Owner::Kernel("mesh"))
        .unwrap();
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_eq!(s.info(a).unwrap().refs, 2);
    s.drop_ref(a).unwrap();
    assert!(s.info(a).is_some());
    s.drop_ref(a).unwrap();
    assert!(s.info(a).is_none());
    assert_eq!(s.drop_ref(a).unwrap_err().code(), codes::STORE_NOT_FOUND);
}

#[test]
fn reservations_fail_early_and_return_bytes() {
    let (_d, mut s) = store(1000);
    let r1 = s.reserve(600, Owner::Kernel("mesh")).unwrap();
    let e = s
        .reserve(600, Owner::Module(ModuleId::new("m")))
        .unwrap_err();
    assert_eq!(e.code(), codes::STORE_RESERVE_IMPOSSIBLE);
    assert_eq!(s.budget().free(), 400);
    drop(r1);
    assert_eq!(s.budget().free(), 1000);
    assert_eq!(
        s.reserve(1001, Owner::Kernel("mesh")).unwrap_err().code(),
        codes::STORE_RESERVE_IMPOSSIBLE
    );
}

/// Bytes that fit before spilling starts.
fn room(s: &Store) -> u64 {
    s.budget().spill_at() - s.budget().used()
}

/// [10-1]: spilling started at the limit, where the run is stopped.
#[test]
fn spilling_starts_well_below_the_limit() {
    with_ctx(1, |ctx| {
        let (_d, mut s) = store(100_000);
        let ids: Vec<_> = (0..9)
            .map(|i| {
                let v = vector(&s, &vec![i as f64; 1000]);
                s.put(v, Owner::Kernel("mesh")).unwrap()
            })
            .collect();
        assert_eq!(s.budget().used(), 72_000);
        // 80 % would be in use; it goes below 70 %.
        s.make_room(ctx, 8_000).unwrap();
        assert_eq!(s.budget().used(), 56_000);
        let on_disk = |i: &&fem_ids::ObjectId| s.info(**i).unwrap().residence != Residence::Ram;
        assert_eq!(ids.iter().filter(on_disk).count(), 2);
        // What cannot go to disk may fill the budget to its limit.
        let _held: Vec<_> = ids.iter().map(|i| s.get(ctx, *i).unwrap()).collect();
        s.make_room(ctx, 40_000).unwrap();
        assert!(s.make_room(ctx, 50_000).is_err());
    });
}

#[test]
fn spill_and_reload_keep_the_hash_and_follow_next_use() {
    with_ctx(2, |ctx| {
        let (_d, mut s) = store(64 * 1024);
        let ids: Vec<_> = (0..4)
            .map(|i| {
                let v = vector(&s, &vec![i as f64; 1000]); // 8000 bytes each
                s.put(v, Owner::Kernel("mesh")).unwrap()
            })
            .collect();
        let hashes: Vec<_> = ids.iter().map(|&i| s.hash_of(i).unwrap()).collect();
        s.hint_next_use(ids[0], Some(StageTick(5)));
        s.hint_next_use(ids[1], Some(StageTick(50)));
        s.hint_next_use(ids[2], Some(StageTick(1)));
        // ids[3] has no known next use: it goes first, then the furthest.
        s.set_tick(StageTick(1));
        let free = room(&s);
        s.make_room(ctx, free + 10_000).unwrap();
        assert!(matches!(
            s.info(ids[3]).unwrap().residence,
            Residence::Disk { .. }
        ));
        assert!(matches!(
            s.info(ids[1]).unwrap().residence,
            Residence::Disk { .. }
        ));
        assert_eq!(s.info(ids[0]).unwrap().residence, Residence::Ram);
        assert_eq!(s.info(ids[2]).unwrap().residence, Residence::Ram);
        let w = s.take_warnings();
        assert!(w.iter().any(|w| w.code == warnings::STORE_SPILLING));
        for (i, id) in ids.iter().enumerate() {
            let obj = s.get(ctx, *id).unwrap();
            assert_eq!(obj.content_hash(), hashes[i]);
            let vals = obj.array("values").unwrap().to_vec::<f64>().unwrap();
            assert_eq!(vals[999], i as f64);
        }
        assert!(matches!(
            s.info(ids[1]).unwrap().residence,
            Residence::Both { .. }
        ));
    });
}

#[test]
fn without_a_known_next_use_the_least_recently_used_goes_first() {
    with_ctx(1, |ctx| {
        let (_d, mut s) = store(64 * 1024);
        let mut put = |x: f64| {
            let v = vector(&s, &vec![x; 1000]);
            s.put(v, Owner::Kernel("mesh")).unwrap()
        };
        let ids = [put(0.0), put(1.0), put(2.0)];
        s.get(ctx, ids[0]).unwrap();
        let v = vector(&s, &vec![1.0; 1000]);
        s.put(v, Owner::Kernel("mesh")).unwrap(); // ids[1] again
        let gone = |s: &mut Store| {
            let free = room(s);
            s.make_room(ctx, free + 1).unwrap();
            let on_disk = |i: &fem_ids::ObjectId| s.info(*i).unwrap().residence != Residence::Ram;
            ids.iter().filter(|i| on_disk(i)).count()
        };
        assert_eq!(gone(&mut s), 1);
        assert_ne!(s.info(ids[2]).unwrap().residence, Residence::Ram);
        assert_eq!(gone(&mut s), 2);
        assert_ne!(s.info(ids[0]).unwrap().residence, Residence::Ram);
        assert_eq!(s.info(ids[1]).unwrap().residence, Residence::Ram);
    });
}

#[test]
fn held_and_pinned_objects_are_not_spilled() {
    with_ctx(1, |ctx| {
        let (_d, mut s) = store(1 << 20);
        let a = s
            .put(vector(&s, &[1.0; 100]), Owner::Kernel("mesh"))
            .unwrap();
        let b = s
            .put(vector(&s, &[2.0; 100]), Owner::Kernel("mesh"))
            .unwrap();
        let c = s
            .put(vector(&s, &[3.0; 100]), Owner::Kernel("mesh"))
            .unwrap();
        let held: Arc<PxfObject> = s.get(ctx, a).unwrap();
        let _lease = held.array("values").unwrap().segment().try_read().unwrap();
        s.pin(b).unwrap();
        assert_eq!(s.spill_all(ctx).unwrap(), 1);
        assert_eq!(s.info(a).unwrap().residence, Residence::Ram);
        assert_eq!(s.info(b).unwrap().residence, Residence::Ram);
        assert!(matches!(
            s.info(c).unwrap().residence,
            Residence::Disk { .. }
        ));
    });
}

#[test]
fn over_budget_lists_holders() {
    with_ctx(1, |ctx| {
        let (_d, mut s) = store(10_000);
        let v = vector(&s, &[1.0; 800]);
        let id = s.put(v, Owner::Module(ModuleId::new("big"))).unwrap();
        let _keep = s.get(ctx, id).unwrap();
        let e = s
            .alloc(
                ctx,
                SegmentSpec {
                    bytes: 8000,
                    backing: Backing::Heap,
                },
                &Owner::Kernel("assembly"),
            )
            .unwrap_err();
        assert_eq!(e.code(), codes::STORE_OVER_BUDGET);
        assert!(e.to_string().contains("module:big"), "{e}");
    });
}

#[test]
fn warnings_for_big_allocations_hints_and_growth() {
    with_ctx(1, |ctx| {
        let (_d, mut s) = store(100_000);
        let m = Owner::Module(ModuleId::new("leaky"));
        s.set_hint(m.clone(), 1000);
        let _seg = s
            .alloc(
                ctx,
                SegmentSpec {
                    bytes: 30_000,
                    backing: Backing::Heap,
                },
                &m,
            )
            .unwrap();
        let w = s.take_warnings();
        assert!(w.iter().any(|w| w.message.contains("25%")), "{w:?}");
        for i in 0..12 {
            let v = vector(&s, &vec![i as f64; 200]);
            s.put(v, m.clone()).unwrap();
            s.end_iteration();
        }
        let w = s.take_warnings();
        assert!(w.iter().all(|w| w.code == warnings::STORE_HIGH_USAGE));
        assert!(w.iter().any(|w| w.message.contains("memory hint")), "{w:?}");
        assert!(
            w.iter().any(|w| w.message.contains("last 10 iterations")),
            "{w:?}"
        );
    });
}

fn plain_combine(entries: &[Vec<f64>], w: &[f64]) -> Vec<f64> {
    let n = entries[0].len();
    (0..n)
        .map(|c| {
            let mut s = 0.0;
            for (k, wk) in w.iter().enumerate() {
                s += wk * entries[entries.len() - 1 - k][c];
            }
            s
        })
        .collect()
}

#[test]
fn history_append_read_drop_and_capacity() {
    with_ctx(2, |ctx| {
        let (_d, mut s) = store(1 << 20);
        let h = s
            .history_open(entry(3), Some(6), Owner::Module(ModuleId::new("bdf")))
            .unwrap();
        for i in 0..6 {
            s.history_append(ctx, h, &[i as f64, 10.0 + i as f64, 0.5])
                .unwrap();
        }
        let e = s.history_append(ctx, h, &[0.0; 3]).unwrap_err();
        assert_eq!(e.code(), codes::STORE_HISTORY_FULL);
        assert_eq!(
            s.history_append(ctx, h, &[0.0; 2]).unwrap_err().code(),
            codes::STORE_HISTORY_SHAPE
        );
        assert_eq!(s.history_read(ctx, h, 0).unwrap()[0], 5.0);
        assert_eq!(s.history_read(ctx, h, 5).unwrap()[0], 0.0);
        assert_eq!(
            s.history_read(ctx, h, 6).unwrap_err().code(),
            codes::STORE_HISTORY_RANGE
        );
        s.history_drop_oldest(h, 2).unwrap();
        s.history_drop_newest(h, 1).unwrap();
        let info = s.history_info(h).unwrap();
        assert_eq!(info.len, 3);
        assert_eq!(s.history_read(ctx, h, 0).unwrap()[0], 4.0);
        assert_eq!(s.history_read(ctx, h, 2).unwrap()[0], 2.0);
        // Room again after drops.
        s.history_append(ctx, h, &[7.0, 0.0, 0.0]).unwrap();
        assert_eq!(s.history_read(ctx, h, 0).unwrap()[0], 7.0);
        s.history_close(h).unwrap();
        assert_eq!(
            s.history_info(h).unwrap_err().code(),
            codes::STORE_HISTORY_UNKNOWN
        );
        assert_eq!(
            s.history_info(HistoryId(99)).unwrap_err().code(),
            codes::STORE_HISTORY_UNKNOWN
        );
    });
}

/// The values of a combined vector.
fn vals(a: fem_pxf::PxfArray) -> Vec<f64> {
    a.read().unwrap().as_slice::<f64>().unwrap().to_vec()
}

fn combine_run(cores: usize, mode: SumMode) -> (Vec<f64>, Vec<f64>) {
    with_ctx(cores, move |ctx| {
        let (_d, mut s) = store(1 << 22);
        let n = 3;
        let h = s
            .history_open(entry(n), None, Owner::Kernel("state"))
            .unwrap();
        let mut entries = Vec::new();
        for i in 0..23 {
            let e: Vec<f64> = (0..n).map(|c| ((i * 7 + c) as f64).sin() * 1e3).collect();
            s.history_append(ctx, h, &e).unwrap();
            entries.push(e);
        }
        // Spill the older chunks: reads come back from disk.
        let free = room(&s);
        s.make_room(ctx, free + 1).ok();
        let w: Vec<f64> = (0..20).map(|k| 1.0 / (1.0 + k as f64)).collect();
        let a = s.history_combine(ctx, h, &w, mode).unwrap();
        assert!(a.segment().is_sealed());
        assert_eq!(a.shape(), &[n][..]);
        assert_eq!(a.meta().unit, Some(Unit::parse("m").unwrap()));
        let got = vals(a);
        (got, plain_combine(&entries, &w))
    })
}

#[test]
fn history_combine_matches_a_plain_loop_for_any_thread_count() {
    let (p1, want) = combine_run(1, SumMode::Plain);
    assert_eq!(p1, want, "plain mode is the same loop");
    let (k1, _) = combine_run(1, SumMode::Kahan);
    let (k16, _) = combine_run(16, SumMode::Kahan);
    assert_eq!(k1, k16, "bit for bit across thread counts");
    for (a, b) in k1.iter().zip(&want) {
        assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0));
    }
}

#[test]
fn history_chunks_spill_and_reload() {
    with_ctx(1, |ctx| {
        let (_d, mut s) = store(1 << 20);
        let h = s
            .history_open(entry(3), None, Owner::Kernel("state"))
            .unwrap();
        for i in 0..10 {
            s.history_append(ctx, h, &[i as f64; 3]).unwrap();
        }
        s.spill_history_chunks(u64::MAX).unwrap();
        let info = s.history_info(h).unwrap();
        assert_eq!(info.per_chunk, 4);
        assert_eq!(info.chunks_disk, 2, "{info:?}");
        assert_eq!(info.chunks_ram, 1);
        for k in 0..10 {
            assert_eq!(s.history_read(ctx, h, k).unwrap()[1], (9 - k) as f64);
        }
        s.history_drop_oldest(h, 5).unwrap();
        assert_eq!(s.history_info(h).unwrap().chunks_disk, 1);
    });
}

#[test]
fn step_stage_commit_and_discard() {
    with_ctx(1, |ctx| {
        let (_d, mut s) = store(1 << 20);
        let h = s
            .history_open(entry(1), None, Owner::Kernel("state"))
            .unwrap();
        for i in 0..5 {
            s.history_append(ctx, h, &[i as f64]).unwrap();
        }
        s.qp_open(ctx, "plastic_strain", 16, Owner::Kernel("qp_state"))
            .unwrap();
        s.qp_committed("plastic_strain")
            .unwrap()
            .try_write()
            .unwrap()
            .as_mut_slice::<f64>()
            .unwrap()
            .copy_from_slice(&[1.0, 2.0]);

        // A rejected step leaves nothing behind.
        let st = s.begin_step().unwrap();
        s.history_append(ctx, h, &[100.0]).unwrap();
        assert_eq!(
            s.history_read(ctx, h, 0).unwrap(),
            vec![100.0],
            "seen in the step"
        );
        s.qp_trial("plastic_strain")
            .unwrap()
            .try_write()
            .unwrap()
            .as_mut_slice::<f64>()
            .unwrap()[0] = 9.0;
        st.discard(&mut s);
        assert_eq!(s.history_info(h).unwrap().len, 5);
        assert_eq!(s.history_read(ctx, h, 0).unwrap(), vec![4.0]);
        let q = s
            .qp_committed("plastic_strain")
            .unwrap()
            .try_read()
            .unwrap();
        assert_eq!(q.as_slice::<f64>().unwrap(), &[1.0, 2.0]);
        drop(q);

        // An accepted step: drop the newest two, append three, drop the oldest.
        let st = s.begin_step().unwrap();
        assert_eq!(
            s.qp_trial("plastic_strain")
                .unwrap()
                .try_read()
                .unwrap()
                .as_slice::<f64>()
                .unwrap(),
            &[1.0, 2.0],
            "trial starts as committed"
        );
        s.history_drop_newest(h, 2).unwrap();
        for v in [10.0, 11.0, 12.0] {
            s.history_append(ctx, h, &[v]).unwrap();
        }
        s.history_drop_oldest(h, 1).unwrap();
        let seen: Vec<f64> = (0..5)
            .map(|k| s.history_read(ctx, h, k).unwrap()[0])
            .collect();
        assert_eq!(seen, vec![12.0, 11.0, 10.0, 2.0, 1.0]);
        assert!(s.checkpoint(ctx, &_d.path().join("ck"), &[], &[h]).is_err());
        s.qp_trial("plastic_strain")
            .unwrap()
            .try_write()
            .unwrap()
            .as_mut_slice::<f64>()
            .unwrap()[0] = 9.0;
        st.commit(&mut s, ctx).unwrap();
        let after: Vec<f64> = (0..5)
            .map(|k| s.history_read(ctx, h, k).unwrap()[0])
            .collect();
        assert_eq!(after, seen);
        let q = s
            .qp_committed("plastic_strain")
            .unwrap()
            .try_read()
            .unwrap();
        assert_eq!(q.as_slice::<f64>().unwrap(), &[9.0, 2.0]);
    });
}

#[test]
fn state_set_swaps_without_copy() {
    with_ctx(1, |ctx| {
        let (_d, mut s) = store(1 << 20);
        let mut st = StateSet::new(&mut s, ctx, 2, 64, &Owner::Kernel("state")).unwrap();
        let ids: Vec<_> = st.scratch().iter().map(|g| g.id()).collect();
        st.swap();
        let now: Vec<_> = st.committed().iter().map(|g| g.id()).collect();
        assert_eq!(ids, now);
        assert_eq!(s.budget().used(), 4 * 64);
    });
}

#[test]
fn cache_hit_miss_and_corruption() {
    let (d, mut s) = store(1 << 20);
    let key = CacheKey::new(
        &ModuleId::new("fit"),
        "1.0",
        &json!({"alpha": 0.5, "mesh": "ab"}),
    );
    let same = CacheKey::new(
        &ModuleId::new("fit"),
        "1.0",
        &json!({"mesh": "ab", "alpha": 0.5}),
    );
    assert_eq!(key, same, "key order does not matter");
    assert!(s.cache_get(&key).unwrap().is_none());
    let v = vector(&s, &[1.0, 2.0, 3.0]);
    let h = v.content_hash();
    s.cache_put(&key, &v).unwrap();
    assert_eq!(s.cache_get(&key).unwrap().unwrap().content_hash(), h);

    // Flip one byte of the cached array: detected, removed, a miss.
    let path = d
        .path()
        .join("cache")
        .join(format!("{}.pxfb", key.hash().to_hex()));
    let mut bytes = std::fs::read(&path).unwrap();
    let n = bytes.len();
    bytes[n - 40] ^= 0xff;
    std::fs::write(&path, bytes).unwrap();
    assert!(s.cache_get(&key).unwrap().is_none());
    assert!(!path.exists());
    let w = s.take_warnings();
    assert_eq!(w[0].code, codes::STORE_CACHE_CORRUPT);
}

#[test]
fn checkpoint_restore_round_trip() {
    with_ctx(2, |ctx| {
        let (d, mut s) = store(1 << 20);
        let a = s
            .put(vector(&s, &[1.0, 2.0]), Owner::Module(ModuleId::new("m")))
            .unwrap();
        let ha = s.hash_of(a).unwrap();
        let h = s
            .history_open(entry(2), Some(8), Owner::Kernel("state"))
            .unwrap();
        for i in 0..6 {
            s.history_append(ctx, h, &[i as f64, -(i as f64)]).unwrap();
        }
        s.history_drop_oldest(h, 1).unwrap();
        s.qp_open(ctx, "q", 8, Owner::Kernel("qp_state")).unwrap();
        s.qp_committed("q")
            .unwrap()
            .try_write()
            .unwrap()
            .as_mut_slice::<f64>()
            .unwrap()[0] = 3.5;
        let ck = d.path().join("ck1");
        // Twice the same object: two parts of the state that are equal.
        s.checkpoint(ctx, &ck, &[a, a], &[h]).unwrap();
        let w = vec![0.5, 0.25, 0.125];
        let want = vals(s.history_combine(ctx, h, &w, SumMode::Kahan).unwrap());

        // Restart: a new store reads the checkpoint.
        let (_d2, mut s2) = store(1 << 20);
        let rep = s2.restore(ctx, &ck).unwrap();
        assert_eq!(rep.objects, vec![a]);
        assert_eq!(rep.histories, vec![h]);
        assert_eq!(s2.hash_of(a).unwrap(), ha);
        assert_eq!(s2.history_info(h).unwrap().len, 5);
        assert_eq!(s2.history_info(h).unwrap().capacity, Some(8));
        assert_eq!(
            vals(s2.history_combine(ctx, h, &w, SumMode::Kahan).unwrap()),
            want
        );
        let q = s2.qp_committed("q").unwrap().try_read().unwrap();
        assert_eq!(q.as_slice::<f64>().unwrap()[0], 3.5);
        drop(q);
        // New ids continue after the restored ones.
        let b = s2.put(vector(&s2, &[9.0]), Owner::Kernel("mesh")).unwrap();
        assert!(b.0 > a.0);
        let h2 = s2
            .history_open(entry(1), None, Owner::Kernel("state"))
            .unwrap();
        assert!(h2.0 > h.0);

        // A folder without a manifest is an incomplete checkpoint.
        std::fs::remove_file(ck.join(MANIFEST)).unwrap();
        let (_d3, mut s3) = store(1 << 20);
        assert_eq!(
            s3.restore(ctx, &ck).unwrap_err().code(),
            codes::STORE_CHECKPOINT_INCOMPLETE
        );
    });
}

#[test]
fn tiny_budget_spills_and_gives_identical_results() {
    // The same work with a roomy and a tiny budget: the tiny one spills
    // objects and history chunks and still gives the same numbers.
    fn run(limit: u64) -> (Vec<f64>, Vec<fem_ids::Hash256>, bool) {
        with_ctx(2, move |ctx| {
            let (_d, mut s) = store(limit);
            let h = s
                .history_open(entry(3), None, Owner::Kernel("state"))
                .unwrap();
            let mut hashes = Vec::new();
            let mut ids = Vec::new();
            for i in 0..12 {
                let v = vector(&s, &vec![i as f64 * 0.1; 200]);
                let need = v.nbytes() as u64;
                let id = s.put(v, Owner::Kernel("mesh")).unwrap();
                s.hint_next_use(id, Some(StageTick(100 - i)));
                ids.push(id);
                s.make_room(ctx, need).unwrap();
                s.history_append(ctx, h, &[i as f64, 1.0, 2.0]).unwrap();
            }
            for id in &ids {
                hashes.push(s.get(ctx, *id).unwrap().content_hash());
            }
            let spilled = s
                .take_warnings()
                .iter()
                .any(|w| w.code == warnings::STORE_SPILLING);
            let w = vec![1.0; 12];
            (
                vals(s.history_combine(ctx, h, &w, SumMode::Kahan).unwrap()),
                hashes,
                spilled,
            )
        })
    }
    let (a, ha, sa) = run(1 << 24);
    let (b, hb, sb) = run(8 * 1024);
    assert!(!sa);
    assert!(sb, "the tiny budget spilled");
    assert_eq!(a, b);
    assert_eq!(ha, hb);
}

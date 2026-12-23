//! Topology build time and memory on a large hex mesh (LLD fem-mesh,
//! Tests: "10M-cell hex mesh benchmark for topology build time and
//! memory").
//!
//! `cargo bench -p fem-mesh --bench topology`. The mesh is an n^3 grid of
//! unit hexes with n = cbrt(FEM_BENCH_CELLS), default 10,000,000 cells
//! (n = 216, 10,077,696 cells); FEM_BENCH_CORES sets the cores (default:
//! all). Each sample builds what a hex run needs from scratch: cell to
//! edges and faces, face to cells, and the orientations. The memory the
//! topology holds afterwards is printed once.

use std::sync::Arc;

use criterion::{Criterion, criterion_group, criterion_main};
use fem_mesh::{Mesh, RefCellRegistry, Topology, TopologyNeeds};
use fem_pxf::{DType, PxfBuilder, types};
use fem_runtime::{Runtime, RuntimeConfig, TaskMode, TaskSpec};
use fem_shm::{Allocator, NoopHook};

fn env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn hex_grid(n: usize) -> Arc<Mesh> {
    let alloc = Allocator::new(Arc::new(NoopHook));
    let meta = serde_json::json!({"dim": 3, "gdim": 3, "node_ordering": "pxf-1",
        "cell_blocks": [{"cell_type": "hex8"}]});
    let np = (n + 1).pow(3);
    let mut b = PxfBuilder::of::<types::Mesh>(&alloc, meta);
    let p = b
        .array("points", DType::F64, &[np, 3], Some("m".parse().unwrap()))
        .unwrap();
    let c = b
        .array("blocks/0/connectivity", DType::I32, &[n.pow(3), 8], None)
        .unwrap();
    let m = n + 1;
    b.fill(p, |x: &mut [f64]| {
        for (q, pt) in x.chunks_exact_mut(3).enumerate() {
            pt[0] = (q % m) as f64;
            pt[1] = ((q / m) % m) as f64;
            pt[2] = (q / (m * m)) as f64;
        }
    })
    .unwrap();
    let id = |i: usize, j: usize, k: usize| ((k * m + j) * m + i) as i32;
    b.fill(c, |w: &mut [i32]| {
        for (cell, row) in w.chunks_exact_mut(8).enumerate() {
            let (i, j, k) = (cell % n, (cell / n) % n, cell / (n * n));
            for (v, r) in row.iter_mut().enumerate() {
                *r = id(i + (v & 1), j + ((v >> 1) & 1), k + (v >> 2));
            }
        }
    })
    .unwrap();
    Arc::new(Mesh::from_pxf(b.finish().unwrap(), &RefCellRegistry::builtin()).unwrap())
}

fn bench(c: &mut Criterion) {
    let cells = env("FEM_BENCH_CELLS", 10_000_000);
    let n = (cells as f64).cbrt().ceil().max(1.0) as usize;
    let cores = env(
        "FEM_BENCH_CORES",
        std::thread::available_parallelism().map_or(1, |p| p.get()),
    );
    let mesh = hex_grid(n);
    let rt = Arc::new(Runtime::new(RuntimeConfig::with_cores(cores)).unwrap());
    let build = {
        let rt = rt.clone();
        move |mesh: Arc<Mesh>| -> usize {
            let spec = TaskSpec {
                id: fem_ids::TaskId(1),
                name: "topology",
                mode: TaskMode::Parallel { max_cores: cores },
            };
            rt.submit(spec, move |ctx| {
                let t = Topology::new(mesh);
                let mut needs = TopologyNeeds::of([(3, 1), (3, 2), (2, 3)]);
                needs.orientations = true;
                t.build_declared(ctx, &needs).unwrap();
                Ok(t.nbytes())
            })
            .wait()
            .unwrap()
        }
    };
    let bytes = build(mesh.clone());
    eprintln!(
        "topology of {} hex cells on {cores} cores: {:.1} MiB held ({:.0} bytes per cell)",
        n.pow(3),
        bytes as f64 / (1 << 20) as f64,
        bytes as f64 / n.pow(3) as f64
    );
    let mut g = c.benchmark_group("topology");
    g.sample_size(10);
    g.bench_function(format!("hex{n}^3 build"), |b| {
        b.iter(|| build(mesh.clone()))
    });
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);

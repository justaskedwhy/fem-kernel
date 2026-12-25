//! Time and peak memory of matrix assembly on a large hex mesh, by block
//! size (LLD fem-assembly, Tests: "10M-cell assembly benchmark").
//!
//! `cargo bench -p fem-assembly --bench assembly`. The mesh is an n^3 grid
//! of hexes with n = cbrt(FEM_BENCH_CELLS), default 10,000,000 cells
//! (n = 216); the form is `inner(grad(u), grad(v))*dx` with the reference
//! evaluator. FEM_BENCH_CORES sets the cores (default: all) and
//! FEM_BENCH_BLOCKS the block sizes (default `256,4096,65536`; 0 is the
//! kernel's own choice). One pass takes minutes at the full size, so each
//! block size is measured once and not by criterion.
//!
//! The matrix alone takes about 3.4 GB at 10M cells. "Peak" is what the
//! process held at most during the pass above what it held before it
//! (Linux only).

use std::sync::Arc;
use std::time::Instant;

use fem_assembly::{AssemblyPlan, Integral, assemble_matrix, sparsity};
use fem_form::{MeasureKind, OutKind, RefKernel, Symbols, parse_form};
use fem_mesh::{CellTypeId, Mesh, RefCellRegistry, Topology};
use fem_pxf::{DType, PxfBuilder, types};
use fem_runtime::{Runtime, RuntimeConfig, TaskCtx, TaskMode, TaskSpec};
use fem_shm::{Allocator, NoopHook};
use fem_space::{DefaultSpace, FunctionSpace, Lagrange};
use fem_units::Unit;

fn env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// n^3 hexes of side 1/n.
fn hex_grid(n: usize) -> Arc<Mesh> {
    let alloc = Allocator::new(Arc::new(NoopHook));
    let meta = serde_json::json!({"dim": 3, "gdim": 3, "node_ordering": "pxf-1",
        "cell_blocks": [{"cell_type": "hex8"}]});
    let m = n + 1;
    let mut b = PxfBuilder::of::<types::Mesh>(&alloc, meta);
    let p = b
        .array("points", DType::F64, &[m.pow(3), 3], Some(Unit::ONE))
        .unwrap();
    let c = b
        .array("blocks/0/connectivity", DType::I32, &[n.pow(3), 8], None)
        .unwrap();
    b.fill(p, |x: &mut [f64]| {
        for (q, pt) in x.chunks_exact_mut(3).enumerate() {
            let at = [q % m, (q / m) % m, q / (m * m)];
            for (x, i) in pt.iter_mut().zip(at) {
                *x = i as f64 / n as f64;
            }
        }
    })
    .unwrap();
    b.fill(c, |w: &mut [i32]| {
        for (cell, row) in w.chunks_exact_mut(8).enumerate() {
            let (i, j, k) = (cell % n, (cell / n) % n, cell / (n * n));
            for (v, r) in row.iter_mut().enumerate() {
                let (i, j, k) = (i + (v & 1), j + ((v >> 1) & 1), k + (v >> 2));
                *r = ((k * m + j) * m + i) as i32;
            }
        }
    })
    .unwrap();
    Arc::new(Mesh::from_pxf(b.finish().unwrap(), &RefCellRegistry::builtin()).unwrap())
}

/// A field of /proc/self/status in bytes; 0 where there is none.
fn status(field: &str) -> u64 {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = text.lines().find(|l| l.starts_with(field));
    let kb = line.and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok());
    kb.unwrap_or(0) * 1024
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 30)
}

fn measure(ctx: &TaskCtx, n: usize, blocks: &[usize]) {
    let el = Lagrange::new(CellTypeId::HEX, 1).unwrap();
    let t = Instant::now();
    let sp = FunctionSpace::build(
        ctx,
        Arc::new(Topology::new(hex_grid(n))),
        vec![Arc::new(el)],
        Arc::new(DefaultSpace { renumber: false }),
        Unit::ONE,
    )
    .unwrap();
    let mut s = Symbols::new(3, 3);
    s.length_unit = Unit::ONE;
    s.trial("u", 1, Unit::ONE).test("v", "u");
    let form = parse_form("inner(grad(u), grad(v))*dx", &s).unwrap();
    let kernel = RefKernel::new(&form, &[0], OutKind::Matrix).unwrap();
    let plan = |b| AssemblyPlan::new(ctx, &sp, MeasureKind::Dx, &[], None, b).unwrap();
    let pattern = Arc::new(sparsity(&sp, &sp, &[&plan(0)], None).unwrap());
    println!(
        "{} cells, {} dofs, {} entries; mesh, space and pattern in {:.1} s, {:.2} GiB held",
        n.pow(3),
        sp.num_dofs(),
        pattern.indices.len(),
        t.elapsed().as_secs_f64(),
        gb(status("VmRSS"))
    );
    println!(
        "{:>8}  {:>8}  {:>9}  {:>9}",
        "block", "time", "cells/s", "peak"
    );
    let mut first: Option<Vec<f64>> = None;
    for &b in blocks {
        let plan = plan(b);
        // 5 sets the high-water mark back to what is held now.
        let reset = std::fs::write("/proc/self/clear_refs", "5").is_ok();
        let before = status("VmRSS");
        let t = Instant::now();
        let integral = Integral {
            kernel: &kernel,
            compiled: &[],
            test: &sp,
            trial: Some(&sp),
            coeffs: &[],
            scale: 1.0,
            time: 0.0,
            degree: None,
            place: Default::default(),
            rules: None,
        };
        let a = assemble_matrix(ctx, &pattern, &[(&plan, integral)], None).unwrap();
        let s = t.elapsed().as_secs_f64();
        let peak = status("VmHWM").saturating_sub(before);
        let peak = match reset {
            true => format!("{:.2} GiB", gb(peak)),
            false => "unknown".into(),
        };
        println!(
            "{b:>8}  {s:>6.1} s  {:>9.0}  {peak:>9}",
            n.pow(3) as f64 / s
        );
        // The order of the additions follows the blocks, so the last bits
        // differ between block sizes, but no more than that.
        // One product is compared, since two matrices do not fit in memory.
        let x: Vec<f64> = (0..sp.num_dofs()).map(|i| (i as f64).sin()).collect();
        let product = a.matvec(&x);
        drop(a);
        match &first {
            None => first = Some(product),
            Some(f) => {
                let off = f.iter().zip(&product).map(|(x, y)| (x - y).abs());
                assert!(off.fold(0.0, f64::max) < 1e-12);
            }
        }
    }
}

fn main() {
    // `cargo test --benches` runs this too, with no `--bench`: a small mesh.
    let small = !std::env::args().any(|a| a == "--bench");
    let cells = if small {
        1000
    } else {
        env("FEM_BENCH_CELLS", 10_000_000)
    };
    let n = (cells as f64).cbrt().ceil().max(1.0) as usize;
    let cores = std::thread::available_parallelism().map_or(1, |p| p.get());
    let cores = env("FEM_BENCH_CORES", cores);
    let blocks = std::env::var("FEM_BENCH_BLOCKS").unwrap_or("256,4096,65536".into());
    let blocks: Vec<usize> = blocks
        .split(',')
        .filter_map(|b| b.trim().parse().ok())
        .collect();
    println!("{cores} cores");
    let rt = Runtime::new(RuntimeConfig::with_cores(cores)).unwrap();
    let spec = TaskSpec {
        id: fem_ids::TaskId(1),
        name: "assembly",
        mode: TaskMode::Parallel { max_cores: cores },
    };
    rt.submit(spec, move |ctx| {
        measure(ctx, n, &blocks);
        Ok(())
    })
    .wait()
    .unwrap();
}

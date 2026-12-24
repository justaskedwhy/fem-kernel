//! `writer/1`: the files, read back.

use std::path::{Path, PathBuf};
use std::process::Command;

use fem_ids::codes;
use fem_mesh::{Orderings, RefCellRegistry};
use fem_pxf::PxfObject;
use fem_pxf::codec::hdf5::read_dataset;

use super::Suite;
use crate::ctx::{Ctx, R, Record, contract, difference, ensure, skip, within};
use crate::{Level, Test, always, problems};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.writer.001",
        purpose: "Every listed file is in out_dir and has a content",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "Names are relative to out_dir, not to the working folder; a file is listed before it is closed.",
        run: exist,
    },
    Test {
        id: "conform.writer.002",
        purpose: "The run record lists every file with its checksum",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "A file is written again after the module has returned.",
        run: checksums,
    },
    Test {
        id: "conform.writer.003",
        purpose: "Read back, the files have the points, cells and values they were given",
        level: Level::Strict,
        needs: vtkhdf,
        expects: codes::CONFORMANCE_ACCURACY,
        causes: "Nodes of a quad or of cells above order 1 in the kernel's order: VTK has another (D-017).",
        run: round_trip,
    },
    Test {
        id: "conform.writer.004",
        purpose: "VTK opens the files",
        level: Level::Strict,
        needs: vtkhdf,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "An attribute or a dataset that the format needs is missing.",
        run: opens,
    },
    super::perf("conform.writer.005"),
];

fn vtkhdf(cx: &Ctx) -> Result<(), String> {
    match cx.has("formats", "vtkhdf") {
        true => Ok(()),
        false => Err("the suite can only read files of the format vtkhdf".into()),
    }
}

fn sample(cx: &mut Ctx) -> R {
    for case in cx.cases.clone() {
        if case.problem.is_some() {
            let mut p = cx.problem(&case)?;
            problems::fill(&mut p, "writer", &cx.reference(), &case.params, "");
            cx.run(&p)?;
            continue;
        }
        // Quads and curved triangles, and several times.
        let mut heat = problems::solution("heat_2d", "quad", 3, 1);
        let mut curved = problems::solution("linear_2d", "tri", 1, 2);
        problems::fixture(&mut curved, "annulus_p2", 0);
        curved.remove("bc");
        let on: Vec<toml::Value> = ["inner", "outer", "bottom", "left"]
            .map(Into::into)
            .to_vec();
        let bc: toml::Table = [
            ("field".to_string(), "u".into()),
            ("on".to_string(), on.into()),
            ("value".to_string(), 1.0.into()),
        ]
        .into_iter()
        .collect();
        curved.insert("bc".into(), vec![toml::Value::from(bc)].into());
        for p in [&mut heat, &mut curved] {
            p.remove("expect");
            problems::fill(p, "writer", &cx.reference(), &case.params, "");
            cx.run(p)?;
        }
    }
    Ok(())
}

/// The calls of a fresh run, whose files are still there, with the paths.
fn written(cx: &mut Ctx) -> R<Vec<(Record, Vec<PathBuf>)>> {
    let from = cx.calls().len();
    sample(cx)?;
    let mut out = Vec::new();
    let all = cx.calls().into_iter().skip(from);
    for c in all.filter(|c| c.name() == "write") {
        let dir = c.params.get("out_dir").and_then(|d| d.as_str());
        let dir = Path::new(dir.unwrap_or(".")).to_path_buf();
        let Ok(r) = &c.outcome else { continue };
        let Some(files) = r.result.get("files").and_then(|f| f.as_array()) else {
            return contract("write returned no files");
        };
        let mut paths = Vec::new();
        for f in files {
            match f.as_str() {
                Some(f) => paths.push(dir.join(f)),
                None => return contract(format!("the name of a file is {f}")),
            }
        }
        out.push((c, paths));
    }
    ensure(out.iter().any(|(_, p)| !p.is_empty()), || {
        "no file was written".into()
    })?;
    Ok(out)
}

fn exist(cx: &mut Ctx) -> R {
    for (c, files) in written(cx)? {
        let dir = c.params["out_dir"].as_str().unwrap_or(".");
        let dir = std::fs::canonicalize(dir).unwrap_or_default();
        for f in files {
            let real = std::fs::canonicalize(&f);
            let Ok(real) = real else {
                return contract(format!("there is no file {}", f.display()));
            };
            ensure(real.starts_with(&dir), || {
                format!("{} is not in out_dir", f.display())
            })?;
            let size = std::fs::metadata(&real).map_or(0, |m| m.len());
            ensure(size > 0, || format!("{} is empty", f.display()))?;
        }
    }
    Ok(())
}

fn checksums(cx: &mut Ctx) -> R {
    for (c, files) in written(cx)? {
        let out = Path::new(c.params["out_dir"].as_str().unwrap_or("."));
        let run = out.parent().unwrap_or(out);
        let report = std::fs::read_to_string(run.join("report.json")).unwrap_or_default();
        for f in files {
            let Ok(bytes) = std::fs::read(&f) else {
                return contract(format!("there is no file {}", f.display()));
            };
            let hash = blake3::hash(&bytes).to_hex().to_string();
            ensure(report.contains(&hash), || {
                format!(
                    "the report has another checksum for {} than the file now",
                    f.display()
                )
            })?;
        }
    }
    Ok(())
}

/// The cells of a mesh in VTK's order: node lists one after the other.
fn vtk_cells(cx: &Ctx, mesh: &PxfObject) -> R<Vec<f64>> {
    let reg = RefCellRegistry::builtin();
    let from = mesh.meta()["node_ordering"].as_str().unwrap_or("pxf-1");
    let o = PxfObject::assemble(mesh.header().clone(), mesh.arrays().clone())?;
    let o = Orderings::builtin().convert(&std::sync::Arc::new(o), from, "vtk", &reg, &cx.alloc)?;
    let blocks = o.meta()["cell_blocks"].as_array().map_or(0, Vec::len);
    let mut out = Vec::new();
    for b in 0..blocks {
        let v: Vec<i32> = o.array(&format!("blocks/{b}/connectivity"))?.to_vec()?;
        out.extend(v.into_iter().map(f64::from));
    }
    Ok(out)
}

fn round_trip(cx: &mut Ctx) -> R {
    for (c, files) in written(cx)? {
        let Some(file) = files.first() else { continue };
        let name = file
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        for (_, o) in c.inputs.iter() {
            let is = |t: &str| o.header().object_type == t;
            if is("Mesh") {
                let want: Vec<f64> = o.array("points")?.to_vec()?;
                let got = read_dataset(file, "/VTKHDF/Points")?;
                ensure(got == wide(&want, o.array("points")?.shape()), || {
                    format!("{name}: other points than the mesh")
                })?;
                let got = read_dataset(file, "/VTKHDF/Connectivity")?;
                ensure(got == vtk_cells(cx, o)?, || {
                    format!("{name}: other cells than the mesh, or its nodes in another order")
                })?;
            } else if is("Field") {
                let field = o.meta()["name"].as_str().unwrap_or("").to_string();
                let a = o.array("values")?;
                let want = wide(&a.to_vec::<f64>()?, a.shape());
                let got = read_dataset(file, &format!("/VTKHDF/PointData/{field}"))?;
                ensure(got.len() == want.len(), || {
                    format!(
                        "{name}: {} numbers of {field}, given {}",
                        got.len(),
                        want.len()
                    )
                })?;
                within(difference(&got, &want), 0.0, || format!("{name}: {field}"))?;
            }
        }
    }
    Ok(())
}

/// VTK has three coordinates everywhere.
fn wide(v: &[f64], shape: &[usize]) -> Vec<f64> {
    match shape {
        [_, 2] => v.chunks_exact(2).flat_map(|c| [c[0], c[1], 0.0]).collect(),
        _ => v.to_vec(),
    }
}

const OPEN: &str = "\
import sys
try:
    from vtkmodules.vtkIOHDF import vtkHDFReader
except ImportError:
    sys.exit(77)
for f in sys.argv[1:]:
    r = vtkHDFReader()
    r.SetFileName(f)
    r.Update()
    g = r.GetOutput()
    if r.GetErrorCode() or not g.GetNumberOfPoints() or not g.GetNumberOfCells():
        sys.exit(f'{f}: {g.GetNumberOfPoints()} points, {g.GetNumberOfCells()} cells')
";

fn opens(cx: &mut Ctx) -> R {
    let files = written(cx)?;
    let files: Vec<PathBuf> = files.into_iter().flat_map(|(_, f)| f).collect();
    let run = Command::new("python3")
        .args(["-I", "-c", OPEN])
        .args(&files)
        .output();
    match run {
        Err(_) => skip("there is no python3 with VTK"),
        Ok(o) if o.status.code() == Some(77) => skip("VTK is not installed for python3"),
        Ok(o) if o.status.success() => Ok(()),
        Ok(o) => contract(String::from_utf8_lossy(&o.stderr).trim().to_string()),
    }
}

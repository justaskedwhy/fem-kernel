//! `fem.ref.vtkhdf`: the solution as VTKHDF files (VTK's HDF5 format),
//! which ParaView opens. There is one file per output time, named
//! `solution_<index>.vtkhdf`, so that ParaView shows them as a series.
//!
//! Coordinates and field values stay in the run's `results.h5`: the files
//! only link to them (D-084). The cells are stored in the first file and
//! linked by the later ones. Move the run folder as a whole.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

use std::path::Path;

use fem_mesh::{OrderingTable, RefCellRegistry};
use fem_module_rt::{Cx, ErrorObject, Module, Obj, Reply, Res, Stop, codes, fail};
use hdf5::types::FixedAscii;
use serde_json::{Value, json};

/// The VTKHDF version whose layout is written.
const VERSION: [i64; 2] = [2, 0];

/// The module.
#[derive(Debug, Default)]
pub struct VtkHdf {
    /// The file that holds the cells, and the hash of the mesh.
    cells: Option<(String, [usize; 3])>,
}

fn h5(e: hdf5::Error) -> ErrorObject {
    fail(codes::PXF_IO, format!("VTKHDF: {e}"))
}

/// The cells in VTK's layout.
struct Cells {
    connectivity: Vec<i64>,
    offsets: Vec<i64>,
    types: Vec<u8>,
}

/// The number VTK gives a polygon.
const VTK_POLYGON: u8 = 7;

impl Cells {
    fn read(mesh: &Obj<'_>, stop: Stop<'_>) -> Res<Cells> {
        let vtk = OrderingTable::vtk();
        let reg = RefCellRegistry::builtin();
        let mut out = Cells {
            connectivity: vec![],
            offsets: vec![0],
            types: vec![],
        };
        let list = mesh.meta()["cell_blocks"].as_array();
        for (b, m) in list.into_iter().flatten().enumerate() {
            let name = m["cell_type"].as_str().unwrap_or_default();
            // Polygons are rings of any length, as in VTK.
            if name == "polygon" {
                let ends = mesh.i64(&format!("blocks/{b}/offsets"))?;
                let ring = mesh.i32(&format!("blocks/{b}/vertices"))?;
                let first = out.connectivity.len() as i64;
                out.connectivity.extend(ring.iter().map(|&n| i64::from(n)));
                out.offsets.extend(ends[1..].iter().map(|e| first + e));
                out.types.extend(ends[1..].iter().map(|_| VTK_POLYGON));
                continue;
            }
            let path = format!("blocks/{b}/connectivity");
            if !mesh.has(&path) {
                return Err(fail(
                    codes::MODULE_NOT_IMPLEMENTED,
                    format!("vtkhdf does not write {name} cells"),
                ));
            }
            let width = mesh.shape(&path)?[1];
            // A name such as `tri` stands for every order.
            let (id, _, _) = reg
                .resolve(name)
                .map_err(|e| fail(codes::HOST_MODULE_ERROR, e.to_string()))?;
            let key = format!("{}{width}", reg.get(id).name);
            let ty = vtk.cell_types.get(&key).ok_or_else(|| {
                fail(
                    codes::MODULE_NOT_IMPLEMENTED,
                    format!("VTK has no cell for {key}"),
                )
            })?;
            for (i, cell) in mesh.i32(&path)?.chunks_exact(width).enumerate() {
                stop.at(i)?;
                out.connectivity.extend(cell.iter().map(|&n| i64::from(n)));
                out.offsets.push(out.connectivity.len() as i64);
                out.types.push(*ty as u8);
            }
        }
        Ok(out)
    }
}

/// `array` of `o` as `name` in `g`: a link into the run's file if it is
/// there, else a copy. 2D vectors get a third component, so they are
/// always copied: VTK has no 2D vectors.
fn place(
    g: &hdf5::Group,
    name: &str,
    o: &Obj<'_>,
    array: &str,
    at: Option<(&str, String)>,
) -> Res<()> {
    let shape = o.shape(array)?;
    let v = o.f64(array)?;
    if let [n, 2] = *shape {
        let wide: Vec<f64> = v.chunks_exact(2).flat_map(|c| [c[0], c[1], 0.0]).collect();
        let d = g
            .new_dataset::<f64>()
            .shape((n, 3))
            .create(name)
            .map_err(h5)?;
        return d.write_raw(&wide).map_err(h5);
    }
    if let Some((file, path)) = at {
        return g.link_external(file, &path, name).map_err(h5);
    }
    let d = g.new_dataset::<f64>().shape(shape.to_vec()).create(name);
    d.and_then(|d| d.write_raw(v)).map_err(h5)
}

fn array<T: hdf5::H5Type>(g: &hdf5::Group, name: &str, v: &[T]) -> Res<()> {
    let d = g.new_dataset::<T>().shape(v.len()).create(name);
    d.and_then(|d| d.write_raw(v)).map_err(h5)
}

impl VtkHdf {
    fn write(&mut self, cx: &Cx<'_>) -> Res<Reply> {
        let dir = cx.param("out_dir").as_str().unwrap_or(".").to_string();
        let index = cx.param("index").as_u64().or(cx.param("step").as_u64());
        let name = format!("solution_{:06}.vtkhdf", index.unwrap_or(0));
        let run_file = cx.param("run_file").as_str();
        let paths = cx.param("run_paths");
        // Where an object's array sits in the run's file.
        let linked = |port: &str, array: &str| {
            let p = paths[port].as_str()?;
            Some((run_file?, format!("{p}/{array}")))
        };
        let mut ports: Vec<&str> = cx.input_names().collect();
        ports.sort_by_key(|p| (p.len(), p.to_string()));
        let mut mesh = None;
        let mut fields = Vec::new();
        for p in ports {
            let o = cx.input(p)?;
            match o.object_type() {
                "Mesh" => mesh = Some((p, o)),
                "Field" => fields.push((p, o)),
                _ => {}
            }
        }
        let (mesh_port, mesh) =
            mesh.ok_or_else(|| fail(codes::HOST_PORT_TYPE, "no mesh among the objects"))?;

        // No file lock: a process started meanwhile would inherit and keep it.
        let file = hdf5::FileBuilder::new()
            .with_fapl(|p| p.file_locking(false))
            .create(Path::new(&dir).join(&name))
            .map_err(h5)?;
        let g = file.create_group("VTKHDF").map_err(h5)?;
        g.new_attr::<i64>()
            .shape(2)
            .create("Version")
            .and_then(|a| a.write_raw(&VERSION))
            .map_err(h5)?;
        let ty = FixedAscii::<16>::from_ascii(b"UnstructuredGrid").expect("ASCII");
        g.new_attr::<FixedAscii<16>>()
            .create("Type")
            .and_then(|a| a.write_scalar(&ty))
            .map_err(h5)?;

        let points = mesh.shape("points")?[0];
        let count = match &self.cells {
            Some((first, count)) if count[0] == points && *first != name => {
                for d in ["Connectivity", "Offsets", "Types"] {
                    g.link_external(first, &format!("/VTKHDF/{d}"), d)
                        .map_err(h5)?;
                }
                *count
            }
            _ => {
                let c = Cells::read(mesh, cx.stop())?;
                array(&g, "Connectivity", &c.connectivity)?;
                array(&g, "Offsets", &c.offsets)?;
                array(&g, "Types", &c.types)?;
                let count = [points, c.types.len(), c.connectivity.len()];
                self.cells = Some((name.clone(), count));
                count
            }
        };
        for (d, n) in ["NumberOfPoints", "NumberOfCells", "NumberOfConnectivityIds"]
            .iter()
            .zip(count)
        {
            array(&g, d, &[n as i64])?;
        }
        place(&g, "Points", mesh, "points", linked(mesh_port, "points"))?;
        let data = g.create_group("PointData").map_err(h5)?;
        let cells = g.create_group("CellData").map_err(h5)?;
        let mut left_out = Vec::new();
        for (port, f) in fields {
            cx.stop().check()?;
            let name = f.meta()["name"].as_str().unwrap_or(port);
            let (to, rows) = match f.meta()["location"].as_str() {
                None | Some("node") => (&data, count[0]),
                Some("cell") => (&cells, count[1]),
                // VTK has no values at dofs or quadrature points.
                Some(at) => {
                    left_out.push(format!("{name} (at \"{at}\")"));
                    continue;
                }
            };
            if f.shape("values")?[0] != rows {
                return Err(fail(
                    codes::HOST_PORT_TYPE,
                    format!("field {name} has not one value for each of {rows} places"),
                ));
            }
            place(to, name, f, "values", linked(port, "values"))?;
        }
        let time = g.create_group("FieldData").map_err(h5)?;
        array(&time, "TimeValue", &[cx.param("t").as_f64().unwrap_or(0.0)])?;
        file.close().map_err(h5)?;
        let mut reply = Reply::new().value("files", json!([name]));
        if !left_out.is_empty() {
            let m = format!(
                "VTK files hold values at nodes and cells; left out: {}",
                left_out.join(", ")
            );
            reply = reply.warning(codes::MODULE_NOT_IMPLEMENTED, m);
        }
        Ok(reply)
    }
}

impl Module for VtkHdf {
    fn configure(&mut self, _: &Value) -> Res<()> {
        self.cells = None;
        Ok(())
    }

    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        match operation {
            "write" => self.write(cx),
            _ => Err(fem_module_rt::no_operation(operation)),
        }
    }
}

fem_module_rt::export_module!(VtkHdf);

#[cfg(test)]
mod tests {
    use super::*;
    use fem_module_rt::Out;
    use fem_module_rt::testing::Loaded;

    fn mesh() -> Out {
        Out::new(
            "Mesh",
            json!({"dim": 2, "gdim": 2, "node_ordering": "vtk",
                   "cell_blocks": [{"cell_type": "quad"}, {"cell_type": "tri"}]}),
        )
        .f64(
            "points",
            &[5, 3],
            Some("m"),
            vec![0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 2., 0., 0.],
        )
        .i32("blocks/0/connectivity", &[1, 4], vec![0, 1, 2, 3])
        .i32("blocks/1/connectivity", &[1, 3], vec![1, 4, 2])
    }

    fn field(name: &str, shape: &[usize], v: Vec<f64>) -> Out {
        Out::new("Field", json!({"location": "node", "name": name})).f64(
            "values",
            shape,
            Some("1"),
            v,
        )
    }

    #[test]
    fn a_series_of_two_files() {
        let dir = tempfile::tempdir().unwrap();
        // What the kernel leaves at the end of a run.
        let run = hdf5::File::create(dir.path().join("results.h5")).unwrap();
        let g = run.create_group("objects/T_nodes_000001").unwrap();
        array(&g, "values", &[5.0, 6.0, 7.0, 8.0, 9.0]).unwrap();
        run.close().unwrap();
        let out = dir.path().join("output");
        std::fs::create_dir(&out).unwrap();

        let mut m = Loaded::<VtkHdf>::new(json!({})).unwrap();
        for k in 0..2u64 {
            let mut p = json!({"step": 10 * k, "index": k, "t": 0.5 * k as f64, "out_dir": out});
            if k == 1 {
                p["run_file"] = json!("../results.h5");
                p["run_paths"] = json!({"objects[1]": "/objects/T_nodes_000001"});
            }
            let inputs = vec![
                ("objects", mesh()),
                ("objects[1]", field("T", &[5], vec![1.0; 5])),
                (
                    "objects[2]",
                    field("u", &[5, 2], (0..10).map(f64::from).collect()),
                ),
            ];
            let r = m.run("write", p, inputs).unwrap();
            assert_eq!(r.json["files"], json!([format!("solution_{k:06}.vtkhdf")]));
        }

        let f = hdf5::File::open(out.join("solution_000001.vtkhdf")).unwrap();
        let get = |n: &str| f.dataset(&format!("VTKHDF/{n}")).unwrap();
        let ints = |n: &str| get(n).read_raw::<i64>().unwrap();
        assert_eq!(ints("NumberOfPoints"), [5]);
        assert_eq!(ints("NumberOfCells"), [2]);
        assert_eq!(ints("NumberOfConnectivityIds"), [7]);
        assert_eq!(ints("Connectivity"), [0, 1, 2, 3, 1, 4, 2]);
        assert_eq!(ints("Offsets"), [0, 4, 7]);
        assert_eq!(get("Types").read_raw::<u8>().unwrap(), [9, 5]);
        assert_eq!(get("Points").shape(), [5, 3]);
        // T comes from the run's file, u has a third component.
        let t = get("PointData/T").read_raw::<f64>().unwrap();
        assert_eq!(t, [5.0, 6.0, 7.0, 8.0, 9.0]);
        assert_eq!(get("PointData/u").shape(), [5, 3]);
        assert_eq!(
            get("PointData/u").read_raw::<f64>().unwrap()[3..6],
            [2.0, 3.0, 0.0]
        );
        assert_eq!(get("FieldData/TimeValue").read_raw::<f64>().unwrap(), [0.5]);
        let version = f.group("VTKHDF").unwrap().attr("Version").unwrap();
        assert_eq!(version.read_raw::<i64>().unwrap(), VERSION);
    }

    #[test]
    fn cells_vtk_does_not_have_are_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let m = Out::new(
            "Mesh",
            json!({"dim": 2, "gdim": 2, "node_ordering": "vtk", "cell_blocks": [{"cell_type": "polyhedron"}]}),
        )
        .f64("points", &[1, 3], Some("m"), vec![0.0; 3]);
        let mut w = Loaded::<VtkHdf>::new(json!({})).unwrap();
        let p = json!({"step": 0, "t": 0.0, "out_dir": dir.path()});
        assert!(w.run("write", p, vec![("objects", m)]).is_err());
    }

    #[test]
    fn a_cancelled_call_ends() {
        let dir = tempfile::tempdir().unwrap();
        let mut m = Loaded::<VtkHdf>::new(json!({})).unwrap();
        m.cancelled = true;
        let p = json!({"step": 0, "index": 0, "t": 0.0, "out_dir": dir.path()});
        let e = m.run("write", p, vec![("objects", mesh())]);
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
    }
}

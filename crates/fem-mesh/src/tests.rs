//! Unit tests: reference cells, mesh checks, topology, orientation,
//! facets, hanging edges and ordering converters.

use std::sync::Arc;

use fem_ids::codes;
use fem_pxf::{DType, PxfBuilder, PxfObject, types};
use fem_runtime::{Runtime, RuntimeConfig, TaskCtx, TaskMode, TaskSpec};
use fem_shm::{Allocator, NoopHook};
use serde_json::{Value, json};

use crate::*;

fn alloc() -> Allocator {
    Allocator::new(Arc::new(NoopHook))
}

/// Runs `f` inside a task with `cores` cores.
fn with_ctx<R: Send + 'static>(cores: usize, f: impl FnOnce(&TaskCtx) -> R + Send + 'static) -> R {
    let rt = Runtime::new(RuntimeConfig::with_cores(cores)).unwrap();
    let spec = TaskSpec {
        id: fem_ids::TaskId(1),
        name: "test",
        mode: TaskMode::Parallel { max_cores: cores },
    };
    rt.submit(spec, move |ctx| Ok(f(ctx))).wait().unwrap()
}

struct Spec<'a> {
    dim: u8,
    gdim: u8,
    points: Vec<[f64; 3]>,
    blocks: Vec<(&'a str, u8, Vec<i32>)>,
    facets: Vec<(&'a str, Vec<i32>, Vec<i32>)>,
    unit: &'a str,
    hanging: bool,
}

fn object(a: &Allocator, s: &Spec) -> fem_pxf::Result<PxfObject> {
    let reg = RefCellRegistry::builtin();
    let meta = json!({
        "dim": s.dim, "gdim": s.gdim, "node_ordering": "pxf-1",
        "cell_blocks": s.blocks.iter().map(|(t, o, _)| json!({"cell_type": t, "order": o})).collect::<Vec<_>>(),
        "facet_blocks": s.facets.iter().map(|(t, _, _)| json!({"cell_type": t})).collect::<Vec<_>>(),
        "tag_names": {"1": "left", "2": "right"},
        "hanging_faces": s.hanging,
    });
    let mut b = PxfBuilder::of::<types::Mesh>(a, meta);
    let p = b.array(
        "points",
        DType::F64,
        &[s.points.len(), 3],
        Some(s.unit.parse().unwrap()),
    )?;
    let flat: Vec<f64> = s.points.iter().flatten().copied().collect();
    let mut fills = vec![];
    for (i, (t, _, conn)) in s.blocks.iter().enumerate() {
        let k = reg.resolve(t).map(|r| r.2).unwrap_or(1);
        let slot = b.array(
            &format!("blocks/{i}/connectivity"),
            DType::I32,
            &[conn.len() / k, k],
            None,
        )?;
        fills.push((slot, conn.clone()));
        let tags = b.array(
            &format!("blocks/{i}/cell_tags"),
            DType::I32,
            &[conn.len() / k],
            None,
        )?;
        fills.push((tags, vec![0; conn.len() / k]));
    }
    for (i, (t, conn, tags)) in s.facets.iter().enumerate() {
        let k = reg.resolve(t).unwrap().2;
        let slot = b.array(
            &format!("facets/{i}/connectivity"),
            DType::I32,
            &[conn.len() / k, k],
            None,
        )?;
        fills.push((slot, conn.clone()));
        let ts = b.array(&format!("facets/{i}/tags"), DType::I32, &[tags.len()], None)?;
        fills.push((ts, tags.clone()));
    }
    b.fill_from(p, &flat)?;
    for (s, v) in fills {
        b.fill_from(s, &v)?;
    }
    b.finish()
}

fn mesh(s: &Spec) -> Result<Arc<Mesh>> {
    let a = alloc();
    Ok(Arc::new(Mesh::from_pxf(
        object(&a, s)?,
        &RefCellRegistry::builtin(),
    )?))
}

/// nx * ny unit quads, pxf-1 (lexicographic) vertex order.
fn quad_grid(nx: usize, ny: usize) -> Spec<'static> {
    let id = |i: usize, j: usize| (j * (nx + 1) + i) as i32;
    let points = (0..=ny)
        .flat_map(|j| (0..=nx).map(move |i| [i as f64, j as f64, 0.0]))
        .collect();
    let mut conn = vec![];
    for j in 0..ny {
        for i in 0..nx {
            conn.extend([id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j + 1)]);
        }
    }
    let left: Vec<i32> = (0..ny).flat_map(|j| [id(0, j), id(0, j + 1)]).collect();
    let nl = left.len() / 2;
    Spec {
        dim: 2,
        gdim: 2,
        points,
        blocks: vec![("quad4", 1, conn)],
        facets: vec![("line2", left, vec![1; nl])],
        unit: "m",
        hanging: false,
    }
}

/// n^3 unit hexes, or 6 tets per hex (Kuhn split, all positive).
fn cube_grid(n: usize, tets: bool) -> Spec<'static> {
    let id = |i: usize, j: usize, k: usize| ((k * (n + 1) + j) * (n + 1) + i) as i32;
    let mut points = vec![];
    for k in 0..=n {
        for j in 0..=n {
            for i in 0..=n {
                points.push([i as f64, j as f64, k as f64]);
            }
        }
    }
    let mut conn = vec![];
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let v: Vec<i32> = (0..8)
                    .map(|c| id(i + (c & 1), j + ((c >> 1) & 1), k + (c >> 2)))
                    .collect();
                if tets {
                    // Paths from corner 0 to corner 7 through the 6 axis orders.
                    for (a, b) in [(1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6)] {
                        let mut t = [v[0], v[a], v[b], v[7]];
                        // Fix the orientation so the volume is positive.
                        let det = {
                            let p = |x: i32| points[x as usize];
                            let s = |x: i32| {
                                let (q, o) = (p(x), p(t[0]));
                                [q[0] - o[0], q[1] - o[1], q[2] - o[2]]
                            };
                            let (u, w, z) = (s(t[1]), s(t[2]), s(t[3]));
                            u[0] * (w[1] * z[2] - w[2] * z[1]) - u[1] * (w[0] * z[2] - w[2] * z[0])
                                + u[2] * (w[0] * z[1] - w[1] * z[0])
                        };
                        if det < 0.0 {
                            t.swap(1, 2);
                        }
                        conn.extend(t);
                    }
                } else {
                    conn.extend(v);
                }
            }
        }
    }
    Spec {
        dim: 3,
        gdim: 3,
        points,
        blocks: vec![(if tets { "tet4" } else { "hex8" }, 1, conn)],
        facets: vec![],
        unit: "mm",
        hanging: false,
    }
}

fn counts(cores: usize, m: Arc<Mesh>) -> Vec<usize> {
    with_ctx(cores, move |ctx| {
        let t = Topology::new(m);
        (0..=t.dim()).map(|d| t.count(ctx, d).unwrap()).collect()
    })
}

#[test]
fn layouts_have_the_right_node_counts() {
    let reg = RefCellRegistry::builtin();
    for p in 1..=4u8 {
        let q = p as usize;
        let n = |c: CellTypeId| reg.get(c).layout(p).unwrap().len();
        assert_eq!(n(CellTypeId::LINE), q + 1);
        assert_eq!(n(CellTypeId::TRI), (q + 1) * (q + 2) / 2);
        assert_eq!(n(CellTypeId::QUAD), (q + 1).pow(2));
        assert_eq!(n(CellTypeId::TET), (q + 1) * (q + 2) * (q + 3) / 6);
        assert_eq!(n(CellTypeId::HEX), (q + 1).pow(3));
        assert_eq!(n(CellTypeId::WEDGE), (q + 1) * (q + 1) * (q + 2) / 2);
        assert_eq!(n(CellTypeId::PYRAMID), (q + 1) * (q + 2) * (2 * q + 3) / 6);
        // Pyramid: quad base (p-1)^2, triangles (p-1)(p-2)/2 inside.
        let pyr = reg.get(CellTypeId::PYRAMID).layout(p).unwrap();
        assert_eq!(pyr.vertex_nodes.len(), 5);
        assert!(pyr.entity_nodes[1].iter().all(|e| e.len() == q - 1));
        let mut faces: Vec<usize> = pyr.entity_nodes[2].iter().map(Vec::len).collect();
        faces.sort_unstable();
        let tri = (q - 1) * q.saturating_sub(2) / 2;
        let mut want = vec![tri, tri, tri, tri, (q - 1).pow(2)];
        want.sort_unstable();
        assert_eq!(faces, want, "pyramid order {p}");
        // Entity interiors: edges p-1, quad faces (p-1)^2, hex interior (p-1)^3.
        let hex = reg.get(CellTypeId::HEX).layout(p).unwrap();
        assert!(hex.entity_nodes[1].iter().all(|e| e.len() == q - 1));
        assert!(
            hex.entity_nodes[2]
                .iter()
                .all(|f| f.len() == (q - 1).pow(2))
        );
        assert_eq!(hex.entity_nodes[3][0].len(), (q - 1).pow(3));
        let tet = reg.get(CellTypeId::TET).layout(p).unwrap();
        // Hierarchical: vertices first.
        assert_eq!(tet.vertex_nodes, [0, 1, 2, 3]);
        assert!(
            tet.entity_nodes[2]
                .iter()
                .all(|f| f.len() == (q.saturating_sub(1)) * q.saturating_sub(2) / 2)
        );
    }
    // Tensor order: quad vertices sit at the lexicographic corners.
    let q2 = reg.get(CellTypeId::QUAD).layout(2).unwrap();
    assert_eq!(q2.vertex_nodes, [0, 2, 6, 8]);
    assert_eq!(q2.entity_nodes[2][0], [4]);
}

#[test]
fn cell_type_names() {
    let reg = RefCellRegistry::builtin();
    assert_eq!(reg.resolve("quad9").unwrap(), (CellTypeId::QUAD, 2, 9));
    assert_eq!(reg.resolve("tri6").unwrap(), (CellTypeId::TRI, 2, 6));
    assert_eq!(reg.resolve("hex27").unwrap(), (CellTypeId::HEX, 2, 27));
    assert_eq!(reg.resolve("hex64").unwrap(), (CellTypeId::HEX, 3, 64));
    assert_eq!(reg.resolve("prism6").unwrap(), (CellTypeId::WEDGE, 1, 6));
    let e = reg.resolve("quad8").unwrap_err();
    assert_eq!(e.code(), codes::PLAN_NOT_SUPPORTED);
    assert!(e.to_string().contains("serendipity"), "{e}");
    assert!(
        reg.resolve("qaud4")
            .unwrap_err()
            .to_string()
            .contains("did you mean `quad`")
    );
}

#[test]
fn quad_grid_counts_and_euler() {
    let m = mesh(&quad_grid(4, 3)).unwrap();
    let c = counts(2, m);
    let (v, e, f) = (c[0] as i64, c[1] as i64, c[2] as i64);
    assert_eq!((v, e, f), (20, 4 * 4 + 3 * 5, 12));
    assert_eq!(v - e + f, 1, "Euler characteristic of a disk");
}

#[test]
fn hex_and_tet_grids_euler() {
    for tets in [false, true] {
        let m = mesh(&cube_grid(3, tets)).unwrap();
        let c = counts(4, m);
        let chi = c[0] as i64 - c[1] as i64 + c[2] as i64 - c[3] as i64;
        assert_eq!(chi, 1, "tets = {tets}: {c:?}");
    }
}

#[test]
fn numbering_is_the_same_for_any_thread_count() {
    let run = |cores: usize| {
        let m = mesh(&cube_grid(3, true)).unwrap();
        with_ctx(cores, move |ctx| {
            let t = Topology::new(m);
            let c2e = t.connectivity(ctx, 3, 1).unwrap();
            let c2f = t.connectivity(ctx, 3, 2).unwrap();
            let f2e = t.connectivity(ctx, 2, 1).unwrap();
            let o = t.orientations(ctx).unwrap();
            (c2e, c2f, f2e, o)
        })
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(16));
}

#[test]
fn two_triangles_by_hand() {
    // 2---3
    // | \ |
    // 0---1     cells (0,1,2) and (1,3,2); (1,2,3) would be clockwise
    let s = Spec {
        dim: 2,
        gdim: 2,
        points: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]],
        blocks: vec![("tri3", 1, vec![0, 1, 2, 1, 2, 3])],
        facets: vec![],
        unit: "m",
        hanging: false,
    };
    // The second triangle (1,2,3) is clockwise: inverted.
    assert_eq!(
        mesh(&s).err().map(|e| e.code()),
        Some(codes::MESH_INVERTED_CELL)
    );
    let s = Spec {
        blocks: vec![("tri3", 1, vec![0, 1, 2, 1, 3, 2])],
        ..s
    };
    let m = mesh(&s).unwrap();
    let (c2e, e2v, flips) = with_ctx(1, move |ctx| {
        let t = Topology::new(m);
        let c2e = t.connectivity(ctx, 2, 1).unwrap();
        let e2v = t.connectivity(ctx, 1, 0).unwrap();
        let o = t.orientations(ctx).unwrap();
        (c2e, e2v, (o.edge_flips(0), o.edge_flips(1)))
    });
    // Edges sorted by vertex pair: (0,1) (0,2) (1,2) (1,3) (2,3).
    assert_eq!(e2v.targets(), [0, 1, 0, 2, 1, 2, 1, 3, 2, 3]);
    // Local edges of a triangle: (0,1) (0,2) (1,2).
    assert_eq!(c2e.row(0), [0, 1, 2]);
    assert_eq!(c2e.row(1), [3, 2, 4]);
    // Cell 1 = (1,3,2): local edge (1,2) is global (3,2): reversed.
    assert_eq!(flips, (0, 0b100));
}

#[test]
fn face_codes() {
    // Code = 2 * (position of the lowest) + (next > previous).
    assert_eq!(face_code(&[1, 2, 3]), 0);
    assert_eq!(face_code(&[1, 3, 2]), 1);
    assert_eq!(face_code(&[3, 1, 2]), 2);
    // Quad in tensor order a b c d, walked a b d c.
    assert_eq!(face_code(&[0, 1, 2, 3]), 0);
    assert_eq!(face_code(&[5, 7, 1, 9]), 6);
}

#[test]
fn shared_faces_agree_across_cells() {
    let m = mesh(&cube_grid(2, false)).unwrap();
    with_ctx(2, move |ctx| {
        let t = Topology::new(m.clone());
        let f2c = t.connectivity(ctx, 2, 3).unwrap();
        let c2f = t.connectivity(ctx, 3, 2).unwrap();
        let c2v = t.connectivity(ctx, 3, 0).unwrap();
        let o = t.orientations(ctx).unwrap();
        let reg = RefCellRegistry::builtin();
        let hex = reg.get(CellTypeId::HEX);
        let mut shared = 0;
        for f in 0..f2c.len() {
            let cells = f2c.row(f);
            assert!(cells.len() == 1 || cells.len() == 2);
            if cells.len() == 2 {
                shared += 1;
                // Both cells see the same global vertex set and a valid code.
                let verts = |c: i32| {
                    let local = c2f
                        .row(c as usize)
                        .iter()
                        .position(|&x| x as usize == f)
                        .unwrap();
                    let mut v: Vec<i32> = hex.sub_entities(2)[local]
                        .iter()
                        .map(|&l| c2v.row(c as usize)[l as usize])
                        .collect();
                    v.sort();
                    (v, o.face_perm(c as usize, local))
                };
                let (a, ca) = verts(cells[0]);
                let (b, cb) = verts(cells[1]);
                assert_eq!(a, b);
                assert!(ca < 8 && cb < 8);
            }
        }
        assert_eq!(shared, 12);
    });
}

#[test]
fn facet_map_finds_cells() {
    let m = mesh(&quad_grid(3, 2)).unwrap();
    let fm = with_ctx(1, move |ctx| Topology::new(m).facet_map(ctx).unwrap());
    // Left side facets belong to cells 0 and 3, local edge (0,2) = 1.
    assert_eq!(fm.blocks[0], [(0, 1), (3, 1)]);

    let mut s = quad_grid(3, 2);
    s.facets = vec![("line2", vec![0, 5], vec![1])];
    let m = mesh(&s).unwrap();
    let e = with_ctx(1, move |ctx| Topology::new(m).facet_map(ctx).unwrap_err());
    assert_eq!(e.code(), codes::MESH_FACET_NOT_FOUND);
}

#[test]
fn stage_two_checks() {
    let mut s = quad_grid(2, 1);
    s.unit = "s";
    assert_eq!(mesh(&s).err().map(|e| e.code()).unwrap(), codes::MESH_UNITS);

    let mut s = quad_grid(2, 1);
    if let Some((_, _, c)) = s.blocks.first_mut() {
        c[1] = c[0];
    }
    assert_eq!(
        mesh(&s).err().map(|e| e.code()).unwrap(),
        codes::MESH_REPEATED_VERTEX_IN_CELL
    );

    let mut s = quad_grid(2, 1);
    s.points[0][2] = 0.5;
    assert_eq!(mesh(&s).err().map(|e| e.code()).unwrap(), codes::MESH_CHECK);

    let mut s = quad_grid(2, 1);
    s.points[0][0] = f64::NAN;
    assert_eq!(mesh(&s).err().map(|e| e.code()).unwrap(), codes::MESH_CHECK);

    let mut s = cube_grid(1, false);
    if let Some((_, _, c)) = s.blocks.first_mut() {
        c.swap(0, 1);
    }
    assert_eq!(
        mesh(&s).err().map(|e| e.code()).unwrap(),
        codes::MESH_INVERTED_CELL
    );

    // A shell: 2D cells in 3D space are not checked for inversion.
    let mut s = quad_grid(2, 1);
    s.gdim = 3;
    if let Some((_, _, c)) = s.blocks.first_mut() {
        c.swap(0, 1);
    }
    mesh(&s).unwrap();
}

#[test]
fn second_order_mesh_vertices() {
    // One quad9 cell: 9 points, 4 vertices.
    let points: Vec<[f64; 3]> = (0..9)
        .map(|i| [(i % 3) as f64 * 0.5, (i / 3) as f64 * 0.5, 0.0])
        .collect();
    let s = Spec {
        dim: 2,
        gdim: 2,
        points,
        blocks: vec![("quad9", 2, (0..9).collect())],
        facets: vec![],
        unit: "m",
        hanging: false,
    };
    let m = mesh(&s).unwrap();
    let (c, vp) = with_ctx(1, move |ctx| {
        let t = Topology::new(m);
        let c: Vec<usize> = (0..=2).map(|d| t.count(ctx, d).unwrap()).collect();
        (c, t.vertex_points().unwrap().to_vec())
    });
    assert_eq!(c, [4, 4, 1]);
    assert_eq!(vp, [0, 2, 6, 8]);
}

#[test]
fn orderings_round_trip() {
    let reg = RefCellRegistry::builtin();
    let o = Orderings::builtin();
    assert_eq!(o.to_pxf1("vtk", "quad4", &reg).unwrap(), [0, 1, 3, 2]);
    assert_eq!(
        o.to_pxf1("vtk", "hex8", &reg).unwrap(),
        [0, 1, 3, 2, 4, 5, 7, 6]
    );
    // VTK and Gmsh differ on tet10 nodes 8 and 9.
    let v = o.to_pxf1("vtk", "tet10", &reg).unwrap();
    let g = o.to_pxf1("gmsh", "tet10", &reg).unwrap();
    assert_eq!((v[8], v[9]), (g[9], g[8]));
    // Every entry of both tables whose pxf-1 layout exists is a permutation
    // that puts each external node on its stated reference position.
    let mut checked = 0;
    for (fmt, table) in [
        ("vtk", OrderingTable::vtk()),
        ("gmsh", OrderingTable::gmsh()),
    ] {
        for (t, pos) in &table.cells {
            let (id, order, _) = reg.resolve(t).unwrap();
            let layout = reg.get(id).layout(order).unwrap();
            let p = o.to_pxf1(fmt, t, &reg).unwrap();
            let mut s = p.clone();
            s.sort();
            assert_eq!(s, (0..p.len() as u16).collect::<Vec<_>>(), "{fmt} {t}");
            for (j, &i) in p.iter().enumerate() {
                let (x, y) = (pos[j], layout.points[i as usize]);
                assert!(
                    (0..3).all(|k| (x[k] - y[k]).abs() < 1e-9),
                    "{fmt} {t} node {j}"
                );
            }
            checked += 1;
        }
        assert!(
            table.cell_types.len() == table.cells.len(),
            "{fmt}: a type id per cell"
        );
    }
    assert!(checked >= 107, "{checked} tables checked");
    // Orders above 2 (D-017): VTK's Lagrange quad of order 3 lists the
    // vertices, then each edge's nodes along its direction, then the
    // interior row by row; pxf-1 is the tensor order.
    assert_eq!(
        o.to_pxf1("vtk", "quad16", &reg).unwrap(),
        [0, 3, 15, 12, 1, 2, 7, 11, 13, 14, 4, 8, 5, 6, 9, 10]
    );
    assert_eq!(OrderingTable::vtk().cell_types["hex64"], 72);
    assert_eq!(OrderingTable::gmsh().cell_types["hex64"], 92);
    assert!(
        !OrderingTable::vtk().cells.contains_key("pyramid14"),
        "VTK has no Lagrange pyramid"
    );

    // A whole mesh: pxf-1 -> vtk -> gmsh -> pxf-1 is the identity.
    let a = alloc();
    let obj = object(&a, &quad_grid(2, 2)).unwrap();
    let h0 = obj.content_hash();
    let v = o.convert(&obj, "pxf-1", "vtk", &reg, &a).unwrap();
    assert_eq!(v.meta()["node_ordering"], "vtk");
    assert_eq!(
        v.array("blocks/0/connectivity")
            .unwrap()
            .to_vec::<i32>()
            .unwrap()[..4],
        [0, 1, 4, 3]
    );
    assert_eq!(
        Mesh::from_pxf(v, &reg).err().map(|e| e.code()).unwrap(),
        codes::MESH_ORDERING_UNKNOWN
    );
    let v = o.convert(&obj, "pxf-1", "vtk", &reg, &a).unwrap();
    let g = o.convert(&v, "vtk", "gmsh", &reg, &a).unwrap();
    let back = o.convert(&g, "gmsh", "pxf-1", &reg, &a).unwrap();
    assert_eq!(back.content_hash(), h0);

    // A cell type that does not fit its connectivity is refused.
    let mut meta = obj.meta().clone();
    meta["cell_blocks"][0]["cell_type"] = json!("quad9");
    let mut header = obj.header().clone();
    header.meta = meta;
    let wrong = PxfObject::assemble(header, obj.arrays().clone()).unwrap();
    let e = o.convert(&wrong, "pxf-1", "vtk", &reg, &a).unwrap_err();
    assert!(e.to_string().contains("4 nodes per cell"), "{e}");
}

fn pyramid_descriptor() -> Value {
    json!({
        "name": "org.example.pyramid5", "dim": 3,
        "vertices": [[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0.5,0.5,1]],
        "entities": {
            "edges": [[0,1],[0,2],[1,3],[2,3],[0,4],[1,4],[2,4],[3,4]],
            "faces": [[0,1,2,3],[0,1,4],[0,2,4],[1,3,4],[2,3,4]]
        },
        "vtk_map": [0,1,3,2,4]
    })
}

#[test]
fn refcell_descriptor_checks() {
    let cell = RefCell::from_descriptor(&pyramid_descriptor()).unwrap();
    assert_eq!(cell.count(1), 8);
    let mut bad = pyramid_descriptor();
    bad["entities"]["edges"].as_array_mut().unwrap().pop();
    let e = RefCell::from_descriptor(&bad).unwrap_err();
    assert_eq!(e.code(), codes::MESH_REFCELL_INVALID);
    assert!(e.to_string().contains("entity closure"), "{e}");
    let mut bad = pyramid_descriptor();
    bad["entities"]["faces"].as_array_mut().unwrap().pop();
    assert!(
        RefCell::from_descriptor(&bad)
            .unwrap_err()
            .to_string()
            .contains("Euler")
    );
    let mut bad = pyramid_descriptor();
    bad["vtk_map"] = json!([0, 0, 1, 2, 3]);
    assert!(
        RefCell::from_descriptor(&bad)
            .unwrap_err()
            .to_string()
            .contains("permutation")
    );
    let reg = RefCellRegistry::builtin().with(cell.clone()).unwrap();
    assert!(reg.with(cell).is_err(), "registered twice");
}

#[test]
fn registered_cell_through_topology() {
    let reg = RefCellRegistry::builtin()
        .with(RefCell::from_descriptor(&pyramid_descriptor()).unwrap())
        .unwrap();
    assert_eq!(
        Orderings::builtin()
            .to_pxf1("vtk", "org.example.pyramid5", &reg)
            .unwrap(),
        [0, 1, 3, 2, 4]
    );
    // Two pyramids sharing their base: apexes above and below.
    let a = alloc();
    let meta = json!({"dim": 3, "gdim": 3, "node_ordering": "pxf-1",
        "cell_blocks": [{"cell_type": "org.example.pyramid5"}]});
    let mut b = PxfBuilder::of::<types::Mesh>(&a, meta);
    let p = b
        .array("points", DType::F64, &[6, 3], Some("m".parse().unwrap()))
        .unwrap();
    let c = b
        .array("blocks/0/connectivity", DType::I32, &[2, 5], None)
        .unwrap();
    #[rustfmt::skip]
    b.fill_from(p, &[0., 0., 0., 1., 0., 0., 0., 1., 0., 1., 1., 0., 0.5, 0.5, 1., 0.5, 0.5, -1.]).unwrap();
    b.fill_from(c, &[0, 1, 2, 3, 4, 0, 1, 2, 3, 5]).unwrap();
    let m = Arc::new(Mesh::from_pxf(b.finish().unwrap(), &reg).unwrap());
    let c = counts(2, m);
    assert_eq!(c, [6, 12, 9, 2]);
    assert_eq!(c[0] as i64 - c[1] as i64 + c[2] as i64 - c[3] as i64, 1);
}

#[test]
fn hanging_edge_is_found() {
    // Coarse quad [0,1]^2 on the left, two fine quads on the right.
    let s = Spec {
        dim: 2,
        gdim: 2,
        points: vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [1., 1., 0.],
            [1., 0.5, 0.],
            [2., 0., 0.],
            [2., 0.5, 0.],
            [2., 1., 0.],
        ],
        blocks: vec![("quad4", 1, vec![0, 1, 2, 3, 1, 5, 4, 6, 4, 6, 3, 7])],
        facets: vec![],
        unit: "m",
        hanging: true,
    };
    let m = mesh(&s).unwrap();
    let (h, e2v) = with_ctx(1, move |ctx| {
        let t = Topology::new(m);
        (
            t.hanging_edges(ctx).unwrap(),
            t.connectivity(ctx, 1, 0).unwrap(),
        )
    });
    assert_eq!(h.len(), 1);
    let pv = |e: i32| e2v.row(e as usize).to_vec();
    assert_eq!(pv(h[0].parent), [1, 3]);
    assert_eq!(h[0].vertex, 4);
    assert_eq!(pv(h[0].children[0]), [1, 4]);
    assert_eq!(pv(h[0].children[1]), [3, 4]);
}

#[test]
fn polygons() {
    let a = alloc();
    let meta = json!({"dim": 2, "gdim": 2, "node_ordering": "pxf-1",
        "cell_blocks": [{"cell_type": "polygon"}]});
    let mut b = PxfBuilder::of::<types::Mesh>(&a, meta);
    let p = b
        .array("points", DType::F64, &[5, 3], Some("m".parse().unwrap()))
        .unwrap();
    let o = b.array("blocks/0/offsets", DType::I64, &[3], None).unwrap();
    let v = b
        .array("blocks/0/vertices", DType::I32, &[7], None)
        .unwrap();
    #[rustfmt::skip]
    b.fill_from(p, &[0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 2., 0.5, 0.]).unwrap();
    b.fill_from(o, &[0i64, 4, 7]).unwrap();
    b.fill_from(v, &[0, 1, 2, 3, 1, 4, 2]).unwrap();
    let m = Arc::new(Mesh::from_pxf(b.finish().unwrap(), &RefCellRegistry::builtin()).unwrap());
    assert_eq!(counts(1, m), [5, 6, 2]);
}

#[test]
fn bad_connections_are_refused() {
    let m = mesh(&quad_grid(1, 1)).unwrap();
    let e = with_ctx(1, move |ctx| {
        Topology::new(m).connectivity(ctx, 3, 0).unwrap_err()
    });
    assert_eq!(e.code(), codes::MESH_CHECK);
    // A node count that does not match the cell type.
    let mut s = quad_grid(1, 1);
    s.blocks[0].0 = "tri3";
    assert!(mesh(&s).is_err());
}

/// Two unit cubes side by side along x, as polyhedra (D-021). Points
/// `i + 3 j + 6 k` at `(i, j, k)`. `faces` lists each cell's faces as point
/// rings, counter-clockwise seen from outside.
fn cube_faces(x0: i32) -> Vec<Vec<i32>> {
    let p = |i: i32, j: i32, k: i32| x0 + i + 3 * j + 6 * k;
    vec![
        vec![p(0, 0, 0), p(0, 1, 0), p(1, 1, 0), p(1, 0, 0)], // z = 0, normal -z
        vec![p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)], // z = 1
        vec![p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1)], // y = 0
        vec![p(0, 1, 0), p(0, 1, 1), p(1, 1, 1), p(1, 1, 0)], // y = 1
        vec![p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), p(0, 1, 0)], // x = 0
        vec![p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)], // x = 1
    ]
}

fn polyhedra(
    a: &Allocator,
    cells: &[Vec<Vec<i32>>],
    extra: Option<i32>,
) -> fem_pxf::Result<PxfObject> {
    let meta = json!({"dim": 3, "gdim": 3, "node_ordering": "pxf-1",
        "cell_blocks": [{"cell_type": "polyhedron"}],
        "facet_blocks": [{"cell_type": "quad4"}], "tag_names": {"1": "left"}});
    let mut b = PxfBuilder::of::<types::Mesh>(a, meta);
    let pts: Vec<f64> = (0..12)
        .flat_map(|n| [(n % 3) as f64, ((n / 3) % 2) as f64, (n / 6) as f64])
        .collect();
    let (mut off, mut verts) = (vec![0i64], Vec::<i32>::new());
    let (mut cf, mut fo, mut fv) = (vec![0i64], vec![0i64], Vec::<i32>::new());
    for faces in cells {
        let mut vs: Vec<i32> = faces.iter().flatten().copied().collect();
        if off.len() == 1 {
            vs.extend(extra);
        }
        vs.sort_unstable();
        vs.dedup();
        verts.extend(&vs);
        off.push(verts.len() as i64);
        for f in faces {
            fv.extend(f);
            fo.push(fv.len() as i64);
        }
        cf.push(fo.len() as i64 - 1);
    }
    let p = b.array("points", DType::F64, &[12, 3], Some("m".parse().unwrap()))?;
    let o = b.array("blocks/0/offsets", DType::I64, &[off.len()], None)?;
    let v = b.array("blocks/0/vertices", DType::I32, &[verts.len()], None)?;
    let c = b.array("blocks/0/cell_faces", DType::I64, &[cf.len()], None)?;
    let f = b.array("blocks/0/face_offsets", DType::I64, &[fo.len()], None)?;
    let g = b.array("blocks/0/faces", DType::I32, &[fv.len()], None)?;
    // The x = 0 face of the first cube, in tensor (pxf-1) order.
    let fc = b.array("facets/0/connectivity", DType::I32, &[1, 4], None)?;
    let ft = b.array("facets/0/tags", DType::I32, &[1], None)?;
    b.fill_from(p, &pts)?;
    b.fill_from(o, &off)?;
    b.fill_from(v, &verts)?;
    b.fill_from(c, &cf)?;
    b.fill_from(f, &fo)?;
    b.fill_from(g, &fv)?;
    b.fill_from(fc, &[0, 3, 6, 9])?;
    b.fill_from(ft, &[1])?;
    b.finish()
}

fn poly_mesh(cells: &[Vec<Vec<i32>>]) -> Result<Arc<Mesh>> {
    poly_mesh_with(cells, None)
}

fn poly_mesh_with(cells: &[Vec<Vec<i32>>], extra: Option<i32>) -> Result<Arc<Mesh>> {
    let obj = polyhedra(&alloc(), cells, extra).unwrap();
    Mesh::from_pxf(obj, &RefCellRegistry::builtin()).map(Arc::new)
}

#[test]
fn polyhedra_topology() {
    let m = poly_mesh(&[cube_faces(0), cube_faces(1)]).unwrap();
    assert_eq!(m.blocks()[0].cell_name(), "polyhedron");
    // V - E + F - C = 12 - 20 + 11 - 2 = 1 for a ball.
    assert_eq!(counts(1, m.clone()), [12, 20, 11, 2]);
    assert_eq!(counts(4, m.clone()), [12, 20, 11, 2]);
    let (f2c, c2e, ori, fm) = with_ctx(2, move |ctx| {
        let t = Topology::new(m);
        (
            t.connectivity(ctx, 2, 3).unwrap(),
            t.connectivity(ctx, 3, 1).unwrap(),
            t.orientations(ctx).unwrap(),
            t.facet_map(ctx).unwrap(),
        )
    });
    // Exactly one face is shared by both cells.
    assert_eq!((0..11).filter(|&f| f2c.row(f).len() == 2).count(), 1);
    assert_eq!(c2e.row(0).len(), 12);
    assert_eq!(ori.faces_per_cell(), 6);
    // The tagged facet is face 4 (x = 0) of cell 0.
    assert_eq!(fm.blocks[0], vec![(0, 4)]);
}

#[test]
fn polyhedra_are_checked() {
    // A missing face: the surface does not close.
    let mut open = cube_faces(0);
    open.pop();
    let e = poly_mesh(&[open, cube_faces(1)]).unwrap_err();
    assert!(e.to_string().contains("do not close"), "{e}");
    // One face turned around: not consistently oriented.
    let mut flipped = cube_faces(0);
    flipped[1].reverse();
    let e = poly_mesh(&[flipped, cube_faces(1)]).unwrap_err();
    assert!(e.to_string().contains("consistently oriented"), "{e}");
    // All faces turned inward: an inverted cell.
    let inward: Vec<Vec<i32>> = cube_faces(0)
        .into_iter()
        .map(|mut f| {
            f.reverse();
            f
        })
        .collect();
    let e = poly_mesh(&[inward, cube_faces(1)]).unwrap_err();
    assert_eq!(e.code(), codes::MESH_INVERTED_CELL, "{e}");
    // A cell vertex on no face.
    let e = poly_mesh_with(&[cube_faces(0), cube_faces(1)], Some(11)).unwrap_err();
    assert!(e.to_string().contains("is on no face"), "{e}");
    // Faces must be simple polygons.
    let sq = |o: &[usize]| -> Vec<[f64; 3]> {
        let c = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        o.iter().map(|&i| c[i]).collect()
    };
    assert!(crate::poly::face_is_simple(&sq(&[0, 1, 2, 3])));
    assert!(!crate::poly::face_is_simple(&sq(&[0, 2, 1, 3])), "bow tie");
    assert!(
        !crate::poly::face_is_simple(&[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]),
        "degenerate"
    );
}

/// Topology tables live in Segments from the given allocator (D-121):
/// shared memory a module can map, counted by the allocator's hook.
#[test]
fn topology_tables_live_in_shared_segments() {
    let m = mesh(&cube_grid(2, false)).unwrap();
    let hook = Arc::new(Count::default());
    let alloc = Allocator::new(hook.clone());
    let (c2f, ori, bytes) = with_ctx(2, move |ctx| {
        let t = Topology::with_allocator(m, alloc, true);
        let c2f = t.connectivity(ctx, 3, 2).unwrap();
        let ori = t.orientations(ctx).unwrap();
        (c2f, ori, 0usize)
    });
    let bytes = bytes + c2f.nbytes() + ori.nbytes();
    let (off, tgt) = c2f.arrays();
    for a in [off, tgt, ori.arrays().0, ori.arrays().1] {
        assert_eq!(a.segment().backing(), fem_shm::BackingKind::Shared);
        assert!(a.segment().is_sealed());
        assert!(a.segment().share_handle().is_some());
    }
    assert_eq!(c2f.len(), 8);
    assert_eq!(c2f.row(0).len(), 6);
    assert!(hook.0.load(std::sync::atomic::Ordering::Relaxed) >= bytes);
}

/// One prism over a regular n-gon: 2n vertices, 3n edges, n + 2 faces.
/// The vertices are numbered in a scrambled order so many edges flip.
fn ngon_prism(n: usize) -> Arc<Mesh> {
    let a = alloc();
    let id = |k: usize| ((k * 5) % (2 * n)) as i32; // a permutation when gcd(5, 2n) = 1
    let mut pts = vec![0.0; 2 * n * 3];
    for k in 0..2 * n {
        let (i, z) = (k % n, (k / n) as f64);
        let t = std::f64::consts::TAU * i as f64 / n as f64;
        let g = id(k) as usize;
        pts[g * 3..g * 3 + 3].copy_from_slice(&[t.cos(), t.sin(), z]);
    }
    let bottom: Vec<i32> = (0..n).rev().map(id).collect();
    let top: Vec<i32> = (n..2 * n).map(id).collect();
    let mut faces = vec![bottom, top];
    for i in 0..n {
        let j = (i + 1) % n;
        faces.push(vec![id(i), id(j), id(j + n), id(i + n)]);
    }
    let mut verts: Vec<i32> = (0..2 * n as i32).collect();
    verts.sort_unstable();
    let (mut fo, mut fv) = (vec![0i64], Vec::<i32>::new());
    for f in &faces {
        fv.extend(f);
        fo.push(fv.len() as i64);
    }
    let meta = json!({"dim": 3, "gdim": 3, "node_ordering": "pxf-1",
        "cell_blocks": [{"cell_type": "polyhedron"}],
        "facet_blocks": [], "tag_names": {}});
    let mut b = PxfBuilder::of::<types::Mesh>(&a, meta);
    let p = b
        .array(
            "points",
            DType::F64,
            &[2 * n, 3],
            Some("m".parse().unwrap()),
        )
        .unwrap();
    let o = b.array("blocks/0/offsets", DType::I64, &[2], None).unwrap();
    let v = b
        .array("blocks/0/vertices", DType::I32, &[2 * n], None)
        .unwrap();
    let c = b
        .array("blocks/0/cell_faces", DType::I64, &[2], None)
        .unwrap();
    let f = b
        .array("blocks/0/face_offsets", DType::I64, &[fo.len()], None)
        .unwrap();
    let g = b
        .array("blocks/0/faces", DType::I32, &[fv.len()], None)
        .unwrap();
    b.fill_from(p, &pts).unwrap();
    b.fill_from(o, &[0i64, 2 * n as i64]).unwrap();
    b.fill_from(v, &verts).unwrap();
    b.fill_from(c, &[0i64, faces.len() as i64]).unwrap();
    b.fill_from(f, &fo).unwrap();
    b.fill_from(g, &fv).unwrap();
    Arc::new(Mesh::from_pxf(b.finish().unwrap(), &RefCellRegistry::builtin()).unwrap())
}

#[test]
fn polyhedra_with_more_than_32_edges_keep_every_edge_flip() {
    let m = ngon_prism(21);
    let ori = with_ctx(2, {
        let m = m.clone();
        move |ctx| Topology::new(m).orientations(ctx).unwrap()
    });
    let v: Vec<i32> = (0..42).collect();
    let edges = crate::topology::local_entities(&m, 0, 0, v.len(), 1);
    assert_eq!(edges.len(), 63);
    let (off, flips) = ori.poly_edge_flips().expect("poly flips");
    assert_eq!(off.len(), 2);
    assert_eq!(flips.len(), 63);
    let mut late = 0;
    for (e, ev) in edges.iter().enumerate() {
        let want = v[ev[0] as usize] > v[ev[1] as usize];
        assert_eq!(ori.edge_flip(0, e), want, "edge {e}");
        if e < 32 {
            assert_eq!((ori.edge_flips(0) >> e) & 1 == 1, want);
        } else if want {
            late += 1;
        }
    }
    assert!(late > 0, "some edge past the 32nd is flipped");
    // Meshes without Poly blocks carry no extra table.
    let hex = with_ctx(1, |ctx| {
        Topology::new(mesh(&cube_grid(1, false)).unwrap())
            .orientations(ctx)
            .unwrap()
    });
    assert!(hex.poly_edge_flips().is_none());
}

#[test]
fn declared_tables_fit_their_estimate_and_the_rest_is_noted() {
    let mut meshes = vec![mesh(&cube_grid(3, false)).unwrap(), ngon_prism(7)];
    meshes.push(mesh(&cube_grid(2, true)).unwrap());
    for m in meshes {
        let mut needs = TopologyNeeds::of([(3, 1), (3, 2), (2, 3), (2, 0), (2, 1), (0, 2)]);
        needs.orientations = true;
        needs.facet_map = true;
        let bound = needs.bytes(&m).unwrap();
        let (used, before, after) = with_ctx(2, move |ctx| {
            let hook = Arc::new(Count::default());
            let t = Topology::with_allocator(m, Allocator::new(hook.clone()), false);
            t.build_declared(ctx, &needs).unwrap();
            for &(a, b) in &needs.pairs {
                t.connectivity(ctx, a, b).unwrap();
            }
            t.orientations(ctx).unwrap();
            let used = hook.0.load(std::sync::atomic::Ordering::Relaxed) as u64;
            let before = t.undeclared();
            t.connectivity(ctx, 1, 0).unwrap();
            (used, before, t.undeclared())
        });
        assert!(used <= bound && bound < 4 * used, "{used} of {bound}");
        assert!(before.is_empty(), "{before:?}");
        assert_eq!(after, ["(1, 0)"]);
    }
}

/// Counts the bytes an allocator gives out.
#[derive(Default)]
struct Count(std::sync::atomic::AtomicUsize);
impl fem_shm::ReleaseHook for Count {
    fn allocated(&self, _: fem_ids::SegmentId, bytes: usize, _: fem_shm::BackingKind) {
        self.0
            .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }
    fn released(&self, _: fem_ids::SegmentId, _: usize, _: fem_shm::BackingKind) {}
}

/// The diagnostic of L-24: every bad cell with its block, vertices, signed
/// volume and a hint.
#[test]
fn inverted_cells_are_all_listed() {
    let mut s = quad_grid(3, 1);
    if let Some((_, _, c)) = s.blocks.first_mut() {
        // Cells 0 and 2 the wrong way round.
        for k in [0, 8] {
            c.swap(k, k + 1);
            c.swap(k + 2, k + 3);
        }
    }
    let e = mesh(&s).unwrap_err();
    let MeshError::InvertedCells { cells, count: 2 } = &e else {
        panic!("{e}");
    };
    assert_eq!([cells[0].cell, cells[1].cell], [0, 2]);
    assert_eq!(cells[0].vertices, [1, 0, 5, 4]);
    assert_eq!(cells[1].volume, -1.0);
    assert_eq!(cells[1].at, [2.5, 0.5, 0.0]);
    let s = e.to_string();
    assert!(s.starts_with("2 cells are inverted:"), "{s}");
    assert!(s.contains("vertices [1, 0, 5, 4]") && s.contains("wrong order"));

    // Volumes in 3D, and the list ends somewhere.
    for (tets, volume, all) in [(false, -1.0, 27), (true, -1.0 / 6.0, 162)] {
        let mut s = cube_grid(3, tets);
        for p in &mut s.points {
            p[0] = -p[0];
        }
        let e = mesh(&s).unwrap_err();
        let MeshError::InvertedCells { cells, count } = &e else {
            panic!("{e}");
        };
        assert_eq!((*count, cells.len()), (all, InvertedCell::MAX_LISTED));
        assert!(
            (cells[3].volume - volume).abs() < 1e-14,
            "{}",
            cells[3].volume
        );
        assert!(e.to_string().contains(&format!("and {} more", all - 20)));
    }
}

/// Polygons of one length are cells like any other, and blocks with more
/// than one length are cut into such blocks (D-021).
#[test]
fn polygons_of_one_length_have_a_reference_cell() {
    let a = alloc();
    let meta = json!({"dim": 2, "gdim": 2, "node_ordering": "pxf-1",
        "cell_blocks": [{"cell_type": "polygon"}]});
    // Two rectangles with a triangle between them on top of a triangle.
    let build = |rings: &[&[i32]]| {
        let mut b = PxfBuilder::of::<types::Mesh>(&a, meta.clone());
        let unit = Some("m".parse().unwrap());
        let (mut off, mut all) = (vec![0i64], Vec::new());
        for r in rings {
            all.extend_from_slice(r);
            off.push(all.len() as i64);
        }
        let n = rings.len();
        let p = b.array("points", DType::F64, &[6, 3], unit).unwrap();
        let o = b
            .array("blocks/0/offsets", DType::I64, &[n + 1], None)
            .unwrap();
        let v = b
            .array("blocks/0/vertices", DType::I32, &[all.len()], None)
            .unwrap();
        let t = b
            .array("blocks/0/cell_tags", DType::I32, &[n], None)
            .unwrap();
        let q = b.array("partition", DType::I32, &[n], None).unwrap();
        #[rustfmt::skip]
        b.fill_from(p, &[0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 2., 0.5, 0., 1., 0.5, 0.]).unwrap();
        b.fill_from(o, &off).unwrap();
        b.fill_from(v, &all).unwrap();
        b.fill_from(t, &(10..10 + n as i32).collect::<Vec<_>>())
            .unwrap();
        b.fill_from(q, &(0..n as i32).collect::<Vec<_>>()).unwrap();
        b.finish().unwrap()
    };
    let reg = RefCellRegistry::builtin();
    let o = build(&[&[1, 4, 5], &[0, 1, 5, 2, 3], &[5, 4, 2]]);
    let s = crate::polygon::sorted(&o, &a).unwrap().unwrap();
    assert_eq!(s.from, [0, 2, 1]);
    let m = Arc::new(Mesh::from_pxf(s.mesh, &reg).unwrap());
    let names: Vec<_> = m.blocks().iter().map(|b| b.cell_name()).collect();
    assert_eq!(names, ["polygon3", "polygon5"]);
    let tags = |b: usize| m.blocks()[b].tags().unwrap().to_vec::<i32>().unwrap();
    assert_eq!((tags(0), tags(1)), (vec![10, 12], vec![11]));
    let part = m.partition().unwrap().to_vec::<i32>().unwrap();
    assert_eq!(part, [0, 2, 1]);
    assert!(crate::polygon::sorted(m.source(), &a).unwrap().is_none());
    assert_eq!(counts(1, m), [6, 8, 3]);
    // The straight corner of the ring of five is fine, a reentrant one or
    // the wrong way around is not.
    assert!(Mesh::from_pxf(build(&[&[0, 1, 5, 2, 3]]), &reg).is_ok());
    for ring in [&[0, 1, 4, 5, 3][..], &[3, 2, 5, 1, 0]] {
        let e = Mesh::from_pxf(build(&[ring]), &reg).unwrap_err();
        assert!(matches!(e, MeshError::InvertedCells { .. }), "{e}");
    }
}

/// Two cells of one type that share a facet, with the vertices of every
/// edge and face written down by hand.
struct Pair {
    cell: &'static str,
    dim: u8,
    points: &'static [[f64; 3]],
    cells: [&'static [i32]; 2],
    /// The edges, then the faces, of each cell (none of dimension `dim`).
    entities: Vec<[&'static str; 2]>,
    /// Vertices, edges, faces, cells: how many the mesh has.
    counts: &'static [usize],
    /// The facet both cells have.
    shared: &'static [i32],
}

const O: f64 = 0.0;
const I: f64 = 1.0;

fn pairs_by_hand() -> Vec<Pair> {
    vec![
        Pair {
            cell: "line2",
            dim: 1,
            points: &[[O, O, O], [I, O, O], [2.0, O, O]],
            cells: [&[0, 1], &[1, 2]],
            entities: vec![],
            counts: &[3, 2],
            shared: &[1],
        },
        Pair {
            cell: "tri3",
            dim: 2,
            points: &[[O, O, O], [I, O, O], [O, I, O], [I, I, O]],
            cells: [&[0, 1, 2], &[1, 3, 2]],
            entities: vec![["0-1 0-2 1-2", "1-2 1-3 2-3"]],
            counts: &[4, 5, 2],
            shared: &[1, 2],
        },
        Pair {
            cell: "quad4",
            dim: 2,
            points: &[
                [O, O, O],
                [I, O, O],
                [2.0, O, O],
                [O, I, O],
                [I, I, O],
                [2.0, I, O],
            ],
            cells: [&[0, 1, 3, 4], &[1, 2, 4, 5]],
            entities: vec![["0-1 0-3 1-4 3-4", "1-2 1-4 2-5 4-5"]],
            counts: &[6, 7, 2],
            shared: &[1, 4],
        },
        Pair {
            cell: "tet4",
            dim: 3,
            points: &[[O, O, O], [I, O, O], [O, I, O], [O, O, I], [I, I, I]],
            cells: [&[0, 1, 2, 3], &[1, 2, 3, 4]],
            entities: vec![
                ["0-1 0-2 0-3 1-2 1-3 2-3", "1-2 1-3 1-4 2-3 2-4 3-4"],
                ["0-1-2 0-1-3 0-2-3 1-2-3", "1-2-3 1-2-4 1-3-4 2-3-4"],
            ],
            counts: &[5, 9, 7, 2],
            shared: &[1, 2, 3],
        },
        Pair {
            cell: "hex8",
            dim: 3,
            points: &[
                [O, O, O],
                [I, O, O],
                [2.0, O, O],
                [O, I, O],
                [I, I, O],
                [2.0, I, O],
                [O, O, I],
                [I, O, I],
                [2.0, O, I],
                [O, I, I],
                [I, I, I],
                [2.0, I, I],
            ],
            cells: [&[0, 1, 3, 4, 6, 7, 9, 10], &[1, 2, 4, 5, 7, 8, 10, 11]],
            entities: vec![
                [
                    "0-1 0-3 0-6 1-4 1-7 3-4 3-9 4-10 6-7 6-9 7-10 9-10",
                    "1-2 1-4 1-7 2-5 2-8 4-5 4-10 5-11 7-8 7-10 8-11 10-11",
                ],
                [
                    "0-1-3-4 0-1-6-7 0-3-6-9 1-4-7-10 3-4-9-10 6-7-9-10",
                    "1-2-4-5 1-2-7-8 1-4-7-10 2-5-8-11 4-5-10-11 7-8-10-11",
                ],
            ],
            counts: &[12, 20, 11, 2],
            shared: &[1, 4, 7, 10],
        },
        Pair {
            cell: "wedge6",
            dim: 3,
            points: &[
                [O, O, O],
                [I, O, O],
                [O, I, O],
                [O, O, I],
                [I, O, I],
                [O, I, I],
                [O, O, 2.0],
                [I, O, 2.0],
                [O, I, 2.0],
            ],
            cells: [&[0, 1, 2, 3, 4, 5], &[3, 4, 5, 6, 7, 8]],
            entities: vec![
                [
                    "0-1 0-2 0-3 1-2 1-4 2-5 3-4 3-5 4-5",
                    "3-4 3-5 3-6 4-5 4-7 5-8 6-7 6-8 7-8",
                ],
                [
                    "0-1-2 0-1-3-4 0-2-3-5 1-2-4-5 3-4-5",
                    "3-4-5 3-4-6-7 3-5-6-8 4-5-7-8 6-7-8",
                ],
            ],
            counts: &[9, 15, 9, 2],
            shared: &[3, 4, 5],
        },
        Pair {
            cell: "pyramid5",
            dim: 3,
            points: &[
                [O, O, O],
                [I, O, O],
                [O, I, O],
                [I, I, O],
                [O, O, I],
                [O, O, -1.0],
            ],
            cells: [&[0, 1, 2, 3, 4], &[0, 2, 1, 3, 5]],
            entities: vec![
                [
                    "0-1 0-2 0-4 1-3 1-4 2-3 2-4 3-4",
                    "0-1 0-2 0-5 1-3 1-5 2-3 2-5 3-5",
                ],
                [
                    "0-1-2-3 0-1-4 0-2-4 1-3-4 2-3-4",
                    "0-1-2-3 0-1-5 0-2-5 1-3-5 2-3-5",
                ],
            ],
            counts: &[6, 12, 9, 2],
            shared: &[0, 1, 2, 3],
        },
    ]
}

#[test]
fn topology_of_every_cell_by_hand() {
    let pairs = pairs_by_hand();
    let reg = RefCellRegistry::builtin();
    // Ids 1 to 7: every built-in cell but the point.
    for id in 1..8 {
        let name = &reg.get(CellTypeId(id)).name;
        assert!(pairs.iter().any(|p| p.cell.starts_with(&**name)), "{name}");
    }
    for p in pairs {
        let s = Spec {
            dim: p.dim,
            gdim: p.dim,
            points: p.points.to_vec(),
            blocks: vec![(p.cell, 1, p.cells.concat())],
            facets: vec![],
            unit: "m",
            hanging: false,
        };
        let m = mesh(&s).unwrap();
        with_ctx(2, move |ctx| {
            let t = Topology::new(m);
            let have: Vec<usize> = (0..=p.dim).map(|d| t.count(ctx, d).unwrap()).collect();
            assert_eq!(have, p.counts, "{}", p.cell);
            // The vertices of entity e of dimension d, ascending.
            let of = |d: u8, e: i32| {
                if d == 0 {
                    return vec![e];
                }
                let mut v = t.connectivity(ctx, d, 0).unwrap().row(e as usize).to_vec();
                v.sort_unstable();
                v
            };
            for (d, hand) in (1..).zip(&p.entities) {
                let down = t.connectivity(ctx, p.dim, d).unwrap();
                for (c, hand) in hand.iter().enumerate() {
                    let mut have: Vec<_> = down.row(c).iter().map(|&e| of(d, e)).collect();
                    have.sort_unstable();
                    let hand: Vec<Vec<i32>> = hand
                        .split(' ')
                        .map(|e| e.split('-').map(|v| v.parse().unwrap()).collect())
                        .collect();
                    assert_eq!(have, hand, "{} cell {c}, dimension {d}", p.cell);
                }
            }
            // One facet has both cells, every other has one.
            let up = t.connectivity(ctx, p.dim - 1, p.dim).unwrap();
            for f in 0..up.len() {
                let both = of(p.dim - 1, f as i32) == p.shared;
                assert_eq!(up.row(f).len(), if both { 2 } else { 1 }, "{}", p.cell);
            }
        });
    }
}

/// Every cell of every order that VTK or Gmsh has, as a mesh of one cell:
/// out to the convention and back gives the same bytes, and the cell the
/// convention lists sits on the convention's own positions.
#[test]
fn meshes_of_every_order_round_trip() {
    let reg = RefCellRegistry::builtin();
    let o = Orderings::builtin();
    let (vtk, gmsh) = (OrderingTable::vtk(), OrderingTable::gmsh());
    let a = alloc();
    for (fmt, table) in [("vtk", &vtk), ("gmsh", &gmsh)] {
        for (t, pos) in &table.cells {
            let (id, order, n) = reg.resolve(t).unwrap();
            let cell = reg.get(id);
            if cell.dim == 0 {
                continue;
            }
            // The nodes shuffled, so that no order comes out right by luck.
            let step = (n / 2 + 1..).find(|s| (2..=n).all(|f| n % f != 0 || s % f != 0));
            let conn: Vec<i32> = (0..n).map(|i| (i * step.unwrap() % n) as i32).collect();
            let mut points = vec![[0.0; 3]; n];
            for (x, &p) in cell.layout(order).unwrap().points.iter().zip(&conn) {
                points[p as usize] = *x;
            }
            let s = Spec {
                dim: cell.dim,
                gdim: cell.dim,
                points: points.clone(),
                blocks: vec![(t.as_str(), order, conn)],
                facets: vec![],
                unit: "m",
                hanging: false,
            };
            let obj = object(&a, &s).unwrap();
            let out = o.convert(&obj, "pxf-1", fmt, &reg, &a).unwrap();
            let nodes = out.array("blocks/0/connectivity").unwrap();
            for (&p, x) in nodes.to_vec::<i32>().unwrap().iter().zip(pos) {
                let y = points[p as usize];
                assert!((0..3).all(|k| (x[k] - y[k]).abs() < 1e-9), "{fmt} {t}");
            }
            let mut back = o.convert(&out, fmt, "pxf-1", &reg, &a).unwrap();
            assert_eq!(back.content_hash(), obj.content_hash(), "{fmt} {t}");
            // Through the other convention, where it has the cell.
            let other = if fmt == "vtk" {
                ("gmsh", &gmsh)
            } else {
                ("vtk", &vtk)
            };
            if other.1.cells.contains_key(t) {
                let there = o.convert(&out, fmt, other.0, &reg, &a).unwrap();
                back = o.convert(&there, other.0, "pxf-1", &reg, &a).unwrap();
                assert_eq!(back.content_hash(), obj.content_hash(), "{fmt} {t}");
            }
        }
    }
}

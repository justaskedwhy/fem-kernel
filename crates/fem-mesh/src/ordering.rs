//! Node-ordering converters, used only at the boundary (D-017).
//!
//! Inside the kernel every cell is in pxf-1 order. A mesher or writer that
//! uses another convention declares it, and the kernel converts once, at
//! the mesher's output or the writer's input. Conventions are data files
//! (`orderings/<name>.json`): each lists, per cell type, where every node
//! of that convention sits in the pxf-1 reference cell. The permutation is
//! found by matching coordinates, so adding a convention needs no code.
//!
//! The built-in tables cover orders 1 to 8: every Gmsh cell, and VTK's
//! classic cells (orders 1 and 2) plus its Lagrange cells (orders 3 to 8;
//! VTK has no Lagrange pyramid). `tools/orderings/gen.py` regenerates them
//! from the Gmsh and VTK libraries themselves.

use std::collections::BTreeMap;

use fem_pxf::{PxfBuilder, PxfObject};
use fem_shm::Allocator;
use serde::Deserialize;

use crate::refcell::RefCellRegistry;
use crate::{MeshError, Result};

/// One node-ordering convention.
#[derive(Clone, Debug, Deserialize)]
pub struct OrderingTable {
    /// Name, e.g. `vtk`.
    pub ordering: String,
    /// Cell type name -> node positions in the pxf-1 reference cell.
    pub cells: BTreeMap<String, Vec<[f64; 3]>>,
    /// Cell type name -> the convention's own cell type number (VTK cell
    /// type id, Gmsh element type), for writers. Optional.
    #[serde(default)]
    pub cell_types: BTreeMap<String, u32>,
}

impl OrderingTable {
    /// Reads a table from its JSON text.
    pub fn from_json(text: &str) -> Result<OrderingTable> {
        serde_json::from_str(text).map_err(|e| MeshError::Check(format!("ordering table: {e}")))
    }

    /// The built-in VTK table.
    pub fn vtk() -> OrderingTable {
        OrderingTable::from_json(include_str!("../orderings/vtk.json")).expect("embedded table")
    }

    /// The built-in Gmsh table.
    pub fn gmsh() -> OrderingTable {
        OrderingTable::from_json(include_str!("../orderings/gmsh.json")).expect("embedded table")
    }
}

/// The conventions the kernel can convert between: pxf-1 itself plus the
/// tables it has.
#[derive(Clone, Debug)]
pub struct Orderings {
    tables: BTreeMap<String, OrderingTable>,
}

impl Orderings {
    /// VTK and Gmsh.
    pub fn builtin() -> Orderings {
        let mut tables = BTreeMap::new();
        for t in [OrderingTable::vtk(), OrderingTable::gmsh()] {
            tables.insert(t.ordering.clone(), t);
        }
        Orderings { tables }
    }

    /// Adds a convention from a data file.
    pub fn with(mut self, table: OrderingTable) -> Orderings {
        self.tables.insert(table.ordering.clone(), table);
        self
    }

    /// Names of every convention, `pxf-1` included.
    pub fn names(&self) -> Vec<String> {
        std::iter::once("pxf-1".to_string())
            .chain(self.tables.keys().cloned())
            .collect()
    }

    /// The permutation `p` with `pxf_node = p[external_node]` for one cell
    /// type, from `ordering` to pxf-1.
    pub fn to_pxf1(
        &self,
        ordering: &str,
        cell_type: &str,
        reg: &RefCellRegistry,
    ) -> Result<Vec<u16>> {
        let (id, order, nodes) = reg.resolve(cell_type)?;
        let cell = reg.get(id);
        let unknown = || MeshError::OrderingUnknown {
            cell: cell_type.to_string(),
            from: ordering.to_string(),
            to: "pxf-1".to_string(),
        };
        if ordering == "pxf-1" {
            return Ok((0..nodes as u16).collect());
        }
        if id.0 >= 8 {
            let m = match ordering {
                "vtk" => cell.vtk_map.clone(),
                "gmsh" => cell.gmsh_map.clone(),
                _ => None,
            };
            return m.ok_or_else(unknown);
        }
        let table = self.tables.get(ordering).ok_or_else(unknown)?;
        let name = format!("{}{}", cell.name, nodes);
        let pos = table.cells.get(&name).ok_or_else(unknown)?;
        let layout = cell.layout(order).ok_or_else(unknown)?;
        if pos.len() != layout.len() {
            return Err(unknown());
        }
        let mut perm = Vec::with_capacity(pos.len());
        for x in pos {
            let i = layout
                .points
                .iter()
                .position(|y| (0..3).all(|k| (x[k] - y[k]).abs() < 1e-9))
                .ok_or_else(unknown)?;
            perm.push(i as u16);
        }
        let mut seen = perm.clone();
        seen.sort_unstable();
        seen.dedup();
        if seen.len() != perm.len() {
            return Err(unknown());
        }
        Ok(perm)
    }

    /// Rewrites a `Mesh` object's cell and facet connectivity from one
    /// ordering to another and sets `node_ordering`. Every other array is
    /// copied as is.
    pub fn convert(
        &self,
        obj: &PxfObject,
        from: &str,
        to: &str,
        reg: &RefCellRegistry,
        alloc: &Allocator,
    ) -> Result<PxfObject> {
        let mut meta = obj.meta().clone();
        let have = meta
            .get("node_ordering")
            .and_then(|v| v.as_str())
            .unwrap_or("pxf-1");
        if have != from {
            return Err(MeshError::Check(format!(
                "mesh is in `{have}` ordering, asked to convert from `{from}`"
            )));
        }
        meta["node_ordering"] = serde_json::json!(to);
        // Path -> (from -> pxf-1, to -> pxf-1) permutations.
        let mut perms: BTreeMap<String, (Vec<u16>, Vec<u16>)> = BTreeMap::new();
        for (key, prefix) in [("cell_blocks", "blocks"), ("facet_blocks", "facets")] {
            let list = meta
                .get(key)
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            for (i, b) in list.iter().enumerate() {
                let ct = b
                    .get("cell_type")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default();
                if matches!(ct, "polygon" | "polyhedron") {
                    continue;
                }
                perms.insert(
                    format!("{prefix}/{i}/connectivity"),
                    (self.to_pxf1(from, ct, reg)?, self.to_pxf1(to, ct, reg)?),
                );
            }
        }
        let mut b = PxfBuilder::new(alloc, &obj.header().schema, meta);
        if let Some(p) = &obj.header().producer {
            b = b.producer(p.clone());
        }
        let mut slots = Vec::new();
        for (p, a) in obj.arrays() {
            slots.push((b.array(p.as_str(), a.dtype(), a.shape(), a.unit())?, p, a));
        }
        for (slot, path, a) in slots {
            let r = a.read()?;
            match perms.get(path.as_str()) {
                None => b.fill_bytes(slot, r.bytes())?,
                Some((pf, pt)) => {
                    let src = r.as_slice::<i32>()?;
                    let k = a.shape()[1].max(1);
                    b.fill(slot, |w: &mut [i32]| {
                        let mut pxf = vec![0i32; k];
                        for (row_in, row_out) in src.chunks_exact(k).zip(w.chunks_exact_mut(k)) {
                            for (j, &v) in row_in.iter().enumerate() {
                                pxf[pf[j] as usize] = v;
                            }
                            for (j, o) in row_out.iter_mut().enumerate() {
                                *o = pxf[pt[j] as usize];
                            }
                        }
                    })?;
                }
            }
        }
        Ok(b.finish()?)
    }
}

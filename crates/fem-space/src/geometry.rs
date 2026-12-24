//! The reference-to-physical map (D-082): a field in a function space
//! behind one trait. The default is a Lagrange field over the mesh nodes;
//! IGA function_space modules bring their own.

use std::fmt::Debug;
use std::sync::Arc;

use fem_mesh::{CellBlock, Mesh};

use crate::element::{BasisTable, Element};
use crate::lagrange::Lagrange;
use crate::{Result, SpaceError};

/// Geometry at points of a batch of cells, row-major:
/// `x[(c * q + p) * gdim + i]`, `j[((c * q + p) * gdim + i) * dim + a]`,
/// `detj[c * q + p]`, `jinv[((c * q + p) * dim + a) * gdim + i]`.
/// For cells of lower dimension than the space (shells, wires) `detj` is
/// the measure `sqrt(det(J^T J))` and `jinv` the pseudo-inverse.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GeomTable {
    /// Cells.
    pub ncells: usize,
    /// Points per cell.
    pub npts: usize,
    /// Space dimension.
    pub gdim: usize,
    /// Reference dimension.
    pub dim: usize,
    /// Physical points.
    pub x: Vec<f64>,
    /// Jacobians.
    pub j: Vec<f64>,
    /// Determinants (or measures).
    pub detj: Vec<f64>,
    /// Inverses (or pseudo-inverses).
    pub jinv: Vec<f64>,
}

impl GeomTable {
    /// The table for given points and Jacobians; determinants and inverses
    /// follow from the Jacobians.
    pub fn from_map(npts: usize, gdim: usize, dim: usize, x: Vec<f64>, j: Vec<f64>) -> GeomTable {
        let rows = x.len() / gdim.max(1);
        let mut t = GeomTable {
            ncells: rows / npts.max(1),
            npts,
            gdim,
            dim,
            x,
            detj: vec![0.0; rows],
            jinv: vec![0.0; rows * dim * gdim],
            j,
        };
        let k = gdim * dim;
        for r in 0..rows {
            let inv = &mut t.jinv[r * k..(r + 1) * k];
            t.detj[r] = invert_jacobian(&t.j[r * k..(r + 1) * k], gdim, dim, inv);
        }
        t
    }
}

/// Reference -> physical map (D-082).
pub trait GeometryMap: Send + Sync + Debug {
    /// Space dimension.
    fn gdim(&self) -> u8;

    /// x, J, det J and J^-1 at `ref_pts` on cells `cells` (indices within
    /// cell block `block`).
    fn eval(
        &self,
        block: u16,
        cells: &[i32],
        ref_pts: &[[f64; 3]],
        out: &mut GeomTable,
    ) -> Result<()>;
}

/// The default map: Lagrange of each block's geometry order over the mesh
/// nodes.
#[derive(Debug)]
pub struct NodeGeometry {
    gdim: usize,
    points: Vec<f64>,
    blocks: Vec<(Arc<dyn Element>, Vec<i32>, usize)>,
}

impl NodeGeometry {
    /// The map of a mesh. Polygon blocks have no node map (D-021).
    pub fn new(mesh: &Mesh) -> Result<NodeGeometry> {
        NodeGeometry::with(mesh, &[])
    }

    /// The same, with these elements, one per block, for the cells the
    /// kernel has no basis for (D-042). Such an element must have its dofs
    /// at the nodes of the mesh.
    pub fn with(mesh: &Mesh, elements: &[Arc<dyn Element>]) -> Result<NodeGeometry> {
        let points = mesh.points().to_vec::<f64>()?;
        let mut blocks = Vec::new();
        for (i, b) in mesh.blocks().iter().enumerate() {
            match b {
                CellBlock::Fixed {
                    refcell,
                    order,
                    conn,
                    ..
                } => {
                    let nodes = refcell.layout(*order).map(|l| &l.points);
                    let own = elements.get(i).filter(|e| {
                        let at = e.functionals().map(|f| &f.points);
                        at.is_some() && at == nodes
                    });
                    let el: Arc<dyn Element> = match (Lagrange::on(refcell.clone(), *order), own) {
                        (Ok(l), _) => Arc::new(l),
                        (Err(_), Some(e)) => e.clone(),
                        (Err(e), None) => return Err(e),
                    };
                    let k = conn.shape()[1];
                    blocks.push((el, conn.to_vec::<i32>()?, k));
                }
                CellBlock::Poly { .. } => {
                    return Err(SpaceError::ElementCell {
                        element: "default geometry map".into(),
                        cell: b.cell_name().into(),
                        msg: "polytopal blocks need a function_space module with its own geometry map"
                            .into(),
                    });
                }
            }
        }
        Ok(NodeGeometry {
            gdim: mesh.gdim as usize,
            points,
            blocks,
        })
    }
}

/// Fills `det` and `inv` from one Jacobian `jm` (gdim x dim).
pub(crate) fn invert_jacobian(jm: &[f64], gdim: usize, dim: usize, inv: &mut [f64]) -> f64 {
    if gdim == dim {
        match dim {
            1 => {
                inv[0] = 1.0 / jm[0];
                jm[0]
            }
            2 => {
                let d = jm[0] * jm[3] - jm[1] * jm[2];
                inv[0] = jm[3] / d;
                inv[1] = -jm[1] / d;
                inv[2] = -jm[2] / d;
                inv[3] = jm[0] / d;
                d
            }
            3 => {
                let m = |i: usize, a: usize| jm[i * 3 + a];
                let c00 = m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1);
                let c01 = m(1, 2) * m(2, 0) - m(1, 0) * m(2, 2);
                let c02 = m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0);
                let d = m(0, 0) * c00 + m(0, 1) * c01 + m(0, 2) * c02;
                inv[0] = c00 / d;
                inv[1] = (m(0, 2) * m(2, 1) - m(0, 1) * m(2, 2)) / d;
                inv[2] = (m(0, 1) * m(1, 2) - m(0, 2) * m(1, 1)) / d;
                inv[3] = c01 / d;
                inv[4] = (m(0, 0) * m(2, 2) - m(0, 2) * m(2, 0)) / d;
                inv[5] = (m(0, 2) * m(1, 0) - m(0, 0) * m(1, 2)) / d;
                inv[6] = c02 / d;
                inv[7] = (m(0, 1) * m(2, 0) - m(0, 0) * m(2, 1)) / d;
                inv[8] = (m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0)) / d;
                d
            }
            _ => 1.0,
        }
    } else {
        // G = J^T J (dim x dim); measure sqrt(det G); pinv = G^-1 J^T.
        let mut g = [0.0; 9];
        for a in 0..dim {
            for b in 0..dim {
                g[a * dim + b] = (0..gdim).map(|i| jm[i * dim + a] * jm[i * dim + b]).sum();
            }
        }
        let mut ginv = [0.0; 9];
        let det = invert_jacobian(&g[..dim * dim], dim, dim, &mut ginv[..dim * dim]);
        for a in 0..dim {
            for i in 0..gdim {
                inv[a * gdim + i] = (0..dim).map(|b| ginv[a * dim + b] * jm[i * dim + b]).sum();
            }
        }
        det.sqrt()
    }
}

impl GeometryMap for NodeGeometry {
    fn gdim(&self) -> u8 {
        self.gdim as u8
    }

    fn eval(
        &self,
        block: u16,
        cells: &[i32],
        ref_pts: &[[f64; 3]],
        out: &mut GeomTable,
    ) -> Result<()> {
        let (el, conn, k) = &self.blocks[block as usize];
        let dim = el.refcell().dim as usize;
        let gdim = self.gdim;
        let q = ref_pts.len();
        let mut tab = BasisTable::default();
        el.tabulate(ref_pts, 1, &mut tab)?;
        *out = GeomTable {
            ncells: cells.len(),
            npts: q,
            gdim,
            dim,
            x: vec![0.0; cells.len() * q * gdim],
            j: vec![0.0; cells.len() * q * gdim * dim],
            detj: vec![0.0; cells.len() * q],
            jinv: vec![0.0; cells.len() * q * dim * gdim],
        };
        for (ci, &c) in cells.iter().enumerate() {
            let nodes = &conn[c as usize * k..(c as usize + 1) * k];
            for p in 0..q {
                let row = ci * q + p;
                let mut jm = [0.0; 9];
                for (i, &nd) in nodes.iter().enumerate() {
                    let xn = &self.points[nd as usize * 3..nd as usize * 3 + 3];
                    let v = tab.value(p, i);
                    for g in 0..gdim {
                        out.x[row * gdim + g] += v * xn[g];
                        for a in 0..dim {
                            jm[g * dim + a] += tab.deriv(p, i, a) * xn[g];
                        }
                    }
                }
                out.j[row * gdim * dim..(row + 1) * gdim * dim].copy_from_slice(&jm[..gdim * dim]);
                let inv = &mut out.jinv[row * dim * gdim..(row + 1) * dim * gdim];
                out.detj[row] = invert_jacobian(&jm[..gdim * dim], gdim, dim, inv);
            }
        }
        Ok(())
    }
}

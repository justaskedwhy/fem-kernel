//! The nodal element of order 1 on a polygon (D-021), after N. Sukumar and
//! A. Tabarraei, "Conforming polygonal finite elements", Int. J. Numer.
//! Meth. Engng. 61 (2004), 2045-2066.
//!
//! On the regular polygon the basis function of a vertex is Wachspress'
//! rational one: the product of the distances to all sides that do not
//! touch the vertex, over the sum of these products. They sum up to one,
//! reproduce linear functions, and are linear along every side, so the
//! cell fits to triangles and quadrilaterals. The same functions map the
//! regular polygon to the cell, which works for every convex one.

use std::sync::Arc;

use fem_mesh::{RefCell, polygon};

use crate::element::{BasisTable, Element, ElementSpec, LocalFunctionals, MapKind};
use crate::error::{Result, SpaceError};
use crate::lagrange::Lagrange;

/// Order 1 on `polygon<n>`.
#[derive(Clone, Debug)]
pub struct Polygonal {
    spec: ElementSpec,
    refcell: Arc<RefCell>,
    /// `a . x + b >= 0` inside, for every side.
    sides: Vec<[f64; 3]>,
    block: usize,
    dofs: Vec<u16>,
    functionals: LocalFunctionals,
}

/// The kernel's own nodal element of `order` on a cell, with `block`
/// interleaved copies.
pub fn nodal(refcell: Arc<RefCell>, order: u8, block: usize) -> Result<Arc<dyn Element>> {
    Ok(match polygon::sides(&refcell.name) {
        Some(_) => Arc::new(Polygonal::on(refcell, order)?.blocked(block)),
        None => Arc::new(Lagrange::on(refcell, order)?.blocked(block)),
    })
}

impl Polygonal {
    /// The element of `order`, which must be 1.
    pub fn on(refcell: Arc<RefCell>, order: u8) -> Result<Polygonal> {
        let wrong = |msg: &str| SpaceError::ElementCell {
            element: format!("Lagrange order {order}"),
            cell: refcell.name.clone(),
            msg: msg.into(),
        };
        let n = polygon::sides(&refcell.name).ok_or_else(|| wrong("not a polygon"))?;
        if order != 1 {
            return Err(wrong(
                "polygons have order 1 only; a higher one needs an element module",
            ));
        }
        let side = |i: usize| {
            let (a, b) = (refcell.vertices[i], refcell.vertices[(i + 1) % n]);
            let m = [-(b[1] - a[1]), b[0] - a[0]];
            [m[0], m[1], -(m[0] * a[0] + m[1] * a[1])]
        };
        Ok(Polygonal {
            spec: ElementSpec {
                family: "Lagrange".into(),
                order,
                highest_degree: None,
                cell_type: refcell.name.clone(),
                value_shape: vec![],
                dofs_per_entity: [1, 0, 0, 0],
                faces: None,
                continuity: "H1".into(),
                mapping: MapKind::Identity,
            },
            sides: (0..n).map(side).collect(),
            block: 1,
            dofs: (0..n as u16).collect(),
            functionals: LocalFunctionals {
                points: refcell.vertices.clone(),
            },
            refcell,
        })
    }

    /// The same element with `block` interleaved copies.
    pub fn blocked(mut self, block: usize) -> Polygonal {
        self.block = block.max(1);
        self.spec.value_shape = match self.block {
            1 => vec![],
            n => vec![n],
        };
        self
    }
}

/// A function's value, first and second derivatives (xx, xy, yy).
type Jet = [f64; 6];

fn times(a: &Jet, b: &Jet) -> Jet {
    [
        a[0] * b[0],
        a[1] * b[0] + a[0] * b[1],
        a[2] * b[0] + a[0] * b[2],
        a[3] * b[0] + 2.0 * a[1] * b[1] + a[0] * b[3],
        a[4] * b[0] + a[1] * b[2] + a[2] * b[1] + a[0] * b[4],
        a[5] * b[0] + 2.0 * a[2] * b[2] + a[0] * b[5],
    ]
}

/// `w / s`.
fn over(w: &Jet, s: &Jet) -> Jet {
    let v = w[0] / s[0];
    let (x, y) = ((w[1] - v * s[1]) / s[0], (w[2] - v * s[2]) / s[0]);
    [
        v,
        x,
        y,
        (w[3] - 2.0 * x * s[1] - v * s[3]) / s[0],
        (w[4] - x * s[2] - y * s[1] - v * s[4]) / s[0],
        (w[5] - 2.0 * y * s[2] - v * s[5]) / s[0],
    ]
}

impl Element for Polygonal {
    fn spec(&self) -> &ElementSpec {
        &self.spec
    }

    fn refcell(&self) -> &Arc<RefCell> {
        &self.refcell
    }

    fn ndofs(&self) -> usize {
        self.sides.len()
    }

    fn block_size(&self) -> usize {
        self.block
    }

    fn entity_dofs(&self, dim: u8, entity: usize) -> &[u16] {
        match dim {
            0 => &self.dofs[entity..=entity],
            _ => &[],
        }
    }

    fn entity_perm(&self, dim: u8, entity: usize, _code: u8) -> &[u16] {
        self.entity_dofs(dim, entity)
    }

    fn tabulate(&self, pts: &[[f64; 3]], nderiv: u8, out: &mut BasisTable) -> Result<()> {
        let n = self.sides.len();
        *out = BasisTable {
            npts: pts.len(),
            ndofs: n,
            dim: 2,
            ncomp: 1,
            nderiv,
            ..BasisTable::default()
        };
        for p in pts {
            let line = |s: &[f64; 3]| [s[0] * p[0] + s[1] * p[1] + s[2], s[0], s[1], 0.0, 0.0, 0.0];
            let l: Vec<Jet> = self.sides.iter().map(line).collect();
            // Sides i - 1 and i touch vertex i.
            let w: Vec<Jet> = (0..n)
                .map(|i| {
                    let rest = (1..n - 1).map(|k| &l[(i + k) % n]);
                    rest.fold([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], |a, b| times(&a, b))
                })
                .collect();
            let mut sum = [0.0; 6];
            for w in &w {
                (0..6).for_each(|k| sum[k] += w[k]);
            }
            for w in &w {
                let f = over(w, &sum);
                out.values.push(f[0]);
                if nderiv >= 1 {
                    out.derivs.extend([f[1], f[2]]);
                }
                if nderiv >= 2 {
                    out.hess.extend([f[3], f[4], f[4], f[5]]);
                }
            }
        }
        Ok(())
    }

    fn functionals(&self) -> Option<&LocalFunctionals> {
        Some(&self.functionals)
    }
}

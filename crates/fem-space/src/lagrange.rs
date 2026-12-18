//! Built-in Lagrange elements on every built-in cell, nodes in pxf-1 order
//! (the mesh's own node layout, so the default geometry map is a Lagrange
//! field over the mesh nodes, D-082).
//!
//! Orders 1 to 8 on line, tri, quad, tet, hex and wedge; order 1 on the
//! pyramid (rational basis).

use std::collections::HashMap;
use std::sync::Arc;

use fem_mesh::{CellTypeId, NodeLayout, RefCell, RefCellRegistry};

use crate::element::{BasisTable, Element, ElementSpec, LocalFunctionals, MapKind};
use crate::poly;
use crate::{Result, SpaceError};

/// A nodal Lagrange element.
#[derive(Debug)]
pub struct Lagrange {
    spec: ElementSpec,
    refcell: Arc<RefCell>,
    layout: NodeLayout,
    exps: Vec<[usize; 3]>,
    /// `coeffs[m * n + i]`: coefficient of polynomial m in basis function i.
    coeffs: Vec<f64>,
    block: usize,
    perms: HashMap<(u8, usize, u8), Vec<u16>>,
    functionals: LocalFunctionals,
}

fn unsupported(cell: &str, order: u8, msg: &str) -> SpaceError {
    SpaceError::ElementCell {
        element: format!("Lagrange order {order}"),
        cell: cell.to_string(),
        msg: msg.to_string(),
    }
}

impl Lagrange {
    /// Scalar Lagrange of `order` on a built-in cell.
    pub fn new(cell: CellTypeId, order: u8) -> Result<Lagrange> {
        let reg = RefCellRegistry::builtin();
        Lagrange::on(reg.get(cell).clone(), order)
    }

    /// Scalar Lagrange of `order` on any reference cell that has a pxf-1
    /// layout of that order.
    pub fn on(refcell: Arc<RefCell>, order: u8) -> Result<Lagrange> {
        let name = refcell.name.clone();
        let layout = refcell
            .layout(order)
            .ok_or_else(|| unsupported(&name, order, "no pxf-1 node layout of this order"))?
            .clone();
        let (exps, coeffs) = if name == "pyramid" {
            if order != 1 {
                return Err(unsupported(&name, order, "pyramids support order 1 only"));
            }
            (Vec::new(), Vec::new())
        } else {
            let exps = poly::exponents(&name, order as usize)
                .ok_or_else(|| unsupported(&name, order, "not a built-in cell"))?;
            let n = layout.len();
            if exps.len() != n {
                return Err(unsupported(
                    &name,
                    order,
                    &format!("{} nodes but a space of dimension {}", n, exps.len()),
                ));
            }
            // Vandermonde V[node][poly]; basis = polys * V^-1.
            let mut v = vec![0.0; n * n];
            for (a, p) in layout.points.iter().enumerate() {
                let e = poly::eval_space(&exps, order as usize, p);
                v[a * n..(a + 1) * n].copy_from_slice(&e.v);
            }
            let inv = poly::invert(&v, n)
                .ok_or_else(|| unsupported(&name, order, "singular Vandermonde matrix"))?;
            (exps, inv)
        };
        // Most dofs on any entity of the dimension (a wedge's quad faces
        // carry more than its triangles).
        let counts = |d: usize| -> usize {
            layout.entity_nodes[d]
                .iter()
                .map(|l| l.len())
                .max()
                .unwrap_or(0)
        };
        let dim = refcell.dim as usize;
        let mut dofs_per_entity = [0usize; 4];
        for (d, slot) in dofs_per_entity.iter_mut().enumerate().take(dim + 1) {
            *slot = counts(d);
        }
        let spec = ElementSpec {
            family: "Lagrange".into(),
            order,
            cell_type: name,
            value_shape: vec![],
            dofs_per_entity,
            continuity: "H1".into(),
            mapping: MapKind::Identity,
        };
        let functionals = LocalFunctionals {
            points: layout.points.clone(),
        };
        let mut el = Lagrange {
            spec,
            refcell,
            layout,
            exps,
            coeffs,
            block: 1,
            perms: HashMap::new(),
            functionals,
        };
        el.perms = el.make_perms();
        Ok(el)
    }

    /// The same element with `block` interleaved copies (a vector field
    /// from scalar Lagrange; value shape `[block]`).
    pub fn blocked(mut self, block: usize) -> Lagrange {
        self.block = block.max(1);
        self.spec.value_shape = if self.block == 1 {
            vec![]
        } else {
            vec![self.block]
        };
        self
    }

    /// The node layout.
    pub fn layout(&self) -> &NodeLayout {
        &self.layout
    }

    /// Orientation permutations of every shared entity (edges, and faces of
    /// 3D cells), for every code.
    fn make_perms(&self) -> HashMap<(u8, usize, u8), Vec<u16>> {
        let mut out = HashMap::new();
        let rc = &self.refcell;
        for d in 1..rc.dim {
            for (e, verts) in rc.sub_entities(d).iter().enumerate() {
                let nodes = &self.layout.entity_nodes[d as usize][e];
                let vx: Vec<[f64; 3]> = verts.iter().map(|&v| rc.vertices[v as usize]).collect();
                let ncodes: u8 = match (d, verts.len()) {
                    (1, _) => 2,
                    (_, n) => 2 * n as u8,
                };
                for code in 0..ncodes {
                    let mut keyed: Vec<(Vec<i64>, u16)> = nodes
                        .iter()
                        .map(|&nd| {
                            let p = self.layout.points[nd as usize];
                            (canonical_key(&vx, &p, d, code), nd)
                        })
                        .collect();
                    keyed.sort();
                    out.insert((d, e, code), keyed.into_iter().map(|(_, n)| n).collect());
                }
            }
        }
        out
    }

    fn tab_pyramid(&self, p: &[f64; 3]) -> ([f64; 5], [[f64; 3]; 5]) {
        let (x, y, z) = (p[0], p[1], p[2]);
        let w = 1.0 - z;
        if w.abs() < 1e-14 {
            // The apex: limits of the rational functions.
            return (
                [0.0, 0.0, 0.0, 0.0, 1.0],
                [
                    [-1.0, -1.0, -1.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
            );
        }
        let v = [
            (w - x) * (w - y) / w,
            x * (w - y) / w,
            (w - x) * y / w,
            x * y / w,
            z,
        ];
        let d = [
            [
                -(w - y) / w,
                -(w - x) / w,
                (-(w - y) - (w - x)) / w + (w - x) * (w - y) / (w * w),
            ],
            [(w - y) / w, -x / w, -x / w + x * (w - y) / (w * w)],
            [-y / w, (w - x) / w, -y / w + (w - x) * y / (w * w)],
            [y / w, x / w, x * y / (w * w)],
            [0.0, 0.0, 1.0],
        ];
        (v, d)
    }
}

/// Coordinates of point `p` on an entity, expressed in the entity's
/// canonical vertex order for orientation `code`, rounded for sorting.
fn canonical_key(vx: &[[f64; 3]], p: &[f64; 3], d: u8, code: u8) -> Vec<i64> {
    let sub = |a: &[f64; 3], b: &[f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let round = |v: f64| (v * 1e9).round() as i64;
    if d == 1 {
        let e = sub(&vx[1], &vx[0]);
        let t = dot(sub(p, &vx[0]), e) / dot(e, e);
        let t = if code & 1 == 1 { 1.0 - t } else { t };
        return vec![round(t)];
    }
    // Face: solve p - v0 = a (v1 - v0) + b (v2 - v0) (flat faces).
    let e1 = sub(&vx[1], &vx[0]);
    let e2 = sub(&vx[2], &vx[0]);
    let r = sub(p, &vx[0]);
    let (g11, g12, g22) = (dot(e1, e1), dot(e1, e2), dot(e2, e2));
    let (b1, b2) = (dot(r, e1), dot(r, e2));
    let det = g11 * g22 - g12 * g12;
    let a = (b1 * g22 - b2 * g12) / det;
    let b = (g11 * b2 - g12 * b1) / det;
    // Weights of the face's vertices at p, in local vertex order.
    let w: Vec<f64> = if vx.len() == 3 {
        vec![1.0 - a - b, a, b]
    } else {
        vec![(1.0 - a) * (1.0 - b), a * (1.0 - b), (1.0 - a) * b, a * b]
    };
    // The ring of local vertices (quads walk a, b, d, c) and the canonical
    // walk the code describes: start at ring position r, forward if s = 0.
    let ring: Vec<usize> = if vx.len() == 4 {
        vec![0, 1, 3, 2]
    } else {
        vec![0, 1, 2]
    };
    let n = ring.len();
    let (r, s) = ((code / 2) as usize, code % 2);
    let at = |k: usize| -> usize {
        if s == 0 {
            ring[(r + k) % n]
        } else {
            ring[(r + n - k) % n]
        }
    };
    if n == 3 {
        vec![round(w[at(1)]), round(w[at(2)])]
    } else {
        // Canonical tensor axes: origin at(0), u towards at(1), v towards
        // at(3); the diagonal at(2) counts in both.
        let u = w[at(1)] + w[at(2)];
        let v = w[at(3)] + w[at(2)];
        vec![round(v), round(u)]
    }
}

impl Element for Lagrange {
    fn spec(&self) -> &ElementSpec {
        &self.spec
    }

    fn refcell(&self) -> &Arc<RefCell> {
        &self.refcell
    }

    fn ndofs(&self) -> usize {
        self.layout.len()
    }

    fn block_size(&self) -> usize {
        self.block
    }

    fn entity_dofs(&self, dim: u8, entity: usize) -> &[u16] {
        &self.layout.entity_nodes[dim as usize][entity]
    }

    fn entity_perm(&self, dim: u8, entity: usize, code: u8) -> &[u16] {
        match self.perms.get(&(dim, entity, code)) {
            Some(p) => p,
            None => self.entity_dofs(dim, entity),
        }
    }

    fn tabulate(&self, pts: &[[f64; 3]], nderiv: u8, out: &mut BasisTable) -> Result<()> {
        let n = self.ndofs();
        let dim = self.refcell.dim as usize;
        let pyramid = self.exps.is_empty();
        if pyramid && nderiv > 1 {
            return Err(unsupported(
                "pyramid",
                1,
                "second derivatives of the rational basis are not tabulated",
            ));
        }
        *out = BasisTable {
            npts: pts.len(),
            ndofs: n,
            dim,
            ncomp: 1,
            nderiv,
            values: vec![0.0; pts.len() * n],
            derivs: if nderiv >= 1 {
                vec![0.0; pts.len() * n * dim]
            } else {
                vec![]
            },
            hess: if nderiv >= 2 {
                vec![0.0; pts.len() * n * dim * dim]
            } else {
                vec![]
            },
        };
        for (q, p) in pts.iter().enumerate() {
            if pyramid {
                let (v, d) = self.tab_pyramid(p);
                for i in 0..n {
                    out.values[q * n + i] = v[i];
                    if nderiv >= 1 {
                        let row = (q * n + i) * dim;
                        out.derivs[row..row + dim].copy_from_slice(&d[i][..dim]);
                    }
                }
                continue;
            }
            let e = poly::eval_space(&self.exps, self.spec.order as usize, p);
            for i in 0..n {
                let mut v = 0.0;
                let mut g = [0.0; 3];
                let mut h = [0.0; 9];
                for m in 0..n {
                    let c = self.coeffs[m * n + i];
                    if c == 0.0 {
                        continue;
                    }
                    v += c * e.v[m];
                    if nderiv >= 1 {
                        for (ga, da) in g.iter_mut().zip(e.d[m]) {
                            *ga += c * da;
                        }
                    }
                    if nderiv >= 2 {
                        for (hk, em) in h.iter_mut().zip(e.h[m]) {
                            *hk += c * em;
                        }
                    }
                }
                out.values[q * n + i] = v;
                if nderiv >= 1 {
                    let row = (q * n + i) * dim;
                    out.derivs[row..row + dim].copy_from_slice(&g[..dim]);
                }
                if nderiv >= 2 {
                    for a in 0..dim {
                        for b in 0..dim {
                            out.hess[((q * n + i) * dim + a) * dim + b] = h[a * 3 + b];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn functionals(&self) -> Option<&LocalFunctionals> {
        Some(&self.functionals)
    }
}

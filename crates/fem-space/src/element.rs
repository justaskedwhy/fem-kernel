//! The local element (D-043, D-060): a basis on one reference cell. Built-in
//! Lagrange elements live in [`crate::lagrange`]; module-backed elements
//! implement [`Element`] in fem-host.

use std::fmt::Debug;
use std::sync::Arc;

use fem_mesh::RefCell;
use serde_json::{Value, json};

use crate::Result;

/// How reference basis functions map to the physical cell.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum MapKind {
    /// Scalar or componentwise values, unchanged.
    #[default]
    Identity,
    /// H(curl): J^-T.
    CovariantPiola,
    /// H(div): J / det J.
    ContravariantPiola,
    /// Matrix fields, tangential on both sides: J^-T ... J^-1.
    DoubleCovariantPiola,
    /// Matrix fields, normal on both sides: J ... J^T / det J^2.
    DoubleContravariantPiola,
}

impl MapKind {
    /// The name in `ElementSpec/1.0`.
    pub fn as_str(self) -> &'static str {
        match self {
            MapKind::Identity => "identity",
            MapKind::CovariantPiola => "covariant_piola",
            MapKind::ContravariantPiola => "contravariant_piola",
            MapKind::DoubleCovariantPiola => "double_covariant_piola",
            MapKind::DoubleContravariantPiola => "double_contravariant_piola",
        }
    }
}

/// What an element is (the meta of `ElementSpec/1.0`).
#[derive(Clone, Debug, PartialEq)]
pub struct ElementSpec {
    /// e.g. `"Lagrange"`.
    pub family: String,
    /// Polynomial order.
    pub order: u8,
    /// The degree of its highest polynomial, when that is above `order`.
    pub highest_degree: Option<u8>,
    /// Reference cell name, e.g. `"hex"`.
    pub cell_type: String,
    /// Shape of one value: `[]` scalar, `[3]` vector.
    pub value_shape: Vec<usize>,
    /// Dofs on each vertex, edge, face and cell interior; the most on a
    /// face when `faces` has two numbers.
    pub dofs_per_entity: [usize; 4],
    /// Dofs on a triangle and on a quadrilateral face, where they differ.
    pub faces: Option<[usize; 2]>,
    /// `"H1"`, `"Hcurl"`, `"Hdiv"` or `"L2"`.
    pub continuity: String,
    /// How it maps.
    pub mapping: MapKind,
}

impl ElementSpec {
    /// The degree it counts with in an integral.
    pub fn degree(&self) -> u8 {
        self.highest_degree.unwrap_or(0).max(self.order)
    }

    /// The `ElementSpec/1.0` meta.
    pub fn to_json(&self) -> Value {
        let mut out = json!({
            "family": self.family,
            "order": self.order,
            "cell_type": self.cell_type,
            "value_shape": self.value_shape,
            "dofs_per_entity": {
                "vertex": self.dofs_per_entity[0],
                "edge": self.dofs_per_entity[1],
                "face": match self.faces {
                    Some([tri, quad]) => json!({ "tri": tri, "quad": quad }),
                    None => json!(self.dofs_per_entity[2]),
                },
                "cell": self.dofs_per_entity[3],
            },
            "continuity": self.continuity,
            "mapping": self.mapping.as_str(),
        });
        if let Some(n) = self.highest_degree {
            out["highest_degree"] = json!(n);
        }
        out
    }
}

/// Basis values at points (the arrays of `BasisTable/1.0`), row-major:
/// `values[(q * ndofs + i) * ncomp + c]`,
/// `derivs[((q * ndofs + i) * dim + a) * ncomp + c]`,
/// `hess[(((q * ndofs + i) * dim + a) * dim + b) * ncomp + c]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BasisTable {
    /// Points.
    pub npts: usize,
    /// Basis functions.
    pub ndofs: usize,
    /// Reference dimension.
    pub dim: usize,
    /// Components of one value.
    pub ncomp: usize,
    /// Highest derivative filled (0, 1 or 2).
    pub nderiv: u8,
    /// Values.
    pub values: Vec<f64>,
    /// First derivatives (empty when `nderiv == 0`).
    pub derivs: Vec<f64>,
    /// Second derivatives (empty when `nderiv < 2`).
    pub hess: Vec<f64>,
}

impl BasisTable {
    /// Value of basis function `i` (component 0) at point `q`.
    pub fn value(&self, q: usize, i: usize) -> f64 {
        self.values[(q * self.ndofs + i) * self.ncomp]
    }

    /// Derivative along reference axis `a` of basis function `i`
    /// (component 0) at point `q`.
    pub fn deriv(&self, q: usize, i: usize, a: usize) -> f64 {
        self.derivs[((q * self.ndofs + i) * self.dim + a) * self.ncomp]
    }

    /// Second derivative along axes `a`, `b`.
    pub fn second(&self, q: usize, i: usize, a: usize, b: usize) -> f64 {
        self.hess[(((q * self.ndofs + i) * self.dim + a) * self.dim + b) * self.ncomp]
    }
}

/// Local functionals for interpolation: point evaluations at reference
/// points, one per dof (nodal elements).
#[derive(Clone, Debug, PartialEq)]
pub struct LocalFunctionals {
    /// One reference point per dof.
    pub points: Vec<[f64; 3]>,
}

/// A local element on one reference cell (element/1, D-060).
pub trait Element: Send + Sync + Debug {
    /// What the element is.
    fn spec(&self) -> &ElementSpec;

    /// The reference cell.
    fn refcell(&self) -> &Arc<RefCell>;

    /// Basis functions per cell (per component block).
    fn ndofs(&self) -> usize;

    /// Interleaved copies of the scalar basis (e.g. 3 for a 3D displacement
    /// built from scalar Lagrange, L-35). 1 for a plain element.
    fn block_size(&self) -> usize {
        1
    }

    /// Local dofs on local entity `entity` of dimension `dim`, in the
    /// entity's reference orientation.
    fn entity_dofs(&self, dim: u8, entity: usize) -> &[u16];

    /// For a shared entity seen with orientation `code` (D-024: edge flip
    /// bit, or face code `2r + s`): `perm[j]` is the local dof that holds
    /// the entity's `j`-th dof in its canonical orientation (lowest global
    /// vertex first). Neighbours that apply it agree on every shared dof.
    fn entity_perm(&self, dim: u8, entity: usize, code: u8) -> &[u16];

    /// Basis values (and derivatives up to `nderiv`) at reference points.
    fn tabulate(&self, pts: &[[f64; 3]], nderiv: u8, out: &mut BasisTable) -> Result<()>;

    /// The same at points that do not come again, as those of a quadrature
    /// rule do in every block of cells: nothing is kept of the table.
    fn tabulate_once(&self, pts: &[[f64; 3]], nderiv: u8, out: &mut BasisTable) -> Result<()> {
        self.tabulate(pts, nderiv, out)
    }

    /// Values of functions given by their dofs, `(functions, ndofs)`, at
    /// reference points, `(functions, points)`, when the element has its
    /// own way to compute them (D-043). `None`: the table gives them.
    fn evaluate(&self, _dofs: &[f64], _pts: &[[f64; 3]]) -> Result<Option<Vec<f64>>> {
        Ok(None)
    }

    /// True when [`Element::evaluate`] has an answer.
    fn evaluates(&self) -> bool {
        false
    }

    /// How values map to the physical cell.
    fn mapping(&self) -> MapKind {
        self.spec().mapping
    }

    /// Point functionals for interpolation, if the element has them.
    fn functionals(&self) -> Option<&LocalFunctionals>;
}

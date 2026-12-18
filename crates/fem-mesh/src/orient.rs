//! Edge flips and face permutation codes (D-024).

use fem_pxf::{ArrayRead, PxfArray};
use fem_shm::Allocator;

use crate::Result;
use crate::refcell::face_sides;

/// One entry per cell: which of its edges are reversed, and how each of
/// its faces is rotated or reflected. Element and formulation modules
/// receive these codes and never compute orientation themselves.
///
/// Both tables are sealed [`PxfArray`]s in fem-shm Segments (LLD:
/// `edge_flips (C,) u32`, `face_perms (C, faces) u8`), read through a
/// lease held for the value's lifetime, like [`crate::Csr`].
///
/// A polyhedron may have more than 32 edges (a Voronoi cell has about
/// 40), so meshes with Poly blocks also carry one flip byte per cell edge
/// in cell-edge order ([`Orientations::poly_edge_flips`]: offsets `(C+1)`
/// i64, flips u8; empty rows for fixed cells). [`Orientations::edge_flip`]
/// reads whichever applies.
#[derive(Debug)]
pub struct Orientations {
    edge_flips: PxfArray,
    face_perms: PxfArray,
    re: ArrayRead,
    rf: ArrayRead,
    faces_per_cell: usize,
    poly: Option<PolyFlips>,
}

#[derive(Debug)]
struct PolyFlips {
    offsets: PxfArray,
    flips: PxfArray,
    ro: ArrayRead,
    rf: ArrayRead,
}

impl PolyFlips {
    fn row(&self, cell: usize) -> &[u8] {
        let o = self.ro.as_slice::<i64>().expect("i64 array");
        let f = self.rf.as_slice::<u8>().expect("u8 array");
        &f[o[cell] as usize..o[cell + 1] as usize]
    }
}

impl PartialEq for Orientations {
    fn eq(&self, o: &Orientations) -> bool {
        let poly = |x: &Orientations| {
            x.poly.as_ref().map(|p| {
                (
                    p.ro.as_slice::<i64>().expect("i64").to_vec(),
                    p.rf.as_slice::<u8>().expect("u8").to_vec(),
                )
            })
        };
        self.all_edge_flips() == o.all_edge_flips()
            && self.all_face_perms() == o.all_face_perms()
            && self.faces_per_cell == o.faces_per_cell
            && poly(self) == poly(o)
    }
}

impl Orientations {
    pub(crate) fn new(
        alloc: &Allocator,
        shared: bool,
        edge_flips: &[u32],
        face_perms: &[u8],
        faces_per_cell: usize,
        poly: Option<(&[i64], &[u8])>,
    ) -> Result<Self> {
        let n = edge_flips.len();
        let poly = match poly {
            Some((off, fl)) => {
                let offsets = PxfArray::from_slice(alloc, shared, &[off.len()], None, off)?;
                let flips = PxfArray::from_slice(alloc, shared, &[fl.len()], None, fl)?;
                Some(PolyFlips {
                    ro: offsets.read()?,
                    rf: flips.read()?,
                    offsets,
                    flips,
                })
            }
            None => None,
        };
        let edge_flips = PxfArray::from_slice(alloc, shared, &[n], None, edge_flips)?;
        let face_perms =
            PxfArray::from_slice(alloc, shared, &[n, faces_per_cell], None, face_perms)?;
        Ok(Orientations {
            re: edge_flips.read()?,
            rf: face_perms.read()?,
            edge_flips,
            face_perms,
            faces_per_cell,
            poly,
        })
    }

    /// True when local edge `e` of the cell runs high-to-low in global
    /// vertex numbers, for any cell and any number of edges.
    pub fn edge_flip(&self, cell: usize, e: usize) -> bool {
        if let Some(p) = &self.poly {
            let row = p.row(cell);
            if !row.is_empty() {
                return row[e] != 0;
            }
        }
        e < 32 && (self.edge_flips(cell) >> e) & 1 == 1
    }

    /// The per-edge flips of polyhedra (offsets, flips), if the mesh has
    /// Poly blocks, to share with a module.
    pub fn poly_edge_flips(&self) -> Option<(&PxfArray, &PxfArray)> {
        self.poly.as_ref().map(|p| (&p.offsets, &p.flips))
    }

    /// The two arrays, to share with a module.
    pub fn arrays(&self) -> (&PxfArray, &PxfArray) {
        (&self.edge_flips, &self.face_perms)
    }

    /// Bit `i` set: local edge `i` of the cell runs high-to-low in global
    /// vertex numbers. Holds the first 32 edges only; use
    /// [`Orientations::edge_flip`] for polyhedra.
    pub fn edge_flips(&self, cell: usize) -> u32 {
        self.all_edge_flips()[cell]
    }

    /// Permutation code of local face `face` of the cell: `2 * r + s` (see
    /// [`crate::OrientRule::LowestVertex`]).
    pub fn face_perm(&self, cell: usize, face: usize) -> u8 {
        self.all_face_perms()[cell * self.faces_per_cell + face]
    }

    /// All edge flips, one per cell.
    pub fn all_edge_flips(&self) -> &[u32] {
        self.re.as_slice::<u32>().expect("u32 array")
    }

    /// All face codes, `faces_per_cell` per cell.
    pub fn all_face_perms(&self) -> &[u8] {
        self.rf.as_slice::<u8>().expect("u8 array")
    }

    /// Faces per cell in [`Orientations::all_face_perms`] (the largest in
    /// the mesh; smaller cells are padded with 0).
    pub fn faces_per_cell(&self) -> usize {
        self.faces_per_cell
    }

    /// Bytes held.
    pub fn nbytes(&self) -> usize {
        self.edge_flips.len() * 4
            + self.face_perms.len()
            + self
                .poly
                .as_ref()
                .map_or(0, |p| p.offsets.len() * 8 + p.flips.len())
    }
}

/// The code of one face from its global vertex numbers in the cell's local
/// order (4-vertex faces in tensor order).
pub fn face_code(global: &[i32]) -> u8 {
    let local: Vec<u8> = (0..global.len() as u8).collect();
    let ring: Vec<i32> = face_sides(&local)
        .iter()
        .map(|&(a, _)| global[a as usize])
        .collect();
    let n = ring.len();
    let r = (0..n)
        .min_by_key(|&i| ring[i])
        .expect("faces have vertices");
    let s = u8::from(ring[(r + 1) % n] > ring[(r + n - 1) % n]);
    (2 * r) as u8 + s
}

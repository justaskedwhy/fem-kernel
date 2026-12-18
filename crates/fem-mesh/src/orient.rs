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
#[derive(Debug)]
pub struct Orientations {
    edge_flips: PxfArray,
    face_perms: PxfArray,
    re: ArrayRead,
    rf: ArrayRead,
    faces_per_cell: usize,
}

impl PartialEq for Orientations {
    fn eq(&self, o: &Orientations) -> bool {
        self.all_edge_flips() == o.all_edge_flips()
            && self.all_face_perms() == o.all_face_perms()
            && self.faces_per_cell == o.faces_per_cell
    }
}

impl Orientations {
    pub(crate) fn new(
        alloc: &Allocator,
        shared: bool,
        edge_flips: &[u32],
        face_perms: &[u8],
        faces_per_cell: usize,
    ) -> Result<Self> {
        let n = edge_flips.len();
        let edge_flips = PxfArray::from_slice(alloc, shared, &[n], None, edge_flips)?;
        let face_perms =
            PxfArray::from_slice(alloc, shared, &[n, faces_per_cell], None, face_perms)?;
        Ok(Orientations {
            re: edge_flips.read()?,
            rf: face_perms.read()?,
            edge_flips,
            face_perms,
            faces_per_cell,
        })
    }

    /// The two arrays, to share with a module.
    pub fn arrays(&self) -> (&PxfArray, &PxfArray) {
        (&self.edge_flips, &self.face_perms)
    }

    /// Bit `i` set: local edge `i` of the cell runs high-to-low in global
    /// vertex numbers.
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
        self.edge_flips.len() * 4 + self.face_perms.len()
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

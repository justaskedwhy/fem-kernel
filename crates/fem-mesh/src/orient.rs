//! Edge flips and face permutation codes (D-024).

use crate::refcell::face_sides;

/// One entry per cell: which of its edges are reversed, and how each of
/// its faces is rotated or reflected. Element and formulation modules
/// receive these codes and never compute orientation themselves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Orientations {
    edge_flips: Vec<u32>,
    face_perms: Vec<u8>,
    faces_per_cell: usize,
}

impl Orientations {
    pub(crate) fn new(edge_flips: Vec<u32>, face_perms: Vec<u8>, faces_per_cell: usize) -> Self {
        Orientations {
            edge_flips,
            face_perms,
            faces_per_cell,
        }
    }

    /// Bit `i` set: local edge `i` of the cell runs high-to-low in global
    /// vertex numbers.
    pub fn edge_flips(&self, cell: usize) -> u32 {
        self.edge_flips[cell]
    }

    /// Permutation code of local face `face` of the cell: `2 * r + s` (see
    /// [`crate::OrientRule::LowestVertex`]).
    pub fn face_perm(&self, cell: usize, face: usize) -> u8 {
        self.face_perms[cell * self.faces_per_cell + face]
    }

    /// All edge flips, one per cell.
    pub fn all_edge_flips(&self) -> &[u32] {
        &self.edge_flips
    }

    /// All face codes, `faces_per_cell` per cell.
    pub fn all_face_perms(&self) -> &[u8] {
        &self.face_perms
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

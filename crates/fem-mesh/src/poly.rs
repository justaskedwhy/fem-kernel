//! Polyhedral cells (D-021): reading the face list and checking it.
//!
//! Validation (spec, D-021): every face is a simple polygon (no repeated
//! vertex, no two non-adjacent sides touching, not degenerate), the faces
//! of a cell close up (every side is shared by exactly two faces, run in
//! opposite directions, so the faces are consistently oriented), every
//! face vertex is a vertex of the cell and every cell vertex is on a face.
//! Orientation is outward: the volume from the divergence theorem must be
//! positive, otherwise the cell is reported as inverted.

use std::collections::HashMap;

use fem_pxf::PxfArray;
use smallvec::SmallVec;

use crate::mesh::{LocalList, PolyFaces};
use crate::{MeshError, Result};

fn bad(b: usize, c: usize, msg: impl std::fmt::Display) -> MeshError {
    MeshError::Check(format!("block {b} (polyhedron), cell {c}: {msg}"))
}

/// The ring of a stored local face (four-vertex faces are in tensor order).
pub(crate) fn ring(face: &[u8]) -> SmallVec<[u8; 8]> {
    if face.len() == 4 {
        SmallVec::from_slice(&[face[0], face[1], face[3], face[2]])
    } else {
        SmallVec::from_slice(face)
    }
}

/// Reads and checks the face list of a polyhedron block; builds every
/// cell's local faces and edges.
pub(crate) fn build_faces(
    b: usize,
    offsets: &PxfArray,
    conn: &PxfArray,
    cell_faces: PxfArray,
    face_offsets: PxfArray,
    faces: PxfArray,
) -> Result<PolyFaces> {
    let (ro, rc) = (offsets.read()?, conn.read()?);
    let (o, v) = (ro.as_slice::<i64>()?, rc.as_slice::<i32>()?);
    let (rcf, rfo, rfv) = (cell_faces.read()?, face_offsets.read()?, faces.read()?);
    let (cf, fo, fv) = (
        rcf.as_slice::<i64>()?,
        rfo.as_slice::<i64>()?,
        rfv.as_slice::<i32>()?,
    );
    let ncells = o.len().saturating_sub(1);
    let nfaces = fo.len().saturating_sub(1);
    if cf.len() != ncells + 1 {
        return Err(MeshError::Array(format!(
            "block {b}: cell_faces has {} entries for {ncells} cells",
            cf.len()
        )));
    }
    if cf.first() != Some(&0)
        || cf.last().copied() != Some(nfaces as i64)
        || cf.windows(2).any(|w| w[1] < w[0])
    {
        return Err(MeshError::Array(format!(
            "block {b}: cell_faces must rise from 0 to the number of faces ({nfaces})"
        )));
    }
    if o.windows(2).any(|w| w[1] < w[0]) || o.first() != Some(&0) {
        return Err(MeshError::Array(format!(
            "block {b}: offsets must rise from 0"
        )));
    }
    let mut local = Vec::with_capacity(ncells);
    for c in 0..ncells {
        let verts = &v[o[c] as usize..o[c + 1] as usize];
        if verts.len() < 4 {
            return Err(bad(b, c, format!("{} vertices (at least 4)", verts.len())));
        }
        if verts.len() > u8::MAX as usize {
            return Err(bad(b, c, format!("{} vertices (at most 255)", verts.len())));
        }
        let pos: HashMap<i32, u8> = verts
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, i as u8))
            .collect();
        let (f0, f1) = (cf[c] as usize, cf[c + 1] as usize);
        if f1 - f0 < 4 {
            return Err(bad(b, c, format!("{} faces (at least 4)", f1 - f0)));
        }
        let mut lfaces: Vec<LocalList> = Vec::with_capacity(f1 - f0);
        let mut rings: Vec<LocalList> = Vec::with_capacity(f1 - f0);
        let mut used = vec![false; verts.len()];
        for (k, f) in (f0..f1).enumerate() {
            let pts = &fv[fo[f] as usize..fo[f + 1] as usize];
            if pts.len() < 3 {
                return Err(bad(b, c, format!("face {k} has {} vertices", pts.len())));
            }
            let mut r: LocalList = SmallVec::new();
            for &p in pts {
                let Some(&l) = pos.get(&p) else {
                    return Err(bad(
                        b,
                        c,
                        format!("face {k} uses point {p}, which is not a vertex of the cell"),
                    ));
                };
                if r.contains(&l) {
                    return Err(bad(b, c, format!("face {k} repeats point {p}")));
                }
                used[l as usize] = true;
                r.push(l);
            }
            lfaces.push(ring(&r));
            rings.push(r);
        }
        if let Some(i) = used.iter().position(|u| !u) {
            return Err(bad(b, c, format!("vertex {} is on no face", verts[i])));
        }
        // Closed and consistently oriented: each directed side once, and
        // its reverse once.
        let mut sides: HashMap<(u8, u8), usize> = HashMap::new();
        for (k, r) in rings.iter().enumerate() {
            for i in 0..r.len() {
                let s = (r[i], r[(i + 1) % r.len()]);
                if sides.insert(s, k).is_some() {
                    return Err(bad(
                        b,
                        c,
                        format!(
                            "side {}-{} runs the same way in two faces (faces are not consistently oriented)",
                            verts[s.0 as usize], verts[s.1 as usize]
                        ),
                    ));
                }
            }
        }
        let mut edges: Vec<LocalList> = Vec::new();
        for r in &rings {
            for i in 0..r.len() {
                let (a, z) = (r[i], r[(i + 1) % r.len()]);
                if !sides.contains_key(&(z, a)) {
                    return Err(bad(
                        b,
                        c,
                        format!(
                            "side {}-{} is on one face only (the faces do not close)",
                            verts[a as usize], verts[z as usize]
                        ),
                    ));
                }
                if !edges
                    .iter()
                    .any(|e| (e[0] == a && e[1] == z) || (e[0] == z && e[1] == a))
                {
                    edges.push(SmallVec::from_slice(&[a, z]));
                }
            }
        }
        local.push((lfaces, edges));
    }
    Ok(PolyFaces {
        cell_faces,
        face_offsets,
        faces,
        local,
    })
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn centroid(p: impl Iterator<Item = [f64; 3]>) -> [f64; 3] {
    let (mut s, mut n) = ([0.0; 3], 0.0);
    for q in p {
        for k in 0..3 {
            s[k] += q[k];
        }
        n += 1.0;
    }
    s.map(|x| x / n)
}

/// The signed volume by the divergence theorem, each face split into a
/// fan around its centroid: positive when the faces point outward.
pub(crate) fn volume(p: &[[f64; 3]], faces: &[LocalList]) -> f64 {
    let cc = centroid(p.iter().copied());
    let mut vol = 0.0;
    for f in faces {
        let r = ring(f);
        let pts: Vec<[f64; 3]> = r.iter().map(|&l| p[l as usize]).collect();
        let m = centroid(pts.iter().copied());
        for i in 0..pts.len() {
            let (a, z) = (pts[i], pts[(i + 1) % pts.len()]);
            vol += dot(sub(m, cc), cross(sub(a, cc), sub(z, cc))) / 6.0;
        }
    }
    vol
}

/// True when the face (points in ring order) is a simple, non-degenerate
/// polygon: projected onto its own plane (Newell normal), no two sides
/// that do not share a vertex touch.
pub(crate) fn face_is_simple(pts: &[[f64; 3]]) -> bool {
    let n = pts.len();
    let mut nrm = [0.0; 3];
    for i in 0..n {
        let (a, z) = (pts[i], pts[(i + 1) % n]);
        nrm[0] += (a[1] - z[1]) * (a[2] + z[2]);
        nrm[1] += (a[2] - z[2]) * (a[0] + z[0]);
        nrm[2] += (a[0] - z[0]) * (a[1] + z[1]);
    }
    let len = dot(nrm, nrm).sqrt();
    let scale = pts
        .iter()
        .map(|q| dot(sub(*q, pts[0]), sub(*q, pts[0])))
        .fold(0.0, f64::max);
    if len <= 1e-12 * scale || scale == 0.0 {
        return false;
    }
    // A basis of the plane.
    let w = nrm.map(|x| x / len);
    let u0 = if w[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = {
        let c = cross(w, u0);
        let l = dot(c, c).sqrt();
        c.map(|x| x / l)
    };
    let v = cross(w, u);
    let q: Vec<[f64; 2]> = pts
        .iter()
        .map(|x| {
            let d = sub(*x, pts[0]);
            [dot(d, u), dot(d, v)]
        })
        .collect();
    let orient = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let tol = 1e-12 * scale;
    let on = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        c[0] >= a[0].min(b[0]) - tol
            && c[0] <= a[0].max(b[0]) + tol
            && c[1] >= a[1].min(b[1]) - tol
            && c[1] <= a[1].max(b[1]) + tol
    };
    let touch = |a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]| {
        let (o1, o2) = (orient(a, b, c), orient(a, b, d));
        let (o3, o4) = (orient(c, d, a), orient(c, d, b));
        if ((o1 > tol && o2 < -tol) || (o1 < -tol && o2 > tol))
            && ((o3 > tol && o4 < -tol) || (o3 < -tol && o4 > tol))
        {
            return true;
        }
        (o1.abs() <= tol && on(a, b, c))
            || (o2.abs() <= tol && on(a, b, d))
            || (o3.abs() <= tol && on(c, d, a))
            || (o4.abs() <= tol && on(c, d, b))
    };
    for i in 0..n {
        for j in i + 1..n {
            // Adjacent sides share a vertex: skip.
            if j == i + 1 || (i == 0 && j == n - 1) {
                continue;
            }
            if touch(q[i], q[(i + 1) % n], q[j], q[(j + 1) % n]) {
                return false;
            }
        }
    }
    true
}

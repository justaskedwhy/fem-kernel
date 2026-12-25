//! `fem-fixtures`: the inputs that tests share (D-116). One versioned pack
//! of meshes, weak forms, manufactured solutions, linear systems,
//! eigenproblems and time systems, each with its known answer. The
//! conformance suites (fem-conform), the test helpers of the SDKs and the
//! standard examples use the same ones.
//!
//! The data sits in `data/`: meshes in the bin format of fem-pxf, the rest
//! as TOML and JSON. `tools/fixtures` writes the generated files anew; a test
//! compares them with the sources.
//!
//! ```
//! # use std::sync::Arc;
//! let alloc = fem_shm::Allocator::new(Arc::new(fem_shm::NoopHook));
//! let info = fem_fixtures::mesh("cube_tet").unwrap();
//! let mesh = info.object(&alloc).unwrap();
//! assert_eq!(mesh.meta()["dim"], 3);
//! ```

#![forbid(unsafe_code)]

// tools/fixtures/tables.rs is also a part of the tests.
#[cfg(test)]
extern crate self as fem_fixtures;

pub mod build;
mod problems;
pub mod systems;

pub use problems::{Coefficient, Form, Solution, form, forms, solution, solutions};

use build::Raw;
use fem_pxf::{PxfObject, Result, bin};
use fem_shm::Allocator;

/// Version of the pack (semver): the conformance reports record it.
pub const VERSION: &str = "1.0.0";

/// One mesh of the pack.
#[derive(Copy, Clone, Debug)]
pub struct MeshInfo {
    /// Its name, e.g. `square_tri`.
    pub name: &'static str,
    /// What it is.
    pub about: &'static str,
    /// Its cell types, without node counts.
    pub cells: &'static [&'static str],
    /// Dimension of the cells.
    pub dim: u8,
    /// Dimension of the space.
    pub gdim: u8,
    /// Order of the geometry.
    pub order: u8,
    /// Length, area or volume of the domain it stands for.
    pub measure: f64,
    /// How far the cells may be from that, relative to it.
    pub measure_rtol: f64,
    /// It has hanging nodes.
    pub hanging: bool,
    data: &'static [u8],
}

macro_rules! mesh {
    ($name:literal, $about:literal, $cells:expr, $dims:expr, $order:literal, $measure:expr, $rtol:expr, $hanging:literal) => {
        MeshInfo {
            name: $name,
            about: $about,
            cells: &$cells,
            dim: $dims.0,
            gdim: $dims.1,
            order: $order,
            measure: $measure,
            measure_rtol: $rtol,
            hanging: $hanging,
            data: include_bytes!(concat!("../data/meshes/", $name, ".pxfb")),
        }
    };
}

/// Every mesh of the pack.
pub const MESHES: [MeshInfo; 12] = [
    mesh!(
        "square_tri",
        "unit square, triangles, inner points moved",
        ["tri"],
        (2, 2),
        1,
        1.0,
        1e-12,
        false
    ),
    mesh!(
        "square_quad",
        "unit square, quads, inner points moved",
        ["quad"],
        (2, 2),
        1,
        1.0,
        1e-12,
        false
    ),
    mesh!(
        "cube_tet",
        "unit cube, tetrahedra, inner points moved",
        ["tet"],
        (3, 3),
        1,
        1.0,
        1e-12,
        false
    ),
    mesh!(
        "cube_hex",
        "unit cube, hexes, inner points moved",
        ["hex"],
        (3, 3),
        1,
        1.0,
        1e-12,
        false
    ),
    mesh!(
        "cube_wedge",
        "unit cube, wedges",
        ["wedge"],
        (3, 3),
        1,
        1.0,
        1e-12,
        false
    ),
    mesh!(
        "cube_pyramid",
        "unit cube, pyramids",
        ["pyramid"],
        (3, 3),
        1,
        1.0,
        1e-12,
        false
    ),
    mesh!(
        "cube_mixed",
        "unit cube, hexes below and tetrahedra above, with pyramids between them",
        ["hex", "pyramid", "tet"],
        (3, 3),
        1,
        1.0,
        1e-12,
        false
    ),
    mesh!(
        "square_hanging",
        "unit square, quads, one of four refined: two hanging nodes",
        ["quad"],
        (2, 2),
        1,
        1.0,
        1e-12,
        true
    ),
    mesh!(
        "annulus_p2",
        "quarter of the ring between radii 1 and 2, six-node triangles",
        ["tri"],
        (2, 2),
        2,
        2.356_194_490_192_345,
        2e-4,
        false
    ),
    mesh!(
        "shell_quad",
        "quarter of a cylinder in space, flat quads",
        ["quad"],
        (2, 3),
        1,
        std::f64::consts::FRAC_PI_2,
        2e-2,
        false
    ),
    mesh!(
        "square_polygon",
        "unit square as a brick wall of polygons",
        ["polygon"],
        (2, 2),
        1,
        1.0,
        1e-12,
        false
    ),
    mesh!(
        "wire_line",
        "one turn of a helix in space, lines",
        ["line"],
        (1, 3),
        1,
        6.362_265_131_567_328,
        1e-2,
        false
    ),
];

/// The mesh called `name`.
pub fn mesh(name: &str) -> Option<&'static MeshInfo> {
    MESHES.iter().find(|m| m.name == name)
}

impl MeshInfo {
    /// The mesh as an object.
    pub fn object(&self, alloc: &Allocator) -> Result<PxfObject> {
        bin::read(self.name, self.data, alloc)
    }

    /// The mesh in plain numbers.
    pub fn raw(&self, alloc: &Allocator) -> Result<Raw> {
        Raw::from_object(&self.object(alloc)?)
    }

    /// The mesh with its cells turned the `k`-th way (D-024); see
    /// [`Raw::oriented`].
    pub fn oriented(&self, k: usize, alloc: &Allocator) -> Result<PxfObject> {
        self.raw(alloc)?.oriented(k).object(alloc)
    }

    /// The bytes of its file.
    pub fn file(&self) -> &'static [u8] {
        self.data
    }
}

/// The mesh of the pack called `name`, built from scratch.
pub fn generate(name: &str) -> Option<Raw> {
    Some(match name {
        "square_tri" => build::square("tri", 3, true),
        "square_quad" => build::square("quad", 3, true),
        "cube_tet" => build::cube("tet", 2, true),
        "cube_hex" => build::cube("hex", 2, true),
        "cube_wedge" => build::cube("wedge", 2, false),
        "cube_pyramid" => build::cube("pyramid", 1, false),
        "cube_mixed" => build::cube("mixed", 2, false),
        "square_hanging" => build::hanging(),
        "annulus_p2" => build::annulus(2),
        "shell_quad" => build::shell(4),
        "square_polygon" => build::bricks(3),
        "wire_line" => build::wire(16),
        _ => return None,
    })
}

#[cfg(test)]
mod tests;

//! Shapes of values: scalar, vector, matrix (row-major).

use std::fmt;

/// The shape of a value at one point.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    /// One number.
    Scalar,
    /// A vector of n components.
    Vector(u32),
    /// An r x c matrix, stored row-major.
    Matrix(u32, u32),
}

impl Shape {
    /// Numbers in one value.
    pub fn size(self) -> usize {
        match self {
            Shape::Scalar => 1,
            Shape::Vector(n) => n as usize,
            Shape::Matrix(r, c) => r as usize * c as usize,
        }
    }

    /// The shape of a field with `ncomp` components (1 = scalar).
    pub fn of_components(ncomp: usize) -> Shape {
        if ncomp <= 1 {
            Shape::Scalar
        } else {
            Shape::Vector(ncomp as u32)
        }
    }

    /// Components of a field of this shape.
    pub fn components(self) -> usize {
        self.size()
    }

    /// Text used in JSON and messages: `scalar`, `vector(3)`, `matrix(3,3)`.
    pub fn text(self) -> String {
        match self {
            Shape::Scalar => "scalar".into(),
            Shape::Vector(n) => format!("vector({n})"),
            Shape::Matrix(r, c) => format!("matrix({r},{c})"),
        }
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text())
    }
}

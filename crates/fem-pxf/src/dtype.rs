//! Element types of PXF arrays.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Element types allowed in PXF arrays. Little-endian, row-major (C order)
/// always. `C64`/`C128` appear only in eigen results (D-118).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    /// 64-bit float.
    F64,
    /// 32-bit float.
    F32,
    /// 64-bit signed integer: offsets and counts (D-076).
    I64,
    /// 32-bit signed integer: local indices (D-076).
    I32,
    /// 32-bit unsigned integer: bit masks (edge flips).
    U32,
    /// Bytes and small codes.
    U8,
    /// Complex of two f32.
    C64,
    /// Complex of two f64.
    C128,
}

impl DType {
    /// Every dtype, for tests and parsers.
    pub const ALL: [DType; 8] = [
        DType::F64,
        DType::F32,
        DType::I64,
        DType::I32,
        DType::U32,
        DType::U8,
        DType::C64,
        DType::C128,
    ];

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            DType::U8 => 1,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F64 | DType::I64 | DType::C64 => 8,
            DType::C128 => 16,
        }
    }

    /// The name used in headers: `"f64"`, `"i32"`, ...
    pub fn name(self) -> &'static str {
        match self {
            DType::F64 => "f64",
            DType::F32 => "f32",
            DType::I64 => "i64",
            DType::I32 => "i32",
            DType::U32 => "u32",
            DType::U8 => "u8",
            DType::C64 => "c64",
            DType::C128 => "c128",
        }
    }

    /// Parses a header name. Accepts the spec's long names
    /// `complex64`/`complex128` too.
    pub fn parse(s: &str) -> Option<DType> {
        Some(match s {
            "f64" | "float64" => DType::F64,
            "f32" | "float32" => DType::F32,
            "i64" | "int64" => DType::I64,
            "i32" | "int32" => DType::I32,
            "u32" | "uint32" => DType::U32,
            "u8" | "uint8" => DType::U8,
            "c64" | "complex64" => DType::C64,
            "c128" | "complex128" => DType::C128,
            _ => return None,
        })
    }

    /// True for the two index types.
    pub fn is_index(self) -> bool {
        matches!(self, DType::I32 | DType::I64)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Rust element types that can be viewed in a PXF array.
pub trait Element: bytemuck::Pod + Send + Sync + 'static {
    /// The dtype it corresponds to.
    const DTYPE: DType;
}

macro_rules! element {
    ($t:ty, $d:ident) => {
        impl Element for $t {
            const DTYPE: DType = DType::$d;
        }
    };
}
element!(f64, F64);
element!(f32, F32);
element!(i64, I64);
element!(i32, I32);
element!(u32, U32);
element!(u8, U8);
// Complex numbers as Cartesian (re, im) pairs: same bytes as complex (D-118).
element!([f32; 2], C64);
element!([f64; 2], C128);

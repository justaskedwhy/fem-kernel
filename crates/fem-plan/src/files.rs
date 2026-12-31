//! Values from files, `{ file, dataset, units }` (D-036, D-104): an object
//! of a PXF or HDF5 file, e.g. an output of an earlier run, or a plain
//! HDF5 dataset. One row belongs to one node, cell or dof. Planning reads
//! what the file says about them; the run reads the numbers (D-134).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use fem_form::Shape;
use fem_pxf::{ArrayMeta, DType, Header, bin, hdf5};
use fem_units::{Scale, Unit};

/// What a row of the values belongs to.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Place {
    /// A dof of a field's space (`Solution/1.0`, `Vector/1.0`; flat, one
    /// number after the other).
    Dofs,
    /// A mesh node.
    Nodes,
    /// A cell.
    Cells,
    /// A quadrature point of a qp_state field.
    Points,
    /// The file does not say; the number of rows does.
    ByCount,
}

/// Where in the file the numbers are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// The array `values` of the object in a PXF binary file.
    Bin,
    /// A dataset of an HDF5 file.
    Dataset(String),
}

/// The values of one file: everything but the numbers.
#[derive(Clone, Debug)]
pub struct FileValues {
    /// File and dataset, for messages.
    pub label: String,
    /// The file.
    pub path: PathBuf,
    /// Where in it.
    pub source: Source,
    /// What the rows belong to.
    pub place: Place,
    /// Numbers in a row; not known for [`Place::Dofs`].
    pub shape: Shape,
    /// Numbers in all rows.
    pub len: usize,
    /// Their unit.
    pub unit: Unit,
    /// What the numbers in the file are multiplied by to be in `unit`
    /// (D-160).
    pub scale: Scale,
}

impl FileValues {
    /// Rows, when each has the entries of `shape`.
    pub fn rows(&self) -> usize {
        self.len / self.shape.size().max(1)
    }
}

/// Where relative paths start.
#[derive(Clone, Debug)]
pub struct FileSource {
    /// The problem file's folder.
    pub dir: PathBuf,
}

const HDF5: [u8; 8] = *b"\x89HDF\r\n\x1a\n";

impl FileSource {
    /// Reads the header of a file; `units` and `location` are those the
    /// problem gives.
    pub fn read(
        &self,
        file: &str,
        dataset: Option<&str>,
        units: Option<Unit>,
        location: Option<String>,
    ) -> Result<FileValues, String> {
        let asked = location.as_deref().map(|l| match l {
            "node" => Place::Nodes,
            "cell" => Place::Cells,
            _ => Place::Dofs,
        });
        let path = self.dir.join(file);
        let mut label = file.to_string();
        if let Some(d) = dataset {
            label = format!("{file}#{d}");
        }
        let head = std::fs::File::open(&path).and_then(|mut f| {
            let mut head = Vec::new();
            std::io::Read::read_to_end(&mut std::io::Read::take(&mut f, 8), &mut head)?;
            Ok(head)
        });
        let head = head.map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let e = |e: fem_pxf::PxfError| format!("{label}: {e}");
        let place_of = |h: &Header| place(h).map_err(|m| format!("{label}: {m}"));
        let values_of = |mut a: BTreeMap<String, ArrayMeta>| {
            let none = || format!("{label}: the object has no array values");
            a.remove("values").ok_or_else(none)
        };
        let (place, source, meta) = if head == HDF5 {
            match object_name(&path, dataset).map_err(e)? {
                Some(n) => {
                    let (h, a) = hdf5::head(&path, Some(&n)).map_err(e)?;
                    let at = Source::Dataset(format!("objects/{n}/values"));
                    (place_of(&h)?, at, values_of(a)?)
                }
                None => {
                    let Some(d) = dataset else {
                        return Err(format!(
                            "{label}: dataset = \"...\" must say which one to read"
                        ));
                    };
                    let a = hdf5::head_dataset(&path, d).map_err(e)?;
                    (Place::ByCount, Source::Dataset(d.into()), a)
                }
            }
        } else {
            let (h, a) = bin::head(&path).map_err(e)?;
            (place_of(&h)?, Source::Bin, values_of(a)?)
        };
        let place = match (place, asked) {
            (p, None) => p,
            (Place::ByCount, Some(a)) => a,
            (p, Some(a)) if p == a => p,
            _ => {
                return Err(format!(
                    "{label} says itself what its rows belong to, and it is not location = {:?}; leave location out",
                    location.unwrap_or_default()
                ));
            }
        };
        let (len, unit) = (meta.len(), meta.unit);
        let unit = match (unit, units) {
            (Some(a), Some(b)) if a != b => {
                return Err(format!(
                    "{label} is in {}, the problem says {}; leave units out to take that of the file",
                    a.canonical(),
                    b.canonical()
                ));
            }
            (a, b) => a.or(b).unwrap_or(Unit::ONE),
        };
        if len == 0 || matches!(meta.dtype, DType::C64 | DType::C128) {
            return Err(format!("{label} must hold real numbers"));
        }
        let side = |n: usize| {
            u32::try_from(n).map_err(|_| format!("{label}: {n} columns; at most {}", u32::MAX))
        };
        let shape = match (&meta.shape[..], place) {
            (_, Place::Dofs) | ([_], _) => Shape::Scalar,
            (&[_, c], _) => {
                side(c)?;
                Shape::of_components(c)
            }
            (&[_, r, c], _) => Shape::Matrix(side(r)?, side(c)?),
            _ => {
                return Err(format!(
                    "{label} has shape {:?}; a row is a number, a vector or a matrix",
                    meta.shape
                ));
            }
        };
        Ok(FileValues {
            label,
            path,
            source,
            place,
            shape,
            len,
            unit,
            scale: Scale::ONE,
        })
    }
}

/// The PXF object `dataset` names, `/objects/T` or `T`, or the only one of
/// the file.
fn object_name(path: &Path, dataset: Option<&str>) -> fem_pxf::Result<Option<String>> {
    let names = hdf5::names(path).unwrap_or_default();
    Ok(match dataset {
        None if names.len() == 1 => names.into_iter().next(),
        None => None,
        Some(d) => {
            let d = d.trim_start_matches('/');
            let d = d.strip_prefix("objects/").unwrap_or(d);
            names.into_iter().find(|n| n == d)
        }
    })
}

/// What the rows of an object's `values` belong to.
fn place(h: &Header) -> Result<Place, String> {
    Ok(match h.object_type.as_str() {
        "Solution" | "Vector" => Place::Dofs,
        "Field" => match h.meta["location"].as_str() {
            Some("node") => Place::Nodes,
            Some("cell") => Place::Cells,
            Some("dof") => Place::Dofs,
            _ => Place::Points,
        },
        "Array" => Place::ByCount,
        other => return Err(format!("a {other} has no values to use here")),
    })
}

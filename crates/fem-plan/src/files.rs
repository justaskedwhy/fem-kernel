//! Values from files, `{ file, dataset, units }` (D-036, D-104): an object
//! of a PXF or HDF5 file, e.g. an output of an earlier run, or a plain
//! HDF5 dataset. One row belongs to one node, cell or dof.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fem_form::Shape;
use fem_pxf::{PxfObject, bin, hdf5};
use fem_shm::Allocator;
use fem_units::Unit;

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

/// The values of one file.
#[derive(Clone, Debug)]
pub struct FileValues {
    /// File and dataset, for messages.
    pub label: String,
    /// What the rows belong to.
    pub place: Place,
    /// Numbers in a row; not known for [`Place::Dofs`].
    pub shape: Shape,
    /// The rows, one after the other.
    pub values: Arc<Vec<f64>>,
    /// Their unit.
    pub unit: Unit,
}

impl FileValues {
    /// Rows, when each has the entries of `shape`.
    pub fn rows(&self) -> usize {
        self.values.len() / self.shape.size().max(1)
    }
}

/// Where relative paths start, and memory for objects.
#[derive(Clone, Debug)]
pub struct FileSource {
    /// The problem file's folder.
    pub dir: PathBuf,
    /// For the objects.
    pub alloc: Arc<Allocator>,
}

const HDF5: [u8; 8] = *b"\x89HDF\r\n\x1a\n";

impl FileSource {
    /// Reads a file; `units` are those the problem gives.
    pub fn read(
        &self,
        file: &str,
        dataset: Option<&str>,
        units: Option<Unit>,
    ) -> Result<FileValues, String> {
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
        let (place, shape, values, unit) = if head == HDF5 {
            match object_name(&path, dataset).map_err(e)? {
                Some(n) => {
                    let o = hdf5::read_named(&path, Some(&n), &self.alloc).map_err(e)?;
                    object(&o).map_err(|m| format!("{label}: {m}"))?
                }
                None => {
                    let Some(d) = dataset else {
                        return Err(format!(
                            "{label}: dataset = \"...\" must say which one to read"
                        ));
                    };
                    let (shape, v, unit) = hdf5::read_dataset(&path, d).map_err(e)?;
                    (Place::ByCount, shape, v, unit)
                }
            }
        } else {
            let o = bin::map(&path, &self.alloc).map_err(e)?;
            object(&o).map_err(|m| format!("{label}: {m}"))?
        };
        let unit = match (unit, units) {
            (Some(a), Some(b)) if a != b => {
                return Err(format!(
                    "{label} is in {}, the problem says {} (the kernel converts no values, D-015)",
                    a.canonical(),
                    b.canonical()
                ));
            }
            (a, b) => a.or(b).unwrap_or(Unit::ONE),
        };
        if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
            return Err(format!("{label} must hold numbers, all of them finite"));
        }
        let side =
            |n: usize| u8::try_from(n).map_err(|_| format!("{label}: {n} columns; at most 255"));
        let shape = match (&shape[..], place) {
            (_, Place::Dofs) | ([_], _) => Shape::Scalar,
            (&[_, c], _) => {
                side(c)?;
                Shape::of_components(c)
            }
            (&[_, r, c], _) => Shape::Matrix(side(r)?, side(c)?),
            _ => {
                return Err(format!(
                    "{label} has shape {shape:?}; a row is a number, a vector or a matrix"
                ));
            }
        };
        Ok(FileValues {
            label,
            place,
            shape,
            values: Arc::new(values),
            unit,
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

type Read = (Place, Vec<usize>, Vec<f64>, Option<Unit>);

fn object(o: &PxfObject) -> Result<Read, String> {
    let place = match o.object_type() {
        "Solution" | "Vector" => Place::Dofs,
        "Field" => match o.meta()["location"].as_str() {
            Some("node") => Place::Nodes,
            Some("cell") => Place::Cells,
            Some("dof") => Place::Dofs,
            _ => Place::Points,
        },
        "Array" => Place::ByCount,
        other => return Err(format!("a {other} has no values to use here")),
    };
    let a = o.array("values").map_err(|e| e.to_string())?;
    let v = a.to_vec::<f64>().map_err(|e| e.to_string())?;
    Ok((place, a.shape().to_vec(), v, a.unit()))
}

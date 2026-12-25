//! `fem view --warp`: a deformed shape in ParaView, set up by a script that
//! ParaView runs when it starts.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use fem_ids::codes;
use fem_schema::{ErrorObject, suggest};

use crate::tools::Res;

/// The script's name in the run folder.
const SCRIPT: &str = "warp.py";

/// The fields at the nodes of a VTKHDF file, with their numbers of
/// components.
fn node_fields(file: &Path) -> Res<BTreeMap<String, usize>> {
    let bad = |e: hdf5::Error| {
        let m = format!("{}: {e}", file.display());
        ErrorObject::new(codes::PXF_IO, m)
    };
    let data = hdf5::File::open(file)
        .and_then(|f| f.group("VTKHDF/PointData"))
        .map_err(bad)?;
    let all = data.member_names().map_err(bad)?.into_iter().map(|n| {
        let shape = data.dataset(&n).map(|d| d.shape()).unwrap_or_default();
        (n, shape.get(1).copied().unwrap_or(1))
    });
    Ok(all.collect())
}

/// Writes the script that opens `files` with the shape moved by `scale`
/// times the vector field `field`; gives its path.
pub fn warp_script(run: &Path, files: &[PathBuf], field: &str, scale: f64) -> Res<PathBuf> {
    let Some(first) = files.first() else {
        let m = format!("{}: nothing to show", run.display());
        return Err(ErrorObject::new(codes::PLAN_PROBLEM, m));
    };
    let fields = node_fields(first)?;
    let vectors: Vec<String> = fields
        .iter()
        .filter(|(_, n)| **n == 3)
        .map(|(k, _)| k.clone())
        .collect();
    if !vectors.iter().any(|v| v == field) {
        let what = match fields.contains_key(field) {
            true => "is not a vector",
            false => "is not in the output of this run",
        };
        let e = ErrorObject::new(
            codes::PLAN_PROBLEM,
            format!("--warp {field}: {field} {what}"),
        );
        let hint = match (vectors.as_slice(), suggest(field, &vectors)) {
            ([], _) => {
                "a shape is moved by a vector field, such as a displacement; this run has none"
                    .into()
            }
            (_, Some(s)) => format!("did you mean {s}?"),
            (l, None) => format!("its vector fields: {}", l.join(", ")),
        };
        return Err(e.with_hint(hint));
    }
    let full = |p: &PathBuf| std::path::absolute(p).unwrap_or_else(|_| p.clone());
    // JSON texts are texts of Python too.
    let list: Vec<String> = files
        .iter()
        .map(|p| serde_json::Value::from(full(p).display().to_string()).to_string())
        .collect();
    let field = serde_json::Value::from(field);
    let text = format!(
        "\
# Written by `fem view --warp`: the shape of the body, moved by a field.
from paraview.simple import *

files = [
    {},
]
view = GetActiveViewOrCreate(\"RenderView\")
result = OpenDataFile(files)
before = Show(result, view)
before.SetRepresentationType(\"Outline\")
warp = WarpByVector(registrationName=\"Deformed\", Input=result)
warp.Vectors = [\"POINTS\", {field}]
warp.ScaleFactor = {scale:?}
shape = Show(warp, view)
ColorBy(shape, (\"POINTS\", {field}, \"Magnitude\"))
shape.RescaleTransferFunctionToDataRange(True)
shape.SetScalarBarVisibility(view, True)
SetActiveSource(warp)
view.ResetCamera()
Render(view)
",
        list.join(",\n    ")
    );
    let path = full(&run.join(SCRIPT));
    std::fs::write(&path, text)
        .map_err(|e| ErrorObject::new(codes::PXF_IO, format!("{}: {e}", path.display())))?;
    Ok(path)
}

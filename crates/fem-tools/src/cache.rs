//! `fem cache clear`: the artifact cache of a project (D-039) grows until
//! someone empties it; everything in it is made again when it is missing.

use std::path::{Path, PathBuf};

use fem_ids::codes;
use fem_schema::ErrorObject;

use crate::tools::Res;

/// What [`cache_clear`] took away.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cleared {
    /// The cache.
    pub dir: PathBuf,
    /// Files in it.
    pub files: u64,
    /// Their size.
    pub bytes: u64,
}

/// Empties `<project>/.fem/cache`.
pub fn cache_clear(project: &Path) -> Res<Cleared> {
    let dir = project.join(".fem").join("cache");
    let io = |p: &Path, e: std::io::Error| {
        ErrorObject::new(codes::STORE_SPILL_IO, format!("{}: {e}", p.display()))
    };
    let mut out = Cleared {
        dir: dir.clone(),
        files: 0,
        bytes: 0,
    };
    let list = match std::fs::read_dir(&dir) {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(io(&dir, e)),
    };
    // Only what the kernel puts there: files.
    for e in list {
        let e = e.map_err(|e| io(&dir, e))?;
        let meta = e.metadata().map_err(|x| io(&e.path(), x))?;
        if meta.is_file() {
            std::fs::remove_file(e.path()).map_err(|x| io(&e.path(), x))?;
            out.files += 1;
            out.bytes += meta.len();
        }
    }
    Ok(out)
}

//! The kernel-internal bin format (D-057): spill, cache and checkpoints.
//!
//! ```text
//! offset 0   magic "PXFB", format version u32, flags u32
//!            header_len u64, then the header as JSON (refs are "bin://<file offset>")
//!            padding to 64 bytes
//!            array 0 bytes, padding to 64, array 1 bytes, ...
//! end        BLAKE3 hash of everything above (32 bytes)
//! ```
//!
//! Arrays sit at 64-byte offsets, so [`map`] maps the file and hands the
//! arrays out in place, without reading them into new memory.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;

use fem_shm::{ALIGN, Allocator};

use crate::object::{ArrayPath, PxfArray};
use crate::{ArrayMeta, Header, PxfError, PxfObject, Result};

/// The four bytes every bin file starts with.
pub const MAGIC: &[u8; 4] = b"PXFB";
/// The bin format version this kernel writes and reads.
pub const FORMAT_VERSION: u32 = 1;
const PREAMBLE: usize = 4 + 4 + 4 + 8;
const TRAILER: usize = 32;

fn align(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

/// Computes the header and the file offset of every array.
fn layout(obj: &PxfObject) -> (Vec<u8>, BTreeMap<String, usize>) {
    let mut guess = 0usize;
    loop {
        let mut offsets = BTreeMap::new();
        let mut at = align(PREAMBLE + guess);
        for (p, a) in obj.arrays() {
            offsets.insert(p.to_string(), at);
            at += align(a.meta().nbytes());
        }
        let header = super::write_header(obj, |p| format!("bin://{}", offsets[p]));
        let text = serde_json::to_vec(&crate::hash::canonical(&header)).expect("serializes");
        if align(PREAMBLE + text.len()) == align(PREAMBLE + guess) {
            return (text, offsets);
        }
        guess = text.len();
    }
}

/// Writes an object as a bin file. The file appears whole or not at all:
/// it is written next to `path` and renamed into place.
pub fn write(obj: &PxfObject, path: &Path) -> Result<()> {
    let (header, offsets) = layout(obj);
    let tmp = path.with_extension("pxfb.tmp");
    let io = |e| PxfError::io(path, e);
    let file = std::fs::File::create(&tmp).map_err(io)?;
    let mut w = HashingWriter {
        inner: std::io::BufWriter::new(file),
        hasher: blake3::Hasher::new(),
        written: 0,
    };
    w.write_all(MAGIC).map_err(io)?;
    w.write_all(&FORMAT_VERSION.to_le_bytes()).map_err(io)?;
    w.write_all(&0u32.to_le_bytes()).map_err(io)?;
    w.write_all(&(header.len() as u64).to_le_bytes())
        .map_err(io)?;
    w.write_all(&header).map_err(io)?;
    for (p, a) in obj.arrays() {
        w.pad_to(offsets[p.as_str()]).map_err(io)?;
        let r = a.read()?;
        w.write_all(r.bytes()).map_err(io)?;
    }
    let hash = w.hasher.finalize();
    let mut inner = w.inner;
    inner.write_all(hash.as_bytes()).map_err(io)?;
    let file = inner.into_inner().map_err(|e| io(e.into_error()))?;
    file.sync_all().map_err(io)?;
    drop(file);
    std::fs::rename(&tmp, path).map_err(io)?;
    Ok(())
}

struct HashingWriter<W: Write> {
    inner: W,
    hasher: blake3::Hasher,
    written: usize,
}

impl<W: Write> HashingWriter<W> {
    fn pad_to(&mut self, at: usize) -> std::io::Result<()> {
        const ZEROS: [u8; ALIGN] = [0; ALIGN];
        while self.written < at {
            let n = (at - self.written).min(ALIGN);
            self.write_all(&ZEROS[..n])?;
        }
        Ok(())
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.written += n;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// The header and the arrays of a bin file, without their values. Only the
/// header is read, so damage to the values shows in [`map`].
pub fn head(path: &Path) -> Result<(Header, BTreeMap<String, ArrayMeta>)> {
    let corrupt = |m: String| PxfError::BinCorrupt {
        path: path.display().to_string(),
        message: m,
    };
    let io = |e| PxfError::io(path, e);
    let mut file = std::fs::File::open(path).map_err(io)?;
    let len = file.metadata().map_err(io)?.len();
    let mut start = [0; PREAMBLE];
    if len < (PREAMBLE + TRAILER) as u64 {
        return Err(corrupt("file is too short".into()));
    }
    file.read_exact(&mut start).map_err(io)?;
    let hlen = header_len(&start, len as usize - TRAILER).map_err(corrupt)?;
    let mut text = vec![0; hlen];
    file.read_exact(&mut text).map_err(io)?;
    let header =
        serde_json::from_slice(&text).map_err(|e| corrupt(format!("header is not JSON: {e}")))?;
    let (h, entries) = super::read_header(&header)?;
    Ok((h, entries.into_iter().map(|e| (e.path, e.meta)).collect()))
}

/// Checks the first bytes; gives the length of the header, which must end
/// before `body`.
fn header_len(start: &[u8], body: usize) -> std::result::Result<usize, String> {
    if &start[..4] != MAGIC {
        return Err("not a bin file (bad magic)".into());
    }
    let version = u32::from_le_bytes(start[4..8].try_into().expect("4 bytes"));
    if version != FORMAT_VERSION {
        return Err(format!("unknown format version {version}"));
    }
    let hlen = u64::from_le_bytes(start[12..20].try_into().expect("8 bytes")) as usize;
    match PREAMBLE.checked_add(hlen).is_none_or(|end| end > body) {
        true => Err("header length runs past the end".into()),
        false => Ok(hlen),
    }
}

/// Maps a bin file back into memory, checks its hash and its schema, and
/// returns the object. The arrays point straight into the mapping; the OS
/// reads pages only when they are touched (after the hash check, all are).
pub fn map(path: &Path, alloc: &Allocator) -> Result<PxfObject> {
    let len = std::fs::metadata(path)
        .map_err(|e| PxfError::io(path, e))?
        .len() as usize;
    if len < PREAMBLE + TRAILER {
        return Err(corrupt(path, "file is too short"));
    }
    object(path, alloc.map_file(path, false)?, len)
}

/// The object in the bytes of a bin file, copied into new memory. `name`
/// stands for the path in errors.
pub fn read(name: &str, bytes: &[u8], alloc: &Allocator) -> Result<PxfObject> {
    let path = Path::new(name);
    if bytes.len() < PREAMBLE + TRAILER {
        return Err(corrupt(path, "file is too short"));
    }
    let seg = alloc.alloc(fem_shm::SegmentSpec {
        bytes: bytes.len(),
        backing: fem_shm::Backing::Shared,
    })?;
    let mut w = seg
        .try_write()
        .ok_or_else(|| corrupt(path, "new memory is busy"))?;
    w.bytes_mut()[..bytes.len()].copy_from_slice(bytes);
    drop(w);
    object(path, seg, bytes.len())
}

fn corrupt(path: &Path, m: &str) -> PxfError {
    PxfError::BinCorrupt {
        path: path.display().to_string(),
        message: m.to_string(),
    }
}

/// The object in the first `len` bytes of `seg`.
fn object(path: &Path, seg: fem_shm::Segment, len: usize) -> Result<PxfObject> {
    let corrupt = |m: &str| corrupt(path, m);
    let r = seg.try_read().ok_or_else(|| corrupt("mapping is busy"))?;
    let bytes = &r.bytes()[..len];
    let body = len - TRAILER;
    let hlen = header_len(bytes, body).map_err(|m| corrupt(&m))?;
    let hash = blake3::hash(&bytes[..body]);
    if hash.as_bytes() != &bytes[body..] {
        return Err(corrupt("hash mismatch"));
    }
    let header: serde_json::Value = serde_json::from_slice(&bytes[PREAMBLE..PREAMBLE + hlen])
        .map_err(|e| corrupt(&format!("header is not JSON: {e}")))?;
    drop(r);
    let (h, entries) = super::read_header(&header)?;
    let mut arrays = BTreeMap::new();
    for e in entries {
        let off: usize = e
            .reference
            .strip_prefix("bin://")
            .and_then(|o| o.parse().ok())
            .ok_or_else(|| corrupt(&format!("bad reference `{}`", e.reference)))?;
        if off < PREAMBLE + hlen
            || off
                .checked_add(e.meta.nbytes())
                .is_none_or(|end| end > body)
        {
            return Err(corrupt(&format!(
                "array `{}` lies outside the data",
                e.path
            )));
        }
        arrays.insert(
            ArrayPath::new(&e.path)?,
            PxfArray::new(e.meta, seg.clone(), off)?,
        );
    }
    PxfObject::assemble(h, arrays)
}

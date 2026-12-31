//! Checkpoints: a consistent set of objects, histories and qp_state written
//! between steps, and read back on restart. The manifest is written last,
//! so a folder without one is a checkpoint that did not finish
//! (`store.checkpoint_incomplete`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fem_ids::{Hash256, HistoryId, ObjectId};
use fem_pxf::codec::bin;
use fem_pxf::{ArrayMeta, DType};
use fem_runtime::TaskCtx;
use serde::{Deserialize, Serialize};

use crate::budget::Owner;
use crate::store::{Entry, Residence, Store};
use crate::{Result, StoreError};

/// The manifest file name inside a checkpoint folder.
pub const MANIFEST: &str = "manifest.json";

#[derive(Serialize, Deserialize, Debug)]
struct Manifest {
    format: u32,
    objects: Vec<ObjectRec>,
    histories: Vec<HistoryRec>,
    qp_state: Vec<QpRec>,
}

#[derive(Serialize, Deserialize, Debug)]
struct ObjectRec {
    id: u64,
    file: String,
    hash: String,
    owner: String,
}

#[derive(Serialize, Deserialize, Debug)]
struct HistoryRec {
    id: u64,
    file: String,
    len: usize,
    shape: Vec<usize>,
    unit: Option<String>,
    capacity: Option<usize>,
    owner: String,
}

#[derive(Serialize, Deserialize, Debug)]
struct QpRec {
    name: String,
    file: String,
    bytes: usize,
    owner: String,
}

/// What [`Store::restore`] brought back. Ids are the ones they had when
/// the checkpoint was written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RestoreReport {
    /// Objects restored.
    pub objects: Vec<ObjectId>,
    /// Histories restored.
    pub histories: Vec<HistoryId>,
    /// qp_state fields restored.
    pub qp_state: Vec<String>,
}

impl Store {
    /// Writes the objects `ids`, the histories `histories` and every
    /// qp_state field to `dir`. Refused while a step is open.
    pub fn checkpoint(
        &mut self,
        ctx: &TaskCtx,
        dir: &Path,
        ids: &[ObjectId],
        histories: &[HistoryId],
    ) -> Result<()> {
        let fail = |e: &dyn std::fmt::Display| StoreError::checkpoint(dir, e);
        if self.step.is_some() {
            return Err(fail(&"a step is open; checkpoints are taken between steps"));
        }
        std::fs::create_dir_all(dir).map_err(|e| fail(&e))?;
        let manifest_path = dir.join(MANIFEST);
        if manifest_path.exists() {
            std::fs::remove_file(&manifest_path).map_err(|e| fail(&e))?;
        }
        let mut m = Manifest {
            format: 1,
            objects: Vec::new(),
            histories: Vec::new(),
            qp_state: Vec::new(),
        };
        // Equal states are one object of the store; it is written once.
        let mut once = ids.to_vec();
        once.sort();
        once.dedup();
        for &id in &once {
            let obj = self.get(ctx, id)?;
            let file = format!("obj-{}.pxfb", id.0);
            bin::write(&obj, &dir.join(&file)).map_err(|e| fail(&e))?;
            let e = &self.table[&id];
            m.objects.push(ObjectRec {
                id: id.0,
                file,
                hash: e.hash.to_hex(),
                owner: e.owner.to_string(),
            });
        }
        for &hid in histories {
            let (len, shape, unit, cap, owner) = {
                let h = self
                    .histories
                    .get(&hid)
                    .ok_or(StoreError::HistoryUnknown(hid))?;
                (
                    h.visible(),
                    h.entry.shape.to_vec(),
                    h.entry.unit.map(|u| u.canonical()),
                    h.cap,
                    h.owner.to_string(),
                )
            };
            let mut bytes = Vec::new();
            for k in (0..len).rev() {
                for v in self.history_read(ctx, hid, k)? {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            let file = format!("hist-{}.f64", hid.0);
            std::fs::write(dir.join(&file), &bytes).map_err(|e| fail(&e))?;
            m.histories.push(HistoryRec {
                id: hid.0,
                file,
                len,
                shape,
                unit,
                capacity: cap,
                owner,
            });
        }
        for (i, (name, q)) in self.qp.iter().enumerate() {
            let file = format!("qp-{i}.bin");
            let g = q.committed.try_read().expect("no writer between steps");
            std::fs::write(dir.join(&file), g.bytes()).map_err(|e| fail(&e))?;
            m.qp_state.push(QpRec {
                name: name.clone(),
                file,
                bytes: q.committed.len(),
                owner: q.owner.to_string(),
            });
        }
        let text = serde_json::to_vec_pretty(&m).expect("manifest serializes");
        let tmp = dir.join("manifest.json.tmp");
        std::fs::write(&tmp, text).map_err(|e| fail(&e))?;
        std::fs::rename(&tmp, &manifest_path).map_err(|e| fail(&e))?;
        tracing::info!(target: "store.checkpoint", dir = %dir.display(), objects = once.len(), histories = histories.len(), "checkpoint written");
        Ok(())
    }

    /// Reads a checkpoint back into this store, keeping the ids it had.
    pub fn restore(&mut self, ctx: &TaskCtx, dir: &Path) -> Result<RestoreReport> {
        let fail = |e: &dyn std::fmt::Display| StoreError::restore(dir, e);
        let manifest_path = dir.join(MANIFEST);
        if !manifest_path.exists() {
            return Err(StoreError::CheckpointIncomplete {
                path: dir.display().to_string(),
            });
        }
        let text = std::fs::read(&manifest_path).map_err(|e| fail(&e))?;
        let m: Manifest = serde_json::from_slice(&text).map_err(|e| fail(&e))?;
        if m.format != 1 {
            return Err(fail(&format!(
                "checkpoint format {} not supported",
                m.format
            )));
        }
        let mut report = RestoreReport::default();
        for rec in &m.objects {
            let id = ObjectId(rec.id);
            if self.table.contains_key(&id) {
                return Err(fail(&format!("object {id} already in the store")));
            }
            let want = Hash256::from_hex(&rec.hash).ok_or_else(|| fail(&"bad hash in manifest"))?;
            let path: PathBuf = dir.join(&rec.file);
            let obj = bin::map(&path, &self.alloc)?;
            let hash = obj.content_hash();
            if hash != want {
                return Err(fail(&format!(
                    "object {id}: content hash differs from manifest"
                )));
            }
            let owner = Owner::parse(&rec.owner).unwrap_or(Owner::Kernel("restored"));
            self.table.insert(
                id,
                Entry {
                    bytes: obj.nbytes() as u64,
                    obj: Some(Arc::new(obj)),
                    residence: Residence::Ram,
                    hash,
                    next_use: None,
                    used: 0,
                    owner,
                    refs: 1,
                    pinned: false,
                },
            );
            self.by_hash.insert(hash, id);
            self.next_object = self.next_object.max(id.0 + 1);
            report.objects.push(id);
        }
        for rec in &m.histories {
            let id = HistoryId(rec.id);
            if self.histories.contains_key(&id) {
                return Err(fail(&format!("history {id} already open")));
            }
            let unit = match &rec.unit {
                Some(u) => Some(fem_units::Unit::parse(u).map_err(|e| fail(&e))?),
                None => None,
            };
            let entry = ArrayMeta {
                dtype: DType::F64,
                shape: rec.shape.iter().copied().collect(),
                unit,
            };
            let n = entry.len().max(1);
            let owner = Owner::parse(&rec.owner).unwrap_or(Owner::Kernel("restored"));
            self.open_history_as(id, entry, rec.capacity, owner)?;
            let bytes = std::fs::read(dir.join(&rec.file)).map_err(|e| fail(&e))?;
            if bytes.len() != rec.len * n * 8 {
                return Err(fail(&format!("history {id}: file has the wrong size")));
            }
            let vals: Vec<f64> = bytes
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
                .collect();
            for e in vals.chunks_exact(n) {
                self.history_append(ctx, id, e)?;
            }
            report.histories.push(id);
        }
        for rec in &m.qp_state {
            let owner = Owner::parse(&rec.owner).unwrap_or(Owner::Kernel("restored"));
            self.qp_open(ctx, &rec.name, rec.bytes, owner)?;
            let bytes = std::fs::read(dir.join(&rec.file)).map_err(|e| fail(&e))?;
            if bytes.len() != rec.bytes {
                return Err(fail(&format!(
                    "qp_state {}: file has the wrong size",
                    rec.name
                )));
            }
            let seg = self.qp_committed(&rec.name)?;
            seg.try_write()
                .expect("new segment")
                .bytes_mut()
                .copy_from_slice(&bytes);
            report.qp_state.push(rec.name.clone());
        }
        tracing::info!(target: "store.checkpoint", dir = %dir.display(), "restored");
        Ok(report)
    }
}

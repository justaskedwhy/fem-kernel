//! results.h5: every output, one group each (D-167). It grows at every
//! checkpoint, when the memory of the run is needed for something else, and
//! at the end; the file is closed in between, so that a run that is killed
//! leaves what it had by then.

use fem_plan::runfolder::cannot_write;
use fem_pxf::hdf5::H5Options;

use super::*;

/// Outputs that go to the file in one go have about this size: they are all
/// in memory, those from spill files too.
const TOGETHER: u64 = 64 << 20;

impl Run {
    fn results(&self) -> PathBuf {
        self.folder.path("results.h5")
    }

    /// Writes the outputs made so far, when the run holds more than the
    /// share of its budget at which spilling starts, or will do so with
    /// `bytes` more.
    pub(super) fn save_when_full(&mut self, bytes: u64) -> Res<()> {
        let full = self.eng.store().budget().excess(bytes) > 0;
        if !full || self.saved == self.kept.len() {
            return Ok(());
        }
        self.save_outputs()?;
        tracing::info!(target: "exec", outputs = self.saved, "memory: the outputs so far are in results.h5 now");
        Ok(())
    }

    /// Adds the outputs that results.h5 does not have yet to it. They leave
    /// the store, unless a node still works with them.
    pub(super) fn save_outputs(&mut self) -> Res<()> {
        if self.kept.is_empty() {
            return Ok(());
        }
        self.writes += u64::from(self.saved < self.kept.len());
        let path = self.results();
        let level = self.problem.doc.output.as_ref();
        let level = level.and_then(|o| o.compression).unwrap_or(0);
        let compression = u8::try_from(level).ok().filter(|l| *l > 0);
        while self.saved < self.kept.len() {
            let (mut objs, mut bytes) = (Vec::new(), 0);
            for k in &self.kept[self.saved..] {
                let o = self.kept_object(k)?;
                bytes += o.nbytes() as u64;
                let opts = H5Options {
                    name: Some(k.name.clone()),
                    compression,
                    ..Default::default()
                };
                objs.push((o, opts));
                if bytes >= TOGETHER {
                    break;
                }
            }
            // Not even begun when there is no room: a file that ends in the
            // middle of an output may be unreadable as a whole.
            let room = fem_shm::free_space(&self.folder.root);
            if room.is_some_and(|r| r < bytes + (1 << 16)) {
                return Err(cannot_write(&path, "No space left on device"));
            }
            let items: Vec<_> = objs.iter().map(|(o, p)| (&**o, p.clone())).collect();
            fem_pxf::hdf5::append_all(&items, &path).map_err(|e| self.why_not(&path, &e))?;
            self.held.extend(self.saved..self.saved + objs.len());
            self.saved += objs.len();
        }
        self.mark_results(&path)?;
        self.let_go();
        Ok(())
    }

    /// Says in the file how far its numbers were checked (D-023).
    fn mark_results(&self, path: &Path) -> Res<()> {
        let tested = self.unverified().is_empty();
        let checks = self.problem.settings.validate.name();
        fem_pxf::hdf5::mark(path, "modules_tested", &tested.to_string())
            .and_then(|()| fem_pxf::hdf5::mark(path, "result_checks", checks))
            .map_err(|e| self.why_not(path, &e))
    }

    /// The HDF5 library does not always say what the system said: a small
    /// file in the same place finds out.
    fn why_not(&self, path: &Path, e: &fem_pxf::PxfError) -> ErrorObject {
        let probe = self.folder.write("probe", &[0; 1 << 16]);
        let _ = std::fs::remove_file(self.folder.path("probe"));
        match probe {
            Err(p) => {
                let why = p.message.rsplit_once(": ").map_or("", |x| x.1).to_string();
                cannot_write(path, &why)
            }
            Ok(()) => cannot_write(path, &e.to_string()),
        }
        .with_stage("write")
    }

    /// Outputs that are in the file leave the store.
    fn let_go(&mut self) {
        let mut used: std::collections::BTreeSet<ObjectId> =
            self.objects.values().flatten().copied().collect();
        used.extend(self.written.iter().flat_map(Written::ids));
        let mut st = self.eng.store();
        let kept = &mut self.kept;
        self.held.retain(|n| {
            let k = &mut kept[*n];
            if !used.contains(&k.id) {
                k.hash = st.hash_of(k.id).ok().map(|h| h.to_hex());
                k.here = st.drop_ref(k.id).is_err();
            }
            k.here
        });
    }

    /// An output, from the store or from results.h5.
    pub(super) fn kept_object(&self, k: &Kept) -> Res<Arc<PxfObject>> {
        if k.here {
            let id = k.id;
            return self
                .eng
                .with_store_ctx("report", move |st, ctx| st.get(ctx, id).map_err(store_err));
        }
        fem_pxf::hdf5::read_named(&self.results(), Some(&k.name), &self.eng.alloc)
            .map(Arc::new)
            .map_err(pxf_err)
    }
}

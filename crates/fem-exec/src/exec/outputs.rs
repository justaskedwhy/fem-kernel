//! Outputs: into the store, to the postprocessors and to the writers.
//! results.h5 is written from the store at the end (D-079).

use super::*;
use crate::sched::Flow;

/// A solution to write.
pub(super) struct Due {
    values: Values,
    t: f64,
    step: u64,
}

enum Values {
    Here(Vec<f64>),
    /// Output `.1` of an earlier run's results file, read when its turn
    /// comes.
    File(Arc<Path>, usize),
}

impl Due {
    pub fn now(u: Vec<f64>, t: f64, step: u64) -> Due {
        Due {
            values: Values::Here(u),
            t,
            step,
        }
    }

    pub fn file(path: &Arc<Path>, n: usize, t: f64, step: u64) -> Due {
        Due {
            values: Values::File(path.clone(), n),
            t,
            step,
        }
    }
}

/// An output in the store: one object per field.
pub(super) struct Written {
    /// Its number.
    n: usize,
    t: f64,
    step: u64,
    ids: Vec<ObjectId>,
    /// Objects for the writers with their names in results.h5: the mesh,
    /// then every field at the mesh nodes.
    nodes: Vec<(String, ObjectId)>,
}

impl Run {
    /// Puts every field of the solutions that are due into the store.
    pub(super) fn output(&mut self) -> Res<Flow> {
        let sys = self.eng.system()?;
        self.written.clear();
        self.now_holds("fields", vec![]);
        for due in std::mem::take(&mut self.due) {
            let n = self.kept.iter().filter(|k| k.field == Some(0)).count();
            let (t, step) = (due.t, due.step);
            let mut ids = Vec::new();
            for (i, f) in sys.fields.iter().enumerate() {
                let name = format!("{}_{n:06}", f.def.name);
                let read;
                let v = match &due.values {
                    Values::Here(u) => &u[f.range()],
                    Values::File(p, k) => {
                        let name = format!("{}_{k:06}", f.def.name);
                        let o = fem_pxf::hdf5::read_named(p, Some(&name), &self.eng.alloc)
                            .map_err(pxf_err)?;
                        read = fem_assembly::vector_from_pxf(&o).map_err(asm_err)?;
                        &read[..]
                    }
                };
                let meta = json!({"t": t, "time": t, "step": step, "field": f.def.name});
                let obj = fem_assembly::vector_to_pxf(&self.eng.alloc, v, f.def.unit, meta)
                    .map_err(asm_err)?;
                ids.push(self.keep_output(name, Some(i), t, step, obj)?);
            }
            self.objects.entry("fields").or_default().extend(&ids);
            self.written.push(Written {
                n,
                t,
                step,
                ids,
                nodes: vec![],
            });
        }
        Ok(Flow::Next)
    }

    fn keep_output(
        &mut self,
        name: String,
        field: Option<usize>,
        t: f64,
        step: u64,
        obj: PxfObject,
    ) -> Res<ObjectId> {
        let id = self.eng.keep(Arc::new(obj), Owner::Kernel("output"))?;
        self.settled.push(id);
        self.kept.push(Kept {
            name,
            field,
            t,
            step,
            id,
        });
        Ok(id)
    }

    /// An object of the store, read back if it was spilled.
    fn stored(&self, name: &'static str, id: ObjectId) -> Res<Arc<PxfObject>> {
        let get = move |st: &mut Store, ctx: &fem_runtime::TaskCtx| st.get(ctx, id);
        self.eng
            .with_store_ctx(name, move |st, ctx| get(st, ctx).map_err(store_err))
    }

    /// The values of field `i` of an output.
    fn values_of(&self, w: &Written, i: usize) -> Res<Vec<f64>> {
        let o = self.stored("output", w.ids[i])?;
        fem_assembly::vector_from_pxf(&o).map_err(asm_err)
    }

    pub(super) fn slot_instance(&mut self, u: &SlotUse) -> Res<fem_host::InstanceId> {
        if let Some(id) = self.started_slots.get(&u.slot) {
            return Ok(*id);
        }
        let id = match self.host.providing(&u.slot) {
            Some(id) => id?,
            None => {
                let params = Value::Object(u.params.clone());
                self.host.start(&u.module_ref, &u.slot, params)?
            }
        };
        self.started_slots.insert(u.slot.clone(), id);
        Ok(id)
    }

    /// Calls a postprocessor once per output and field. Its scalars are
    /// measured by `[expect]` and listed in the report; its fields join
    /// the output.
    pub(super) fn postprocess(&mut self, p: &SlotUse) -> Res<Flow> {
        let sys = self.eng.system()?;
        let id = self.slot_instance(p)?;
        let needs_space = p.record.capability("needs_space").and_then(Value::as_bool) == Some(true);
        let written = std::mem::take(&mut self.written);
        for w in &written {
            let (t, step, n) = (w.t, w.step, w.n);
            let mut found = BTreeMap::new();
            for (i, f) in sys.fields.iter().enumerate() {
                let u = self.values_of(w, i)?;
                let v = crate::output::solution(&self.eng.alloc, &u, f.def.unit, t, step)?;
                let mut spec = CallSpec::run("run")
                    .param("field", json!(f.def.name))
                    .param("t", json!(t))
                    .param("step", json!(step))
                    .input("solution", v)
                    .input("mesh", self.built_in_cells(self.mesh_object(&sys)?, p)?);
                if needs_space {
                    let d = f
                        .space
                        .dofmap()
                        .to_pxf(&self.eng.alloc, sys.mesh.length_unit())
                        .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
                    spec = spec.input("space", Arc::new(d));
                }
                spec.stage = Some(fem_ids::StageId::new("postprocess"));
                let out = self.host.call(id, spec)?;
                for (k, v) in out.result["scalars"].as_object().into_iter().flatten() {
                    if let Some(v) = v.as_f64() {
                        found.insert(format!("{}.{k}", p.short()), v);
                    }
                }
                for k in 0.. {
                    let Some(o) = out.output(&list_item("fields", k)) else {
                        break;
                    };
                    let name = o.meta()["name"].as_str().unwrap_or("field");
                    let name = format!("{}_{}_{name}_{n:06}", p.short(), f.def.name);
                    let copy = PxfObject::assemble(o.header().clone(), o.arrays().clone())
                        .map_err(pxf_err)?;
                    self.keep_output(name, None, t, step, copy)?;
                }
            }
            if !found.is_empty() {
                self.scalars
                    .entry(n)
                    .or_insert((t, BTreeMap::new()))
                    .1
                    .extend(found);
            }
        }
        self.written = written;
        if !self.scalars.is_empty() {
            let rows: Vec<Value> = self
                .scalars
                .values()
                .map(|(t, m)| json!({"t": t, "values": m}))
                .collect();
            self.stats.insert("scalars", json!(rows));
        }
        Ok(Flow::Next)
    }

    fn mesh_object(&self, sys: &System) -> Res<Arc<PxfObject>> {
        let m = sys.mesh.source();
        PxfObject::assemble(m.header().clone(), m.arrays().clone())
            .map(Arc::new)
            .map_err(pxf_err)
    }

    /// The mesh and every field, at the mesh nodes, for the writers. The
    /// same objects go into results.h5, so that a writer can link them
    /// instead of storing them again (D-084).
    pub(super) fn node_fields(&mut self) -> Res<Flow> {
        let sys = self.eng.system()?;
        let order = self.problem.doc.output.as_ref();
        // `[output] fields`; none named = all. results.h5 keeps every field:
        // `[expect]`, the postprocessors and `--resume` read them there.
        let only = order.map(|o| o.fields.clone()).unwrap_or_default();
        let order = order.and_then(|o| serde_json::to_value(o.node_ordering).ok());
        let order = order.and_then(|v| v.as_str().map(str::to_string));
        let order = order.unwrap_or_else(|| "vtk".into());
        let mesh_name = format!("mesh_{order}");
        self.now_holds("node_fields", vec![]);
        let mut written = std::mem::take(&mut self.written);
        for w in &mut written {
            let (t, step, n) = (w.t, w.step, w.n);
            let mesh = match self.kept.iter().find(|k| k.name == mesh_name) {
                Some(k) => k.id,
                None => {
                    // Files name the built-in cells: other programs read
                    // them.
                    let own = fem_mesh::rename_cells(
                        sys.mesh.source(),
                        fem_mesh::Rename::BuiltIn,
                        &self.pipe.cells,
                        &self.eng.alloc,
                    )
                    .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
                    let mesh = fem_mesh::Orderings::builtin()
                        .convert(
                            own.as_ref().unwrap_or(sys.mesh.source()),
                            "pxf-1",
                            &order,
                            &self.pipe.cells,
                            &self.eng.alloc,
                        )
                        .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
                    let id = self.keep_output(mesh_name.clone(), None, t, step, mesh)?;
                    self.now_holds("output_mesh", vec![id]);
                    id
                }
            };
            w.nodes = vec![(mesh_name.clone(), mesh)];
            for (i, f) in sys.fields.iter().enumerate() {
                if !only.is_empty() && !only.contains(&f.def.name) {
                    continue;
                }
                let u = self.values_of(w, i)?;
                let obj = crate::output::node_field(&self.eng.alloc, f, &u)?;
                let name = format!("{}_nodes_{n:06}", f.def.name);
                let id = self.keep_output(name.clone(), None, t, step, obj)?;
                self.objects.entry("node_fields").or_default().push(id);
                w.nodes.push((name, id));
            }
        }
        self.written = written;
        Ok(Flow::Next)
    }

    /// Calls a writer once per output.
    pub(super) fn write_files(&mut self, m: &SlotUse) -> Res<Flow> {
        let dir = self.folder.path("output");
        std::fs::create_dir_all(&dir)
            .map_err(|e| ErrorObject::new(codes::PXF_IO, format!("{}: {e}", dir.display())))?;
        let id = self.slot_instance(m)?;
        for w in &self.written {
            let mut names = serde_json::Map::new();
            let mut spec = CallSpec::run("write")
                .param("step", json!(w.step))
                .param("t", json!(w.t))
                .param("index", json!(w.n))
                .param("out_dir", json!(dir.display().to_string()))
                .param("run_file", json!("../results.h5"));
            for (k, (name, oid)) in w.nodes.iter().enumerate() {
                let obj = self.stored("write", *oid)?;
                names.insert(list_item("objects", k), json!(format!("/objects/{name}")));
                spec = spec.input(&list_item("objects", k), obj);
            }
            spec = spec.param("run_paths", Value::Object(names));
            spec.stage = Some(fem_ids::StageId::new("write"));
            let out = self.host.call(id, spec)?;
            for f in out.result["files"].as_array().into_iter().flatten() {
                if let Some(p) = f.as_str() {
                    self.files.push(dir.join(p));
                }
            }
        }
        Ok(Flow::Next)
    }
}

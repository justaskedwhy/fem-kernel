//! Outputs: into the store, to the postprocessors and to the writers.
//! `results.rs` writes results.h5 from the store.

use fem_schema::words::number;
use super::*;
use crate::sched::Flow;

/// A solution to write.
pub(super) struct Due {
    values: Values,
    t: f64,
    step: u64,
    /// The output time asked for, when `t` is that of the nearest step.
    asked: Option<f64>,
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
            asked: None,
        }
    }

    /// Stands for the output at `t`, which no step ended on.
    pub fn asked(self, t: f64) -> Due {
        let asked = Some(t);
        Due { asked, ..self }
    }

    pub fn time(&self) -> f64 {
        self.t
    }

    pub fn file(path: &Arc<Path>, n: usize, t: f64, step: u64) -> Due {
        Due {
            values: Values::File(path.clone(), n),
            t,
            step,
            asked: None,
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
    /// What the postprocessors derived from the unknown `.0`, with its name
    /// in results.h5.
    derived: Vec<(usize, String, ObjectId)>,
    /// Objects for the writers with their names in results.h5: every field
    /// at the mesh nodes, then what was derived from it.
    nodes: Vec<(String, ObjectId)>,
}

impl Written {
    /// Its objects in the store.
    pub fn ids(&self) -> impl Iterator<Item = ObjectId> + '_ {
        let derived = self.derived.iter().map(|d| d.2);
        let nodes = self.nodes.iter().map(|n| n.1);
        self.ids.iter().copied().chain(derived).chain(nodes)
    }
}

/// The node ordering a writer takes: `[output] node_ordering`, else what its
/// manifest says (the plan checked that they agree).
fn ordering(doc: &fem_schema::generated::problem::ProblemFile, w: &SlotUse) -> String {
    let asked = doc.output.as_ref().and_then(|o| o.node_ordering.clone());
    let own = || {
        w.record
            .capability("node_ordering")?
            .as_str()
            .map(str::to_string)
    };
    asked.or_else(own).unwrap_or_else(|| "vtk".into())
}

/// Checks a field of a postprocessor against the mesh and the space it says
/// it lives on (stage 9).
fn check_derived(p: &SlotUse, f: &crate::system::FieldSpace, o: &PxfObject) -> Res<()> {
    let name = o.meta()["name"].as_str().unwrap_or("field");
    let at = o.meta()["location"].as_str().unwrap_or("node");
    let wrong = |m: String| {
        ErrorObject::new(codes::HOST_PORT_TYPE, m)
            .with_module(p.record.id.as_str())
            .with_stage("postprocess")
    };
    let own = p.record.capability("locations").and_then(Value::as_array);
    let declared = match own {
        Some(l) => l.iter().any(|x| x == at),
        None => at == "node",
    };
    if !declared {
        let own = own.map_or("[\"node\"]".into(), |l| json!(l).to_string());
        return Err(wrong(format!(
            "{} returned the field {name} at \"{at}\"; its capability locations is {own}",
            p.record.label()
        )));
    }
    let mesh = f.space.mesh();
    let want = match at {
        "node" => mesh.num_points(),
        "dof" => f.space.num_dofs(),
        // Those at quadrature points come cell after cell.
        _ => mesh.num_cells(),
    };
    let a = o.array("values").map_err(pxf_err)?;
    let rows = a.shape().first().copied().unwrap_or(1);
    if rows != want {
        return Err(wrong(format!(
            "{} returned the field {name} with {rows} rows; one per {} are {want}",
            p.record.label(),
            if at == "qp" { "cell" } else { at },
        )));
    }
    Ok(())
}

impl Run {
    /// Puts every field of the solutions that are due into the store.
    pub(super) fn output(&mut self) -> Res<Flow> {
        let sys = self.eng.system()?;
        self.written.clear();
        self.now_holds("fields", vec![]);
        self.now_holds("derived", vec![]);
        for due in std::mem::take(&mut self.due) {
            // Once as it is, and once for the writers.
            self.save_when_full(16 * sys.n() as u64)?;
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
                let mut meta = json!({"t": t, "time": t, "step": step, "field": f.def.name});
                if let Some(o) = due.asked {
                    meta["t_requested"] = json!(o);
                }
                let obj = fem_assembly::vector_to_pxf(&self.eng.alloc, v, f.def.unit, meta)
                    .map_err(asm_err)?;
                let id = self.keep_output(name, Some(i), t, step, obj)?;
                ids.push(id);
                if let Some(k) = self.kept.last_mut() {
                    k.asked = due.asked;
                }
            }
            self.objects.entry("fields").or_default().extend(&ids);
            self.written.push(Written {
                n,
                t,
                step,
                ids,
                derived: vec![],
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
            asked: None,
            id,
            here: true,
            hash: None,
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
        let alloc = self.host.allocator_for(id);
        let needs_space = p.record.capability("needs_space").and_then(Value::as_bool) == Some(true);
        for k in 0..self.written.len() {
            let w = &self.written[k];
            let (t, step, n) = (w.t, w.step, w.n);
            let mut made = Vec::new();
            let mut found = BTreeMap::new();
            for (i, f) in sys.fields.iter().enumerate() {
                let u = self.values_of(&self.written[k], i)?;
                let v = crate::output::solution(&alloc, &u, f.def.unit, t, step)?;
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
                        .to_pxf(&alloc, sys.mesh.length_unit())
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
                for (k, u) in out.result["scalar_units"].as_object().into_iter().flatten() {
                    // Only for people: a name that has no number is left out.
                    let k = format!("{}.{k}", p.short());
                    if let Some(u) = u.as_str().filter(|_| found.contains_key(&k)) {
                        let u = self.unit_as_written(u);
                        self.scalar_units.insert(k, u);
                    }
                }
                // The indicator is one more field: an error per cell.
                let error = match out.output("indicator") {
                    Some(o) => Some(self.indicator(p, f, o)?),
                    None => None,
                };
                let fields = (0..).map_while(|k| out.output(&list_item("fields", k)));
                for o in fields.chain(&error) {
                    if error.as_ref().is_none_or(|e| !Arc::ptr_eq(e, o)) {
                        check_derived(p, f, o).map_err(|e| self.host.save_bad("fields", o, e))?;
                    }
                    let name = o.meta()["name"].as_str().unwrap_or("field");
                    let name = format!("{}_{}_{name}", p.short(), f.def.name);
                    // Two fields, or two modules, may use one name.
                    let mut header = o.header().clone();
                    header.meta["name"] = json!(name);
                    let copy = PxfObject::assemble(header, o.arrays().clone()).map_err(pxf_err)?;
                    let name = format!("{name}_{n:06}");
                    let id = self.keep_output(name.clone(), None, t, step, copy)?;
                    self.objects.entry("derived").or_default().push(id);
                    made.push((i, name, id));
                }
            }
            if !found.is_empty() {
                self.scalars
                    .entry(n)
                    .or_insert((t, BTreeMap::new()))
                    .1
                    .extend(found);
            }
            self.written[k].derived.extend(made);
        }
        if !self.scalars.is_empty() {
            let rows: Vec<Value> = self
                .scalars
                .iter()
                .map(|(n, (t, m))| match self.eigenvalues.is_empty() {
                    true => json!({"t": t, "values": m}),
                    // Its eigenvalue is in `t`, as in results.h5.
                    false => json!({"t": t, "mode": n, "values": m}),
                })
                .collect();
            self.stats.insert("scalars", json!(rows));
            if !self.scalar_units.is_empty() {
                let units = json!(self.scalar_units);
                self.stats.insert("scalar_units", units);
            }
        }
        Ok(Flow::Next)
    }

    /// A unit as the problem file writes it for one of its fields: `mm`, not
    /// `10^-3*m`.
    fn unit_as_written(&self, unit: &str) -> String {
        let table = &self.ucx.table;
        let Ok(u) = table.parse(unit) else {
            return unit.into();
        };
        let mut given = self.problem.doc.fields.values();
        let same = |t: &&String| table.parse(t).is_ok_and(|t| t == u);
        let own = given.find_map(|f| f.units.as_ref().filter(same));
        own.map_or_else(|| unit.into(), Clone::clone)
    }

    fn mesh_object(&self, sys: &System) -> Res<Arc<PxfObject>> {
        let m = sys.mesh.source();
        PxfObject::assemble(m.header().clone(), m.arrays().clone())
            .map(Arc::new)
            .map_err(pxf_err)
    }

    /// The mesh in the ordering a writer takes, made once, with its name in
    /// results.h5.
    fn output_mesh(&mut self, order: &str, t: f64, step: u64) -> Res<(String, ObjectId)> {
        let name = format!("mesh_{order}");
        if let Some(k) = self.kept.iter().find(|k| k.name == name) {
            return Ok((name, k.id));
        }
        let failed = |e: fem_mesh::MeshError| ErrorObject::new(e.code(), e.to_string());
        let sys = self.eng.system()?;
        let alloc = self.eng.alloc_of("output_mesh");
        let src = sys.mesh.source();
        // Files name the built-in cells: other programs read them.
        let own = fem_mesh::rename_cells(src, fem_mesh::Rename::BuiltIn, &self.pipe.cells, &alloc)
            .map_err(failed)?;
        let src = own.as_ref().unwrap_or(src);
        let mesh = match order {
            "pxf-1" => {
                PxfObject::assemble(src.header().clone(), src.arrays().clone()).map_err(pxf_err)?
            }
            _ => self
                .pipe
                .orderings
                .convert(src, "pxf-1", order, &self.pipe.cells, &alloc)
                .map_err(failed)?,
        };
        let id = self.keep_output(name.clone(), None, t, step, mesh)?;
        self.objects.entry("output_mesh").or_default().push(id);
        Ok((name, id))
    }

    /// Every field at the mesh nodes, for the writers. The same objects go into results.h5, so that a writer can link them
    /// instead of storing them again (D-084).
    pub(super) fn node_fields(&mut self) -> Res<Flow> {
        let sys = self.eng.system()?;
        let order = self.problem.doc.output.as_ref();
        // `[output] fields`; none named = all. results.h5 keeps every field:
        // `[expect]`, the postprocessors and `--resume` read them there.
        let only = order.map(|o| o.fields.clone()).unwrap_or_default();
        self.now_holds("node_fields", vec![]);
        let alloc = self.eng.alloc_of("node_fields");
        let mut written = std::mem::take(&mut self.written);
        for w in &mut written {
            let (t, step, n) = (w.t, w.step, w.n);
            w.nodes.clear();
            for (i, f) in sys.fields.iter().enumerate() {
                if !only.is_empty() && !only.contains(&f.def.name) {
                    continue;
                }
                let u = self.values_of(w, i)?;
                let obj = crate::output::node_field(&alloc, f, &u)?;
                let name = format!("{}_nodes_{n:06}", f.def.name);
                let id = self.keep_output(name.clone(), None, t, step, obj)?;
                self.objects.entry("node_fields").or_default().push(id);
                w.nodes.push((name, id));
                let derived = w.derived.iter().filter(|d| d.0 == i);
                w.nodes.extend(derived.map(|d| (d.1.clone(), d.2)));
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
        let is = |k: &str| m.record.capability(k) == Some(&Value::Bool(true));
        let (links, series) = (is("links_run_file"), is("time_series"));
        let order = ordering(&self.problem.doc, m);
        for k in 0..self.written.len() {
            let (t, step) = (self.written[k].t, self.written[k].step);
            let mesh = self.output_mesh(&order, t, step)?;
            let w = &self.written[k];
            let mut names = serde_json::Map::new();
            let mut spec = CallSpec::run("write")
                .param("step", json!(w.step))
                .param("t", json!(w.t))
                .param("index", json!(w.n))
                .param("out_dir", json!(dir.display().to_string()));
            for (k, (name, oid)) in std::iter::once(&mesh).chain(&w.nodes).enumerate() {
                let obj = self.stored("write", *oid)?;
                names.insert(list_item("objects", k), json!(format!("/objects/{name}")));
                spec = spec.input(&list_item("objects", k), obj);
            }
            if links {
                spec = spec
                    .param("run_file", json!("../results.h5"))
                    .param("run_paths", Value::Object(names));
            }
            spec.stage = Some(fem_ids::StageId::new("write"));
            let out = self.host.call(id, spec)?;
            for f in out.result["files"].as_array().into_iter().flatten() {
                let Some(p) = f.as_str().map(|p| dir.join(p)) else {
                    continue;
                };
                if !self.files.contains(&p) {
                    self.files.push(p);
                } else if !series {
                    let m = format!(
                        "{} wrote {} again at t = {}; what it held for an earlier output is lost",
                        m.record.label(),
                        p.display(),
                        number(t)
                    );
                    let w = ErrorObject::new(warnings::HOST_MODULE_WARNING, m);
                    let w = w.with_hint(
                        "a writer that adds to its files declares time_series = true in its manifest",
                    );
                    self.host.warn(w.with_stage("write"));
                }
            }
        }
        Ok(Flow::Next)
    }
}

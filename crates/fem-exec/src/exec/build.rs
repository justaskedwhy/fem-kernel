//! From the mesher to the assembly plans: the boxes before the solve.

use fem_mesh::{RefCell, Rename, Topology, rename_cells};
use fem_plan::facts::Facts;
use fem_space::FunctionSpace;
use fem_store::Reservation;

use super::*;
use crate::conditions::{self, Clock, Condition, Conditions};
use crate::sched::{Flow, Work};
use crate::system::{self, FieldSpace, Operators, SpaceModules};
use fem_schema::words::{counted, number};

/// The system while its parts are made.
#[derive(Default)]
pub(super) struct Build {
    pub(super) mesh: Option<Arc<Mesh>>,
    pub(super) forms: Option<Forms>,
    /// One per field.
    modules: Vec<SpaceModules>,
    topology: Option<Arc<Topology>>,
    /// Stands for the part of the topology that is in plain memory.
    keys: Option<Reservation>,
    /// One per field.
    spaces: Vec<Option<Arc<FunctionSpace>>>,
    /// What the bc modules gave, by `[[bc]]` table.
    bcs: BTreeMap<usize, Condition>,
    conditions: Option<Conditions>,
    /// The quadrature modules of the qp_state fields.
    points: crate::points::PointRules,
    operators: Option<Operators>,
}

/// `(0.5, 1)`.
fn point(x: &[f64; 3], gdim: u8) -> String {
    let x: Vec<String> = x[..gdim as usize].iter().map(f64::to_string).collect();
    format!("({})", x.join(", "))
}

pub(super) fn not_yet(what: &str) -> ErrorObject {
    ErrorObject::new(
        codes::PLAN_PROBLEM,
        format!("{what} is not there yet: the graph is in the wrong order"),
    )
}

/// What a mesh transform's manifest promises about its mesh (D-097).
fn check_transform(
    m: &SlotUse,
    old: &PxfObject,
    new: &PxfObject,
    parent: Option<&Arc<PxfObject>>,
) -> Res<()> {
    let who = m.record.label();
    let wrong = |code, msg: String| {
        ErrorObject::new(code, msg)
            .with_module(m.record.id.as_str())
            .with_stage("mesh_transform")
    };
    let cells = fem_host::negotiate::cells;
    let kinds = m.record.capability("kinds").and_then(Value::as_array);
    let sizes = kinds.into_iter().flatten();
    let sizes = sizes.filter(|k| *k == "refine" || *k == "coarsen").count() > 0;
    match parent {
        None if sizes && cells(new) != cells(old) => {
            return Err(wrong(
                codes::MESH_CELLMAP_MISSING,
                format!(
                    "{who} made {} cells of {} and returned no parent map",
                    cells(new),
                    cells(old)
                ),
            ));
        }
        Some(p) => {
            let rows = p.array("parent").map_err(pxf_err)?.shape()[0] as u64;
            if rows != cells(new) {
                let m = format!(
                    "{who}: the parent map has {rows} entries for {} cells",
                    cells(new)
                );
                return Err(wrong(codes::HOST_PORT_TYPE, m));
            }
        }
        None => {}
    }
    let is = |k: &str| m.record.capability(k) == Some(&Value::Bool(true));
    let tags = |o: &PxfObject| -> Vec<String> {
        let names = ["tag_names", "facet_tag_names"].map(|k| o.meta()[k].as_object().cloned());
        let names = names.iter().flatten().flat_map(|n| n.values());
        names
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect()
    };
    let hangs = |o: &PxfObject| o.meta()["hanging_faces"] == true;
    if hangs(new) && !hangs(old) && !is("makes_hanging") {
        let m = format!(
            "{who} made a mesh with hanging faces, which its manifest does not say (capability makes_hanging)"
        );
        return Err(wrong(codes::HOST_PORT_TYPE, m));
    }
    if is("keeps_tags") {
        let now = tags(new);
        if let Some(lost) = tags(old).iter().find(|t| !now.contains(t)) {
            let m = format!(
                "{who} says it keeps the tags (keeps_tags), but the tag \"{lost}\" is gone"
            );
            return Err(wrong(codes::HOST_PORT_TYPE, m));
        }
    }
    Ok(())
}

/// The `mesh` output of a mesher or a mesh transform.
pub(super) fn mesh_output(
    out: &fem_host::CallOutput,
    m: &SlotUse,
    stage: &str,
) -> Res<Arc<PxfObject>> {
    out.output("mesh").cloned().ok_or_else(|| {
        ErrorObject::new(
            codes::HOST_PORT_TYPE,
            format!("{} returned no mesh", m.record.label()),
        )
        .with_stage(stage)
    })
}

impl Run {
    /// Stage mesh: the mesher's mesh as an object.
    pub(super) fn generate(&mut self, m: &SlotUse) -> Res<Flow> {
        let id = self
            .host
            .start(&m.module_ref, &m.slot, Value::Object(m.params.clone()))?;
        let mut spec = CallSpec::run("generate")
            .param("geometry", Value::Object(self.problem.doc.geometry.clone()))
            .param("length_unit", json!(self.ucx.length_unit().canonical()));
        spec.stage = Some(fem_ids::StageId::new("mesh"));
        let out = self.host.call(id, spec)?;
        self.register_cells(&out, m)?;
        let mesh = mesh_output(&out, m, "mesh")?;
        let mesh = self.own_ordering(mesh, m)?;
        self.mesh = Some(self.like_polygons(mesh)?.0);
        Ok(Flow::Next)
    }

    /// The mesher's own reference cells (D-042).
    fn register_cells(&mut self, out: &fem_host::CallOutput, m: &SlotUse) -> Res<()> {
        for k in 0.. {
            let Some(o) = out.output(&list_item("refcells", k)) else {
                break;
            };
            let cells = RefCell::from_descriptor(o.meta())
                .and_then(|c| (*self.pipe.cells).clone().with(c))
                .map_err(|e| {
                    ErrorObject::new(e.code(), e.to_string())
                        .with_stage("mesh")
                        .with_module(m.record.id.as_str())
                })?;
            self.pipe.cells = Arc::new(cells);
        }
        Ok(())
    }

    /// The mesh for a module that does not know the registered cells.
    pub(super) fn built_in_cells(&self, mesh: Arc<PxfObject>, m: &SlotUse) -> Res<Arc<PxfObject>> {
        let known = m.record.capability("cell_types").and_then(Value::as_array);
        let known = known.cloned().unwrap_or_default();
        let blocks = mesh.meta()["cell_blocks"].as_array();
        let mut blocks = blocks.into_iter().flatten();
        if blocks.all(|b| known.contains(&b["cell_type"])) {
            return Ok(mesh);
        }
        let new = rename_cells(
            &mesh,
            Rename::BuiltIn,
            &self.pipe.cells,
            &self.eng.alloc_of("mesh"),
        );
        let new = new.map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        Ok(new.map_or(mesh, Arc::new))
    }

    /// The mesh with polygons of one length per block (D-021), and the
    /// number each cell had before when that changes the order.
    fn like_polygons(&self, mesh: Arc<PxfObject>) -> Res<(Arc<PxfObject>, Option<Vec<usize>>)> {
        let new = fem_mesh::polygon::sorted(&mesh, &self.eng.alloc_of("mesh"));
        let new = new.map_err(|e| ErrorObject::new(e.code(), e.to_string()).with_stage("mesh"))?;
        Ok(match new {
            Some(s) => (Arc::new(s.mesh), Some(s.from)),
            None => (mesh, None),
        })
    }

    /// The mesh in the problem's unit of length: scaled once, where it comes
    /// in (D-159). One that has no unit of length, or has one in a problem
    /// without, is refused later.
    fn own_unit(&self, mesh: Arc<PxfObject>) -> Res<Arc<PxfObject>> {
        let new = fem_mesh::in_unit(&mesh, self.ucx.length_unit(), &self.eng.alloc_of("mesh"));
        let new = new.map_err(|e| ErrorObject::new(e.code(), e.to_string()).with_stage("mesh"))?;
        Ok(new.map_or(mesh, Arc::new))
    }

    /// The mesh in the kernel's node ordering and in the problem's unit:
    /// converted once, where it comes in (D-017).
    pub(super) fn own_ordering(&self, mesh: Arc<PxfObject>, m: &SlotUse) -> Res<Arc<PxfObject>> {
        let mesh = self.own_unit(mesh)?;
        let from = mesh.meta()["node_ordering"].as_str().unwrap_or("pxf-1");
        match from {
            "pxf-1" => Ok(mesh),
            _ => self
                .pipe
                .orderings
                .convert(
                    &mesh,
                    from,
                    "pxf-1",
                    &self.pipe.cells,
                    &self.eng.alloc_of("mesh"),
                )
                .map(Arc::new)
                .map_err(|e| {
                    ErrorObject::new(e.code(), e.to_string())
                        .with_stage("mesh")
                        .with_module(m.record.id.as_str())
                }),
        }
    }

    /// Stage mesh_transform: one module over the mesh (D-097).
    pub(super) fn transform(&mut self, m: &SlotUse) -> Res<Flow> {
        // It stays in place until there is a new one: a fallback may need it.
        let mesh = self.mesh.clone().ok_or_else(|| not_yet("the mesh"))?;
        let id = self
            .host
            .start(&m.module_ref, &m.slot, Value::Object(m.params.clone()))?;
        let given = self.built_in_cells(mesh.clone(), m)?;
        let mut spec = CallSpec::run("apply").input("mesh", given);
        // Only the module of `[adapt]` runs while there is an estimate.
        if let Some(i) = self.error_field()? {
            spec = spec.input("indicator", i);
        }
        spec.stage = Some(fem_ids::StageId::new("mesh_transform"));
        let out = self.host.call(id, spec)?;
        let new = mesh_output(&out, m, "mesh_transform")?;
        check_transform(m, &mesh, &new, out.output("parent"))
            .map_err(|e| self.host.save_bad("mesh", &new, e))?;
        let own = rename_cells(
            &new,
            Rename::LikeIn(&mesh),
            &self.pipe.cells,
            &self.eng.alloc_of("mesh"),
        );
        let own = own.map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        let own = self.own_unit(own.map_or(new.clone(), Arc::new))?;
        let (own, order) = self.like_polygons(own)?;
        let parent = out.output("parent").zip(Some(order.as_deref()));
        self.refined(&mesh, &new, parent, out.output("constraints"))?;
        self.mesh = Some(own);
        Ok(Flow::Next)
    }

    /// Files for ParaView have the values at the mesh nodes, and those of a
    /// higher degree are not in them.
    fn nodes_only(&mut self, mesh: &Mesh) {
        let orders = mesh.blocks().iter().map(|b| match b {
            fem_mesh::CellBlock::Fixed { order, .. } => *order,
            fem_mesh::CellBlock::Poly { .. } => 1,
        });
        let order = orders.min().unwrap_or(1);
        for f in &self.forms.fields {
            let at = format!("fields.{}.space.degree", f.name);
            let said = self
                .d
                .list
                .0
                .iter()
                .any(|x| x.path == at && x.code == warnings::OUTPUT_NODES_ONLY);
            if self.pipe.writers.is_empty() || f.degree <= order || said {
                continue;
            }
            let m = format!(
                "the ParaView file shows {} at the mesh nodes only: its degree is {}, that of the mesh {order}",
                f.name, f.degree
            );
            let x = self.d.note(warnings::OUTPUT_NODES_ONLY, &at, m);
            x.help = Some(
                "the results are not less exact, and results.h5 has all of them; to see more in the picture take more cells, or cells of a higher order"
                    .into(),
            );
        }
    }

    /// The forms once more, on the mesh's real dimensions: the one call
    /// back into fem-plan.
    pub(super) fn relower(&mut self) -> Res<Flow> {
        let obj = self.mesh.as_ref().ok_or_else(|| not_yet("the mesh"))?;
        let mesh = Mesh::from_pxf(
            PxfObject::assemble(obj.header().clone(), obj.arrays().clone())
                .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?,
            &self.pipe.cells,
        )
        .map_err(|e| {
            let e = ErrorObject::new(e.code(), e.to_string()).with_stage("mesh");
            let e = self.host.save_bad("mesh", obj, e);
            let span = self.pipe.spans.first().map(|s| &s.slot);
            match self.pipe.mesher.as_ref().or(span) {
                Some(m) => e.with_module(m.record.id.as_str()),
                None => e,
            }
        })?;
        let mesh = Arc::new(mesh);
        self.stats.insert("cells", json!(mesh.num_cells()));
        let facts = Facts::of_mesh(&mesh);
        if let Some((msg, hint)) = facts.other_unit(&self.ucx) {
            if self.ucx.check == fem_plan::units::Check::Error {
                let e = ErrorObject::new(codes::UNITS_MISMATCH, msg).with_stage("mesh");
                return Err(e.with_hint(hint));
            }
            self.host
                .warn(ErrorObject::new(warnings::UNITS_MISMATCH, msg));
        }
        let mut unnoted = Diags::default();
        let real = lower::field_defs(
            &self.problem.doc,
            &self.pipe.uses(),
            &self.ucx,
            mesh.gdim,
            &mut unnoted,
        );
        for (planned, real) in self.forms.fields.iter().zip(&real.unknowns) {
            if planned.ncomp != real.ncomp {
                self.d.error(
                    codes::PLAN_PROBLEM,
                    &format!("fields.{}", planned.name),
                    format!(
                        "the mesh is in {} dimensions but the problem was planned with {}; \
                         write components = {}",
                        mesh.gdim,
                        counted(planned.ncomp, "component"),
                        real.ncomp
                    ),
                );
            }
        }
        if self.pipe.solver().is_some() {
            self.nodal_fields(&mesh)?;
        }
        let forms = lower::lower(
            &self.problem.doc,
            &self.ucx,
            &self.forms.given(),
            &self.forms.coeffs,
            &self.names,
            mesh.dim,
            mesh.gdim,
            &mut self.d,
        );
        if let Some(f) = &forms {
            facts.regions(&self.problem.doc, &self.pipe, (f, &self.ucx), &mut self.d);
        }
        facts.points(&self.pipe, &self.ucx, &mut self.d);
        self.nodes_only(&mesh);
        let fields = self.forms.fields.len();
        self.build = Build {
            mesh: Some(mesh),
            forms,
            modules: vec![SpaceModules::default(); fields],
            spaces: vec![None; fields],
            ..Build::default()
        };
        Ok(self.checked())
    }

    /// The run ends as a failed plan once there are plan errors.
    fn checked(&self) -> Flow {
        match self.d.has_errors() {
            true => Flow::Stop(Status::PlanFailed),
            false => Flow::Next,
        }
    }

    /// The messages of a pool task that called the module `u`. Errors are
    /// the node's own as long as another module can take over.
    fn note_of(&mut self, u: &SlotUse, d: Diags) -> Res<Flow> {
        let first = d.of(fem_schema::Severity::Error).next();
        match first {
            Some(x) if !u.fallback.is_empty() => {
                let m = match x.path.as_str() {
                    "" => x.message.clone(),
                    at => format!("{} (at {at})", x.message),
                };
                let e = ErrorObject::new(x.code, m);
                Err(e.with_module(u.record.id.as_str()).with_stage(u.stage))
            }
            _ => Ok(self.note(d)),
        }
    }

    /// Takes over the messages of a pool task.
    fn note(&mut self, d: Diags) -> Flow {
        for x in d.list.0 {
            self.d.list.push(x);
        }
        self.d.sift();
        self.checked()
    }

    /// The field whose space names this module, by its place.
    fn field_of(&self, u: &SlotUse) -> Res<usize> {
        let is = |f: &lower::FieldDef| {
            let s = self.pipe.spaces.get(&f.name);
            s.is_some_and(|s| s.uses().any(|x| x.slot == u.slot))
        };
        let i = self.forms.fields.iter().position(is);
        i.ok_or_else(|| not_yet(&u.slot))
    }

    pub(super) fn element_module(&mut self, u: &SlotUse) -> Res<Flow> {
        let i = self.field_of(u)?;
        let mesh = self
            .build
            .mesh
            .as_ref()
            .ok_or_else(|| not_yet("the mesh"))?;
        let e = crate::plugs::elements(&self.host, u, &self.forms.fields[i], mesh)?;
        self.build.modules[i].elements = Some(e);
        Ok(Flow::Next)
    }

    /// Starts the module; assembly asks it for each rule once.
    pub(super) fn quadrature_module(&mut self, u: &SlotUse) -> Res<Flow> {
        let rules = crate::plugs::rules(&self.host, u, self.build.mesh.as_deref())?;
        let of = |n: &String| {
            self.pipe
                .spaces
                .get(n)
                .is_some_and(|s| s.uses().any(|x| x.slot == u.slot))
        };
        match self.forms.points.iter().find(|p| of(&p.name)) {
            Some(p) => {
                self.build.points.insert(p.name.clone(), rules);
            }
            None => {
                let i = self.field_of(u)?;
                self.build.modules[i].rules = Some(rules);
            }
        }
        Ok(Flow::Next)
    }

    /// The elements of every field and the topology they, the boundary
    /// conditions and the integrals ask for: reserved in the budget, then
    /// built before anything uses it (D-077).
    pub(super) fn topology(&mut self) -> Res<Work<Run>> {
        let mesh = self.build.mesh.clone().ok_or_else(|| not_yet("the mesh"))?;
        if !self.pipe.cell_rules.is_empty() {
            let mut own = std::collections::HashMap::new();
            for (cell, u) in &self.pipe.cell_rules {
                own.insert(cell.clone(), crate::plugs::rules(&self.host, u, None)?);
            }
            let all: Arc<dyn fem_assembly::RuleSource> = Arc::new(crate::plugs::CellRules { own });
            for m in &mut self.build.modules {
                m.rules.get_or_insert_with(|| all.clone());
            }
            for p in &self.forms.points {
                let own = self.build.points.entry(p.name.clone());
                own.or_insert_with(|| all.clone());
            }
        }
        for (def, m) in self.forms.fields.iter().zip(&mut self.build.modules) {
            m.elements = system::elements(&mesh, def, m, &mut self.d);
        }
        if self.d.has_errors() {
            return Ok(Work::here(|r: &mut Run| Ok(r.checked())));
        }
        let modules = self.build.modules.iter();
        let elements: Vec<_> = modules.filter_map(|m| m.elements.clone()).collect();
        let mut needs = match self.problem.settings.topology_declared {
            true => system::topology_needs(&mesh, &elements, &self.forms, &self.problem.doc),
            // Built where it is first used (`[mesh] topology`).
            false => fem_mesh::TopologyNeeds::default(),
        };
        // The modules get these from the kernel, so they are shared.
        let mut shared = false;
        for m in self.pipe.spaces.values() {
            let Some(u) = &m.function_space else { continue };
            let own = fem_host::space::topology_needs(&u.record, mesh.dim)?;
            shared |= !own.pairs.is_empty();
            if self.problem.settings.topology_declared {
                needs.merge(own);
            }
        }
        let failed = |e: fem_mesh::MeshError| ErrorObject::new(e.code(), e.to_string());
        let bytes = needs.bytes(&mesh).map_err(failed)?;
        let over = move |e: fem_store::StoreError| {
            let m = format!("the mesh topology needs up to {bytes} bytes: {e}");
            ErrorObject::new(codes::PLAN_BUDGET, m).with_hint("raise --mem or [memory] budget")
        };
        let mut promise = self.eng.with_store_ctx("topology", move |st, ctx| {
            st.make_room(ctx, bytes).map_err(over)?;
            st.reserve(bytes, Owner::Kernel("topology")).map_err(over)
        })?;
        let alloc = self.eng.alloc.clone();
        Ok(Work::pool(
            move |ctx| {
                let t = Topology::with_allocator(mesh, alloc, shared);
                t.build_declared(ctx, &needs).map_err(failed)?;
                // From here on the tables themselves count.
                promise.claim(bytes);
                Ok(Arc::new(t))
            },
            |r: &mut Run, t| {
                let bytes = t.plain_bytes() as u64;
                let keys = r.eng.store().reserve(bytes, Owner::Kernel("topology"));
                r.build.keys = Some(keys.map_err(store_err)?);
                r.build.topology = Some(t);
                Ok(Flow::Next)
            },
        ))
    }

    /// The space of one field from its function_space module (D-060).
    pub(super) fn space_module(&mut self, u: &SlotUse) -> Res<Work<Run>> {
        let def = self.forms.fields[self.field_of(u)?].clone();
        let id = self
            .host
            .start(&u.module_ref, &u.slot, Value::Object(u.params.clone()))?;
        let b = fem_host::space::ModuleSpace::new(self.host.clone(), id, def.ncomp, def.unit);
        self.space(&def.name, Some((u.clone(), Arc::new(b))))
    }

    /// The space of one field, by the kernel's own builder or another.
    pub(super) fn space(
        &mut self,
        field: &str,
        module: Option<(SlotUse, Arc<dyn fem_space::SpaceBuilder>)>,
    ) -> Res<Work<Run>> {
        let (own, builder) = module.unzip();
        let builder = builder.unwrap_or_else(|| {
            let renumber = self.problem.settings.renumber;
            Arc::new(system::builder(renumber))
        });
        let fields = &self.forms.fields;
        let i = fields.iter().position(|f| f.name == field);
        let i = i.ok_or_else(|| not_yet(field))?;
        let b = &self.build;
        let topo = b.topology.clone().ok_or_else(|| not_yet("the topology"))?;
        let elements = b.modules[i].elements.clone();
        let elements = elements.ok_or_else(|| not_yet("an element"))?;
        let def = fields[i].clone();
        Ok(Work::pool(
            move |ctx| {
                let mut d = Diags::default();
                let s = system::space(ctx, &topo, elements, builder, &def, &mut d);
                Ok((s, d))
            },
            move |r: &mut Run, (s, d)| {
                let flow = match &own {
                    Some(u) => r.note_of(u, d)?,
                    None => r.note(d),
                };
                r.build.spaces[i] = s;
                Ok(flow)
            },
        ))
    }

    /// The fields with their spaces, once all are there.
    pub(super) fn field_spaces(&self) -> Vec<FieldSpace> {
        let spaces = self.build.spaces.iter().flatten().cloned().collect();
        system::join_spaces(&self.forms.fields, spaces, &self.build.modules)
    }

    fn clock(&self) -> Clock {
        let t = self.times.as_ref();
        Clock {
            start: t.map_or(0.0, |t| t.start),
            dt: t.map_or(0.0, |t| t.dt0),
        }
    }

    /// A bc module's first answer (D-097).
    pub(super) fn bc_module(&mut self, u: &SlotUse) -> Res<Work<Run>> {
        let doc = &self.problem.doc;
        let is = |k: &usize| u.slot == format!("bc[{k}]");
        let k = (0..doc.bc.len()).find(is);
        let k = k.ok_or_else(|| not_yet(&u.slot))?;
        let id = self
            .host
            .start(&u.module_ref, &u.slot, Value::Object(u.params.clone()))?;
        let mesh = self.build.mesh.clone().ok_or_else(|| not_yet("the mesh"))?;
        let (fields, bc, u) = (self.field_spaces(), doc.bc[k].clone(), u.clone());
        let own = u.clone();
        let (who, clock) = ((self.host.clone(), id), self.clock());
        Ok(Work::pool(
            move |ctx| {
                let mut d = Diags::default();
                let c = conditions::module(ctx, &mesh, &fields, &bc, who, &u, clock, &mut d);
                Ok((c, d))
            },
            move |r: &mut Run, (c, d)| {
                let flow = r.note_of(&own, d)?;
                r.build.bcs.extend(c.map(|c| (k, c)));
                Ok(flow)
            },
        ))
    }

    /// Everything the dofs are held to.
    pub(super) fn constraints(&mut self) -> Work<Run> {
        let mut modules = std::mem::take(&mut self.build.bcs);
        let start = self.clock().start;
        let (mesh, fields) = (self.build.mesh.clone(), self.field_spaces());
        let (problem, ucx) = (self.problem.clone(), self.ucx.clone());
        let tied = self.adapting.constraints.clone();
        Work::pool(
            move |ctx| {
                let mesh = mesh.ok_or_else(|| not_yet("the mesh"))?;
                let mut d = Diags::default();
                let mut list = Vec::new();
                for (k, bc) in problem.doc.bc.iter().enumerate() {
                    list.extend(match bc.use_ {
                        Some(_) => modules.remove(&k),
                        None => conditions::given(ctx, &mesh, &fields, (bc, k), &ucx, &mut d),
                    });
                }
                list.extend(conditions::tables(
                    ctx,
                    &mesh,
                    &fields,
                    &problem.doc,
                    &mut d,
                ));
                if let Some(c) = tied {
                    list.extend(conditions::of_mesh(&mesh, &fields, &c, &mut d)?);
                }
                let c = match d.has_errors() {
                    true => Conditions::default(),
                    false => Conditions::new(list, &fields, start)?,
                };
                for s in c.shared() {
                    let bc = &problem.doc.bc;
                    let on = |k: usize| bc[k].on.tags().join(" and ");
                    let place = |k: usize| match problem.sources.place_of(&format!("bc[{k}]")) {
                        Some(p) => format!("[[bc]] on {} ({p})", on(k)),
                        None => format!("[[bc]] on {}", on(k)),
                    };
                    let (a, b) = s.tables;
                    let more = match s.dofs {
                        1 => String::new(),
                        n => format!(", the first of {n} unknowns"),
                    };
                    let m = format!(
                        "two conditions meet at {}{more}: {} is {} there in the {}, and {} in the {}; the first one counts",
                        point(&s.at, mesh.gdim),
                        fields[s.field].def.name,
                        number(s.values.0),
                        place(a),
                        number(s.values.1),
                        place(b),
                    );
                    d.warn(warnings::BC_SHARED, &format!("bc[{b}]"), m).help = Some(
                        "put the table that must count first, or give both the same value there"
                            .into(),
                    );
                }
                Ok((c, d))
            },
            |r: &mut Run, (c, d)| {
                r.build.conditions = Some(c);
                Ok(r.note(d))
            },
        )
    }

    /// The operators as kernels.
    pub(super) fn kernels(&mut self) -> Res<Work<Run>> {
        let module = self.pipe.formulation.as_ref();
        let module = module
            .map(|u| {
                let params = Value::Object(u.params.clone());
                self.host.start(&u.module_ref, &u.slot, params)
            })
            .transpose()?;
        let (mesh, fields) = (self.build.mesh.clone(), self.field_spaces());
        let (forms, host) = (self.build.forms.clone(), self.host.clone());
        Ok(Work::pool(
            move |_| {
                let mesh = mesh.ok_or_else(|| not_yet("the mesh"))?;
                let forms = forms.ok_or_else(|| not_yet("the form"))?;
                let mut d = Diags::default();
                let mut ops = Operators::new(&mesh, &fields, &forms, Some(&host), &mut d);
                if let (Some(o), Some(id), Some(m)) = (&mut ops, module, &forms.module) {
                    o.use_module(&host, id, &mesh, &forms, m);
                }
                Ok((ops, d))
            },
            |r: &mut Run, (ops, d)| {
                r.build.operators = ops;
                Ok(r.note(d))
            },
        ))
    }

    /// The assembly plans, the pattern, and room for the solve.
    pub(super) fn plans(&mut self) -> Work<Run> {
        let fields = self.field_spaces();
        let b = std::mem::take(&mut self.build);
        let store = self.eng.store.clone();
        Work::pool(
            move |ctx| {
                let mesh = b.mesh.ok_or_else(|| not_yet("the mesh"))?;
                let forms = b.forms.ok_or_else(|| not_yet("the form"))?;
                let held = b.conditions.ok_or_else(|| not_yet("the constraints"))?;
                let ops = b.operators.ok_or_else(|| not_yet("the kernels"))?;
                let mut d = Diags::default();
                let s = System::new(ctx, &store, mesh.clone(), fields, forms, held, ops, &mut d);
                let s = s.map(|s| s.with_points(&mesh, &b.points, &mut d));
                Ok((s, d))
            },
            |r: &mut Run, (s, d)| {
                let flow = r.note(d);
                match (s, flow) {
                    (Some(s), Flow::Next) => r.reserve(s),
                    (_, Flow::Next) => Ok(Flow::Stop(Status::PlanFailed)),
                    (_, stop) => Ok(stop),
                }
            },
        )
    }

    /// Has the kernels compiled (D-030).
    pub(super) fn compile(&mut self, u: &SlotUse) -> Res<Work<Run>> {
        let id = self
            .host
            .start(&u.module_ref, &u.slot, Value::Object(u.params.clone()))?;
        let c = crate::compile::Compiler::new(
            self.host.clone(),
            id,
            u.record.clone(),
            Value::Object(u.params.clone()),
            self.eng.clone(),
            self.folder
                .path("modules")
                .join("form_compiler")
                .join("kernels"),
        );
        let sys = self
            .eng
            .sys
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let sys = sys.ok_or_else(|| not_yet("the system"))?;
        let mut sys = Arc::into_inner(sys).ok_or_else(|| not_yet("the system for itself"))?;
        Ok(Work::pool(
            move |_| {
                let n = sys.compile(&c)?;
                Ok((sys, n))
            },
            |r: &mut Run, (sys, n)| {
                let kernels = json!({
                    "compiled": n.compiled, "cached": n.cached, "reference": n.reference,
                });
                r.stats.insert("compiled_kernels", kernels);
                *r.eng.sys.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(sys));
                Ok(Flow::Next)
            },
        ))
    }

    /// Reserves what the solve needs (D-055) and hands the system to the
    /// services.
    fn reserve(&mut self, mut sys: System) -> Res<Flow> {
        self.stats.insert("dofs", json!(sys.n()));
        self.stats.insert("nnz", json!(sys.pattern.nnz()));
        // A time loop also stores the matrices it applies in every step.
        let kept = match sys.forms.stepped() {
            true => sys.named.len() as u64 * (sys.pattern.nnz() as u64 * 12),
            false => 0,
        };
        // The pattern's values, a few vectors and the scratch of the
        // largest plan must fit next to what is live.
        let scratch = sys.plans.values().map(|p| p.scratch as u64).max();
        let need = sys.pattern.nnz() as u64 * 8 * 2 + sys.n() as u64 * 8 * 8 + scratch.unwrap_or(0);
        let need = match sys.is_whole() {
            true => need + sys.pattern.nnz() as u64 * 8 * 2,
            false => need,
        };
        {
            let mut st = self.eng.store();
            // Without room for the stored matrices they are applied
            // matrix-free (D-089): slower, but the run goes on.
            sys.keep_named = st.reserve(need + kept, Owner::Kernel("solve")).is_ok();
            if sys.forms.stepped() {
                self.stats.insert("stored_matrices", json!(sys.keep_named));
            }
            if !sys.keep_named && kept > 0 {
                tracing::warn!(
                    target: "plan", bytes = kept,
                    "the matrices of the time problem do not fit the memory budget; they are integrated again in every step, which is slower (raise --mem or [memory] budget)"
                );
            }
            match st.reserve(need, Owner::Kernel("solve")) {
                Ok(r) => drop(r),
                Err(e) => {
                    return Err(ErrorObject::new(
                        codes::PLAN_BUDGET,
                        format!(
                            "the solve needs about {need} bytes, which does not fit the budget: {e}"
                        ),
                    )
                    .with_hint("raise --mem or [memory] budget"));
                }
            }
        }
        self.open_points(&sys)?;
        self.eng.forget_aux();
        *self.eng.sys.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(sys));
        Ok(Flow::Next)
    }
}

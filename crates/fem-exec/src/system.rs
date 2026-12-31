//! The discretized system, built right after meshing: mesh, one space per
//! field, Dirichlet constraints, reference kernels per measure, assembly
//! plans and one sparsity pattern (D-030, D-090, LLD 12). The core.*
//! services and the stationary solve assemble through it.
//!
//! The dofs of the fields are numbered one field after the other; inside a
//! field the components of a node are neighbours (D-083).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

use fem_assembly::{
    AssemblyPlan, Block, CoeffSource, CsrMatrix, Integral, Pattern, Place, PointFn, RuleSource,
    apply_action, assemble_matrix, assemble_vector, facet_needs, fold_vector, system_sparsity,
};
use fem_form::{
    CoefSource, ExprId, GeomNeeds, GeomQty, Graph, LocalKernel, MeasureKind, NodeKind, OutKind,
    RefKernel, WeakForm, derivative,
};
use fem_host::formulation::{FormulationInfo, ModuleKernel};
use fem_ids::codes;
use fem_mesh::{Mesh, Topology, TopologyNeeds};
use fem_plan::formulation::ModuleForm;
use fem_runtime::TaskCtx;
use fem_schema::ErrorObject;
use fem_schema::generated::problem::ProblemFile;
use fem_space::{Constraints, DefaultSpace, Element, FunctionSpace, SpaceBuilder};
use fem_units::Unit;

use fem_plan::diag::Diags;
use fem_plan::lower::{FieldDef, Forms};
use fem_plan::units::Val;

use crate::conditions::Conditions;
use crate::files::Data;
use crate::points::{Held, Writer};
use crate::whole::Whole;

type Res<T> = Result<T, ErrorObject>;

/// A point function that can move to a worker thread.
type SendFn = dyn Fn(&[f64], f64, &mut [f64]) + Send + Sync;

pub(crate) fn asm(e: fem_assembly::AssemblyError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string()).with_stage("assemble")
}

pub(crate) fn frm_space(e: fem_space::SpaceError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

pub(crate) fn frm(e: fem_form::FormError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string()).with_stage("local_forms")
}

/// What the `[fields.*].space` modules provide for one field; empty = the
/// kernel's Lagrange elements and Gauss rules.
#[derive(Clone, Default)]
pub struct SpaceModules {
    /// One element per cell block.
    pub elements: Option<Vec<Arc<dyn Element>>>,
    /// Quadrature rules.
    pub rules: Option<Arc<dyn RuleSource>>,
}

impl std::fmt::Debug for SpaceModules {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpaceModules")
            .field("elements", &self.elements)
            .field("rules", &self.rules.is_some())
            .finish()
    }
}

/// One unknown field: its space and its range of system dofs.
#[derive(Clone)]
pub struct FieldSpace {
    /// Name, components, degree and unit.
    pub def: FieldDef,
    /// Its space.
    pub space: Arc<FunctionSpace>,
    /// Its first system dof.
    pub start: usize,
    rules: Option<Arc<dyn RuleSource>>,
}

impl FieldSpace {
    /// Its quadrature module when there are cells the kernel has no rules
    /// for (D-042).
    pub fn foreign_rules(&self) -> Option<Arc<dyn RuleSource>> {
        let foreign =
            |c: &fem_mesh::RefCell| fem_assembly::quadrature::rule(c.shape(), 1).is_none();
        let mut cells = self
            .space
            .mesh()
            .blocks()
            .iter()
            .filter_map(|b| b.refcell());
        self.rules.clone().filter(|_| cells.any(|c| foreign(c)))
    }

    /// Its system dofs.
    pub fn range(&self) -> Range<usize> {
        self.start..self.start + self.space.num_dofs()
    }
}

/// Which facets or cells an assembly plan covers, for one test field.
pub type PlanKey = (usize, MeasureKind, Vec<i32>);

/// One part of an operator: the terms with one test field, one trial field
/// and one measure, one kernel.
pub struct Part {
    /// Test field, measure kind and tags.
    pub key: PlanKey,
    /// Trial field (matrices only).
    pub trial: Option<usize>,
    /// Its terms.
    pub form: WeakForm,
    /// The unknown fields in them, the test field included.
    pub fields: BTreeSet<usize>,
    /// They have the position `x`.
    pub x: bool,
    /// The kernel.
    pub kernel: RefKernel,
    /// What the form compiler made of it, by cell block (D-030).
    pub compiled: Vec<Option<Arc<dyn LocalKernel>>>,
}

/// An operator: a matrix or vector form split into parts.
pub struct Op {
    /// Its parts.
    pub parts: Vec<Part>,
    /// Matrix or vector.
    pub out: OutKind,
    /// The term it is to a module that assembles it as a whole.
    pub whole: Option<&'static str>,
}

/// Plans and pattern without constraints, for unfolded matrices.
struct Unfolded {
    plans: BTreeMap<PlanKey, AssemblyPlan>,
    pattern: Arc<Pattern>,
}

/// Everything the solve stage assembles with.
pub struct System {
    /// The mesh.
    pub mesh: Arc<Mesh>,
    /// The unknowns.
    pub fields: Vec<FieldSpace>,
    /// The lowered forms (re-lowered for the mesh's dimensions).
    pub forms: Forms,
    /// Boundary conditions and links between dofs.
    pub conditions: Conditions,
    /// Plans by test field and measure.
    pub plans: BTreeMap<PlanKey, AssemblyPlan>,
    /// One pattern for every matrix (constraints folded, D-090).
    pub pattern: Arc<Pattern>,
    /// Named matrices of the TimeSystem: M, C, K (D-033).
    pub named: BTreeMap<String, Op>,
    /// The whole form as a residual vector (stationary Newton).
    pub residual: Op,
    /// Its Jacobian (stationary Newton).
    pub jacobian: Op,
    /// The rhs part F(t, u) of the TimeSystem, if any.
    pub rhs: Option<Op>,
    /// dF/du, when F depends on u.
    pub rhs_jacobian: Option<Op>,
    /// Coefficient values: constants and functions.
    consts: BTreeMap<String, Vec<f64>>,
    funcs: BTreeMap<String, (usize, Box<SendFn>)>,
    /// Coefficients from files.
    files: BTreeMap<String, Data>,
    unfolded: OnceLock<Unfolded>,
    /// Named matrices whose action was asked for, constraints not applied.
    kept: Mutex<BTreeMap<String, Arc<CsrMatrix>>>,
    /// Whether [`System::named_action`] stores the matrices it applies.
    pub keep_named: bool,
    /// The qp_state fields.
    pub points: Vec<crate::points::PointField>,
    /// The fields kernels write, each with the part that does.
    pub(crate) writers: Vec<Writer>,
    /// The last sum of named matrices, with its terms.
    last_sum: Mutex<Option<(Terms, CsrMatrix)>>,
    /// What the time operators are at the times asked for since the last
    /// accepted step (D-139).
    time_values: Mutex<Vec<(u64, TimeValues)>>,
    /// The formulation module that assembles the global system itself.
    whole: Option<Whole>,
    /// Cells a kernel gets at once, by the memory budget.
    batch: usize,
}

/// Memory and weight of the time operators at one time, by the names the
/// forms know them under.
pub type TimeValues = Arc<BTreeMap<String, Vec<f64>>>;

/// How many times a step may ask for before the oldest is asked again.
const TIMES_KEPT: usize = 4;

/// Coefficient and name of each matrix in a sum.
type Terms = Vec<(f64, String)>;

/// Tags of a measure or a boundary (names from the problem, ints in the
/// mesh), on cells or on facets.
pub(crate) fn tag_ids(mesh: &Mesh, names: &[String], cells: bool) -> Result<Vec<i32>, String> {
    let mut out = Vec::new();
    for n in names {
        match mesh.tags_of(n, cells) {
            t if !t.is_empty() => out.extend(t),
            _ => {
                let known: Vec<&String> = mesh.tag_names(cells).values().collect();
                return Err(format!("tag \"{n}\" is not in the mesh (tags: {known:?})"));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// A tag whose facets are all on the other side of what `kind` means.
pub(crate) fn no_facet(mesh: &Mesh, tag: i32, kind: MeasureKind) -> ErrorObject {
    let name = mesh.tag_names(false).get(&tag).cloned();
    let name = name.unwrap_or_else(|| tag.to_string());
    let (m, hint) = match kind {
        MeasureKind::DS => (
            format!(
                "tag \"{name}\" is on the boundary of the mesh, and dS integrates over facets between two cells"
            ),
            "write ds for the boundary",
        ),
        _ => (
            format!(
                "tag \"{name}\" is inside the mesh: no facet of it is on the boundary, where ds and [[bc]] are"
            ),
            "write dS, with avg or jump, for facets between two cells",
        ),
    };
    let on = &mesh.used_tags()[1];
    let names = on.iter().map(|t| {
        mesh.tag_names(false)
            .get(t)
            .cloned()
            .unwrap_or(t.to_string())
    });
    let all: Vec<String> = names.collect();
    let hint = format!("{hint}; the mesh has tags on the facets {}", all.join(", "));
    ErrorObject::new(codes::PLAN_UNKNOWN_TAG, m).with_hint(hint)
}

/// The test function a term is written with.
fn test_of(g: &Graph, id: ExprId) -> Option<&str> {
    match &g.node(id).kind {
        NodeKind::Test(v) => Some(v),
        _ => g.args(id).into_iter().find_map(|a| test_of(g, a)),
    }
}

/// Splits forms into kernels: by test field and measure, and for matrices
/// by trial field too.
struct Splitter<'a> {
    fields: &'a [FieldSpace],
    mesh: &'a Mesh,
    host: Option<&'a Arc<fem_host::Host>>,
}

impl Splitter<'_> {
    fn field(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|f| f.def.name == name)
    }

    fn add(&self, form: &WeakForm, trial: Option<usize>, parts: &mut Vec<Part>) -> Res<()> {
        let bad = |m: String| ErrorObject::new(codes::PLAN_PROBLEM, m);
        // Terms with other fields may have other rules.
        let split = self.fields.iter().any(|f| f.rules.is_some());
        let of = |t: &fem_form::Term| {
            let has = fem_plan::quadrature::parts(form, t.expr);
            let fields = has.fields.iter().filter_map(|n| self.field(n));
            (fields.collect::<BTreeSet<usize>>(), has.x)
        };
        let mut groups: BTreeMap<(PlanKey, BTreeSet<usize>), Vec<usize>> = BTreeMap::new();
        for (i, t) in form.terms.iter().enumerate() {
            let cells = t.measure.kind == MeasureKind::Dx;
            let tags = tag_ids(self.mesh, &t.measure.tags, cells)
                .map_err(|m| ErrorObject::new(codes::PLAN_UNKNOWN_TAG, m))?;
            let test = test_of(&form.graph, t.expr)
                .and_then(|v| form.test_fields.get(v))
                .and_then(|f| self.field(f))
                .ok_or_else(|| bad(format!("{}: no test function", form.term_text(i))))?;
            let key = (test, t.measure.kind, tags);
            let apart = if split { of(t).0 } else { BTreeSet::new() };
            groups.entry((key, apart)).or_default().push(i);
        }
        let out = if trial.is_some() {
            OutKind::Matrix
        } else {
            OutKind::Vector
        };
        for ((key, _), terms) in groups {
            let mut kernel = RefKernel::new(form, &terms, out).map_err(frm)?;
            for op in kernel.needs().ext_ops.clone() {
                let host = self
                    .host
                    .ok_or_else(|| bad(format!("operator {op} needs a module")))?;
                let eval = fem_host::plugs::ModuleOperator::new(host.clone(), &op)?;
                kernel = kernel.with_op(&op, Arc::new(eval));
            }
            let mut own = form.clone();
            own.terms = terms.iter().map(|&i| form.terms[i].clone()).collect();
            let (mut has, mut x) = (BTreeSet::new(), false);
            for (f, with) in own.terms.iter().map(of) {
                has.extend(f);
                x |= with;
            }
            parts.push(Part {
                key,
                trial,
                form: own,
                fields: has,
                x,
                kernel,
                compiled: vec![],
            });
        }
        Ok(())
    }

    fn vector<'f>(&self, forms: impl IntoIterator<Item = &'f WeakForm>) -> Res<Op> {
        let mut parts = Vec::new();
        for f in forms {
            self.add(f, None, &mut parts)?;
        }
        Ok(Op {
            parts,
            out: OutKind::Vector,
            whole: None,
        })
    }

    /// The derivative of the forms along every field; for bilinear forms
    /// that is the form itself, one block per trial field.
    fn matrix<'f>(&self, forms: impl IntoIterator<Item = &'f WeakForm>) -> Res<Op> {
        let mut parts = Vec::new();
        for f in forms {
            for (j, u) in self.fields.iter().enumerate() {
                let df = derivative(f, &u.def.name).map_err(frm)?;
                self.add(&df, Some(j), &mut parts)?;
            }
        }
        Ok(Op {
            parts,
            out: OutKind::Matrix,
            whole: None,
        })
    }
}

/// Why there is no element on a block without a reference cell.
pub(crate) fn no_element() -> ErrorObject {
    ErrorObject::new(
        codes::PLAN_NOT_SUPPORTED,
        "fields on polyhedra, and on polygons with more than 32 sides, are not supported yet",
    )
}

fn lagrange(mesh: &Mesh, f: &FieldDef, d: &mut Diags) -> Option<Vec<Arc<dyn Element>>> {
    let mut elements: Vec<Arc<dyn Element>> = Vec::new();
    for (b, blk) in mesh.blocks().iter().enumerate() {
        let Some(cell) = blk.refcell() else {
            d.object(
                &no_element().with_detail("cell_block", serde_json::json!(b)),
                "fields",
            );
            return None;
        };
        match fem_space::nodal(cell.clone(), f.degree, f.ncomp) {
            Ok(l) => elements.push(l),
            Err(e) => {
                let at = format!("fields.{}.space.degree", f.name);
                d.error(e.code(), &at, e.to_string());
                return None;
            }
        }
    }
    Some(elements)
}

/// The elements of a field on every cell block: its element module's, else
/// Lagrange elements of its degree.
pub fn elements(mesh: &Mesh, def: &FieldDef, m: &SpaceModules, d: &mut Diags) -> Option<Elements> {
    match &m.elements {
        Some(e) => Some(e.clone()),
        None => lagrange(mesh, def, d),
    }
}

/// One element per cell block.
pub type Elements = Vec<Arc<dyn Element>>;

/// The spaces of the fields, one after the other in the system.
pub fn join_spaces(
    defs: &[FieldDef],
    spaces: Vec<Arc<FunctionSpace>>,
    modules: &[SpaceModules],
) -> Vec<FieldSpace> {
    let mut start = 0;
    let mut out = Vec::new();
    for ((def, space), m) in defs.iter().zip(spaces).zip(modules) {
        let n = space.num_dofs();
        out.push(FieldSpace {
            def: def.clone(),
            space,
            start,
            rules: m.rules.clone(),
        });
        start += n;
    }
    out
}

/// The kernel's own space builder; `renumber`: for a small bandwidth
/// (D-083).
pub(crate) fn builder(renumber: bool) -> DefaultSpace {
    DefaultSpace { renumber }
}

/// The topology the spaces, the boundary conditions and the integrals over
/// facets ask for (D-077).
pub fn topology_needs(
    mesh: &Mesh,
    elements: &[Elements],
    forms: &Forms,
    doc: &ProblemFile,
) -> TopologyNeeds {
    let mut needs = TopologyNeeds::default();
    for e in elements {
        needs.merge(builder(false).needs(mesh, e));
    }
    for m in forms.measures().filter(|m| m.kind != MeasureKind::Dx) {
        needs.merge(facet_needs(mesh.dim, !m.tags.is_empty()));
    }
    if !doc.bc.is_empty() || !doc.constraint.is_empty() {
        needs.merge(facet_needs(mesh.dim, true));
    }
    needs
}

/// The space of one field.
pub fn space(
    ctx: &TaskCtx,
    topo: &Arc<Topology>,
    elements: Elements,
    builder: Arc<dyn SpaceBuilder>,
    def: &FieldDef,
    d: &mut Diags,
) -> Option<Arc<FunctionSpace>> {
    match FunctionSpace::build(ctx, topo.clone(), elements, builder, def.unit) {
        Ok(s) => Some(Arc::new(s)),
        Err(e) => {
            d.error(e.code(), &format!("fields.{}", def.name), e.to_string());
            None
        }
    }
}

/// The operators of the problem, split into kernels.
#[derive(Debug)]
pub struct Operators {
    named: BTreeMap<String, Op>,
    residual: Op,
    jacobian: Op,
    rhs: Option<Op>,
    rhs_jacobian: Option<Op>,
    /// The module that assembles the global system itself.
    whole: Option<(Arc<fem_host::Host>, fem_host::host::InstanceId, String)>,
}

impl Operators {
    /// Splits the forms; `None` after errors.
    pub fn new(
        mesh: &Mesh,
        fields: &[FieldSpace],
        forms: &Forms,
        host: Option<&Arc<fem_host::Host>>,
        d: &mut Diags,
    ) -> Option<Operators> {
        let split = Splitter { fields, mesh, host };
        let mut fail = |r: Res<Op>| match r {
            Ok(op) => Some(op),
            Err(e) => {
                d.object(&e, "equations.weak_form");
                None
            }
        };
        let empty = |out| Op {
            parts: vec![],
            out,
            whole: None,
        };
        let mut named = BTreeMap::new();
        for &order in &forms.orders {
            let atoms = forms.eqs.iter().flat_map(|e| &e.time.atoms);
            let of = atoms.filter(|a| a.order == order).map(|a| &a.form);
            if let Some(op) = fail(split.matrix(of)) {
                named.insert(forms.op_name(order), op);
            }
        }
        for (x, name) in forms.densities() {
            let Some(name) = name.filter(|n| !named.contains_key(n)) else {
                continue;
            };
            if let Some(op) = fail(split.matrix([&x.form])) {
                named.insert(name, op);
            }
        }
        let whole = || forms.eqs.iter().map(|e| &e.form);
        let (residual, jacobian) = if forms.transient() {
            (empty(OutKind::Vector), empty(OutKind::Matrix))
        } else {
            (fail(split.vector(whole()))?, fail(split.matrix(whole()))?)
        };
        let rest: Vec<&WeakForm> = forms
            .eqs
            .iter()
            .filter_map(|e| e.time.rhs.as_ref())
            .collect();
        let rhs = match rest.is_empty() {
            true => None,
            false => fail(split.vector(rest.iter().copied())),
        };
        let rhs_jacobian = match forms.nonlinear {
            true => fail(split.matrix(rest.iter().copied())),
            false => None,
        };
        (!d.has_errors()).then_some(Operators {
            named,
            residual,
            jacobian,
            rhs,
            rhs_jacobian,
            whole: None,
        })
    }
}

impl Operators {
    /// Has the formulation module compute every integral (D-134).
    pub fn use_module(
        &mut self,
        host: &Arc<fem_host::Host>,
        id: fem_host::host::InstanceId,
        mesh: &Mesh,
        forms: &Forms,
        m: &ModuleForm,
    ) {
        let units = forms.fields.iter().map(|f| (f.name.clone(), f.unit));
        let units = units.chain(forms.points.iter().map(|p| (p.name.clone(), p.unit)));
        let coeffs = forms.coeffs.iter();
        let units = units.chain(coeffs.map(|(n, (_, v))| (n.clone(), v[0].unit())));
        let files = forms.tables.iter().map(|(n, f)| (n.clone(), f.unit));
        let hidden = ModuleForm::fillers(&forms.fields, mesh.gdim.into());
        let hidden = hidden.into_iter().map(|(n, _)| n).collect();
        let info = Arc::new(FormulationInfo {
            units: units.chain(files).collect(),
            points: forms.points.iter().map(|p| p.name.clone()).collect(),
            hidden,
            writes: forms.written().map(|p| (p.name.clone(), p.ncomp)).collect(),
            length: mesh.length_unit(),
            action: m.action,
            symmetric: m.symmetric,
            turns: fem_host::formulation::Turns::default(),
        });
        if m.whole {
            self.whole = Some((host.clone(), id, m.label.clone()));
        }
        let set = |op: &mut Op, term: &'static str| {
            if m.whole {
                op.whole = Some(term);
                return;
            }
            for p in &mut op.parts {
                let facets = p.kernel.needs().measure != MeasureKind::Dx;
                p.kernel.need_geometry(GeomNeeds {
                    x: true,
                    normal: facets,
                    h: facets,
                });
                let cells = mesh.blocks().iter().enumerate();
                let of = |(b, c): (usize, &fem_mesh::CellBlock)| {
                    let at = (b, c.refcell()?.name.clone());
                    let needs = p.kernel.needs().clone();
                    let (host, info) = (host.clone(), info.clone());
                    let label = m.label.clone();
                    let k = ModuleKernel::new(host, id, label, info, needs, term.into(), at);
                    Some(Arc::new(k) as Arc<dyn LocalKernel>)
                };
                p.compiled = cells.map(of).collect();
            }
        };
        for &order in &forms.orders {
            let term = match order {
                2.0 => "dt2",
                1.0 => "dt",
                _ => "linear",
            };
            if let Some(op) = self.named.get_mut(&forms.op_name(order)) {
                set(op, term);
            }
        }
        let rest = [&mut self.residual, &mut self.jacobian].into_iter();
        let rest = rest.chain(self.rhs.iter_mut());
        for op in rest.chain(self.rhs_jacobian.iter_mut()) {
            set(op, "rest");
        }
    }

    /// For a system that a module solved: nothing to assemble.
    pub fn none() -> Operators {
        let empty = |out| Op {
            parts: vec![],
            out,
            whole: None,
        };
        Operators {
            named: BTreeMap::new(),
            residual: empty(OutKind::Vector),
            jacobian: empty(OutKind::Matrix),
            rhs: None,
            rhs_jacobian: None,
            whole: None,
        }
    }
}

impl System {
    /// Puts the parts together: the assembly plans and the pattern of
    /// every matrix. Errors are plan-time errors that needed the mesh.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &TaskCtx,
        store: &Mutex<fem_store::Store>,
        mesh: Arc<Mesh>,
        fields: Vec<FieldSpace>,
        forms: Forms,
        conditions: Conditions,
        ops: Operators,
        d: &mut Diags,
    ) -> Option<System> {
        let budget = {
            let st = store.lock().unwrap_or_else(|e| e.into_inner());
            st.budget().limit()
        };
        let sizes = fields.iter().map(|f| {
            let all = f.space.elements().iter();
            all.map(|e| e.ndofs() * e.block_size()).max().unwrap_or(0)
        });
        let mut sys = System {
            batch: fem_assembly::batch_for(
                budget,
                sizes.max().unwrap_or(0),
                forms.module.as_ref().map_or(0, |m| m.block),
            ),
            mesh,
            fields,
            forms,
            conditions,
            plans: BTreeMap::new(),
            pattern: Arc::new(Pattern {
                rows: 0,
                cols: 0,
                indptr: vec![0],
                indices: vec![],
                key: fem_ids::Hash256([0; 32]),
            }),
            named: ops.named,
            residual: ops.residual,
            jacobian: ops.jacobian,
            rhs: ops.rhs,
            rhs_jacobian: ops.rhs_jacobian,
            consts: BTreeMap::new(),
            funcs: BTreeMap::new(),
            files: BTreeMap::new(),
            unfolded: OnceLock::new(),
            kept: Mutex::default(),
            keep_named: true,
            points: vec![],
            writers: vec![],
            last_sum: Mutex::default(),
            time_values: Mutex::default(),
            whole: None,
        };
        for (n, (_, v)) in &sys.forms.coeffs {
            let numbers: Option<Vec<f64>> = v
                .iter()
                .map(|v| match v {
                    Val::Const(c, _) => Some(*c),
                    Val::Expr(..) => None,
                })
                .collect();
            match numbers {
                Some(c) => {
                    sys.consts.insert(n.clone(), c);
                }
                None => {
                    sys.funcs.insert(n.clone(), (v.len(), point_fn(v)));
                }
            }
        }
        if sys.forms.module.is_some() {
            let fill = ModuleForm::fillers(&sys.forms.fields, sys.mesh.gdim.into());
            sys.consts.extend(fill);
        }
        for (n, f) in &sys.forms.tables {
            match Data::new(ctx, store, &sys.fields, f) {
                Ok(x) => {
                    sys.files.insert(n.clone(), x);
                }
                Err(e) => d.object(&e, &format!("coefficients.{n}")),
            }
        }
        if sys.files.len() < sys.forms.tables.len() {
            return None;
        }
        if let Some((host, id, label)) = ops.whole {
            let (coeffs, files) = (&sys.forms.coeffs, &sys.files);
            let w = Whole::new(host, id, label, &sys.mesh, &sys.fields, coeffs, files);
            match w {
                Ok(w) => sys.whole = Some(w),
                Err(e) => {
                    d.object(&e, "equations.use");
                    return None;
                }
            }
        }
        match sys.make_plans(ctx, true) {
            Ok(u) => {
                sys.plans = u.plans;
                sys.pattern = u.pattern;
                Some(sys)
            }
            Err(e) => {
                d.object(&e, "equations.weak_form");
                None
            }
        }
    }

    /// Plans for every part and the pattern of every matrix, with the
    /// constraints folded in or not.
    fn make_plans(&self, ctx: &TaskCtx, fold: bool) -> Res<Unfolded> {
        let cons = if fold {
            self.constraints(self.conditions.start, 0)?
        } else {
            Constraints::new()
        };
        let local = (0..self.fields.len())
            .map(|i| match fold {
                true => self.field_constraints(i, self.conditions.start, 0),
                false => Ok(Constraints::new()),
            })
            .collect::<Res<Vec<Constraints>>>()?;
        let mut plans = BTreeMap::new();
        let size = self.block_size();
        for p in self.ops().flat_map(|o| &o.parts) {
            if plans.contains_key(&p.key) {
                continue;
            }
            let (f, kind, tags) = &p.key;
            let space = &self.fields[*f].space;
            let plan =
                AssemblyPlan::new(ctx, space, *kind, tags, Some(&local[*f]), size).map_err(asm)?;
            if *kind != MeasureKind::Dx {
                for t in tags {
                    let one = std::slice::from_ref(t);
                    let none = match tags.len() {
                        1 => plan.work.is_empty(),
                        _ => AssemblyPlan::new(ctx, space, *kind, one, None, size)
                            .map_err(asm)?
                            .work
                            .is_empty(),
                    };
                    if none {
                        return Err(no_facet(space.mesh(), *t, *kind));
                    }
                }
            }
            plans.insert(p.key.clone(), plan.batched(self.batch));
        }
        let mut blocks: BTreeMap<(&PlanKey, usize), Block<'_>> = BTreeMap::new();
        for p in self.ops().flat_map(|o| &o.parts) {
            if let Some(j) = p.trial {
                blocks.entry((&p.key, j)).or_insert_with(|| Block {
                    plan: &plans[&p.key],
                    test: &self.fields[p.key.0].space,
                    trial: &self.fields[j].space,
                    place: self.place(p.key.0, Some(j)),
                });
            }
        }
        let blocks: Vec<Block<'_>> = blocks.into_values().collect();
        let pattern = system_sparsity(self.n(), &blocks, Some(&cons)).map_err(asm)?;
        Ok(Unfolded {
            pattern: Arc::new(pattern),
            plans,
        })
    }

    /// Has every kernel compiled (D-030). The reference evaluator stays for
    /// what the compiler does not take or gets wrong.
    pub fn compile(&mut self, c: &crate::compile::Compiler) -> Res<crate::compile::Counts> {
        let (zero, none) = (vec![0.0; self.n()], self.no_past());
        let mut counts = crate::compile::Counts::default();
        let mut done = Vec::new();
        for op in self.ops() {
            let at = At {
                u: Some(&zero),
                past: Some(&none),
                ..At::time(self.conditions.start)
            };
            let made = self.with_integrals(&self.plans, &[(1.0, op)], at, |ints| {
                let each = op.parts.iter().zip(ints);
                each.map(|(p, (_, i))| c.part(self, p, i, &mut counts))
                    .collect::<Res<Vec<_>>>()
            })?;
            done.push(made);
        }
        for (op, made) in self.ops_mut().zip(done) {
            for (p, k) in op.parts.iter_mut().zip(made) {
                p.compiled = k;
            }
        }
        self.find_writers()?;
        Ok(counts)
    }

    /// Evaluates every compiled kernel and the reference evaluator on some
    /// cells, at time `t` and state `u`: how many cells, and what differs.
    pub fn compare_compiled(
        &self,
        ctx: &TaskCtx,
        u: &[f64],
        t: f64,
    ) -> Res<(usize, Option<String>)> {
        const BLOCKS: usize = 4;
        const CELLS: usize = 8;
        let few = |p: &AssemblyPlan| {
            let step = p.work.len() / BLOCKS + 1;
            let mut work: Vec<_> = p.work.iter().step_by(step).cloned().collect();
            for w in &mut work {
                w.cells.truncate(CELLS);
                if let Some(m) = &mut w.minus {
                    m.cells.truncate(CELLS);
                }
            }
            AssemblyPlan {
                measure: p.measure,
                colours: (0..work.len() as u32).map(|k| vec![k]).collect(),
                work,
                at_once: p.at_once,
                scratch: p.scratch,
            }
        };
        let plans: BTreeMap<_, _> = self
            .plans
            .iter()
            .map(|(k, p)| (k.clone(), few(p)))
            .collect();
        let (mut cells, mut worst) = (0, None);
        for op in self.ops() {
            if !op
                .parts
                .iter()
                .any(|p| p.compiled.iter().any(Option::is_some))
            {
                continue;
            }
            cells += op.parts.iter().map(|p| plans[&p.key].len()).sum::<usize>();
            let by = |compiled: bool| -> Res<Vec<f64>> {
                self.with_integrals(&plans, &[(1.0, op)], At::state(t, u), |ints| {
                    let ints: Vec<_> = ints
                        .iter()
                        .map(|(p, i)| {
                            let own = if compiled { i.compiled } else { &[] };
                            (
                                *p,
                                Integral {
                                    compiled: own,
                                    ..*i
                                },
                            )
                        })
                        .collect();
                    match op.out {
                        OutKind::Matrix => {
                            let cons = self.constraints(t, 0)?;
                            assemble_matrix(ctx, &self.pattern, &ints, Some(&cons)).map(|m| m.data)
                        }
                        _ => assemble_vector(ctx, &ints, None),
                    }
                    .map_err(asm)
                })
            };
            let (a, b) = (by(true)?, by(false)?);
            let most = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let off = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            // Sums of cells that cancel leave more rounding than one cell.
            if !(off <= 1e-9 * most || off < f64::MIN_POSITIVE) && worst.is_none() {
                let names: Vec<_> = op.parts.iter().map(|p| p.form.text()).collect();
                worst = Some(format!(
                    "at t = {t} the compiled kernels of {} differ from the reference evaluator by {:.1e} of the largest entry",
                    names.join(" + "),
                    off / most
                ));
            }
        }
        Ok((cells, worst))
    }

    fn place(&self, test: usize, trial: Option<usize>) -> Place {
        Place {
            row: self.fields[test].start as i32,
            col: trial.map_or(0, |j| self.fields[j].start as i32),
            total: self.n(),
        }
    }

    pub(crate) fn ops(&self) -> impl Iterator<Item = &Op> {
        self.named
            .values()
            .chain([&self.residual, &self.jacobian])
            .chain(self.rhs.iter())
            .chain(self.rhs_jacobian.iter())
    }

    /// The same, in the same order.
    fn ops_mut(&mut self) -> impl Iterator<Item = &mut Op> {
        self.named
            .values_mut()
            .chain([&mut self.residual, &mut self.jacobian])
            .chain(self.rhs.iter_mut())
            .chain(self.rhs_jacobian.iter_mut())
    }

    /// Dofs of the whole system.
    pub fn n(&self) -> usize {
        self.fields.last().map_or(0, |f| f.range().end)
    }

    /// The field called `name`.
    pub fn field(&self, name: &str) -> Option<&FieldSpace> {
        self.fields.iter().find(|f| f.def.name == name)
    }

    /// The constraints of field `i` in its own dofs at time `t`: the
    /// space's own (hanging nodes) and the boundary conditions, or their
    /// `deriv`-th time derivative.
    pub fn field_constraints(&self, i: usize, t: f64, deriv: u8) -> Res<Constraints> {
        self.conditions.rows(i, &self.fields[i].space, t, deriv)
    }

    /// The constraints of the whole system.
    pub fn constraints(&self, t: f64, deriv: u8) -> Res<Constraints> {
        let mut c = Constraints::new();
        for (i, f) in self.fields.iter().enumerate() {
            let own = self.field_constraints(i, t, deriv)?;
            let start = f.start as i32;
            for k in 0..own.len() {
                let (dof, cols, vals) = own.row(k);
                let masters: Vec<(i32, f64)> = cols
                    .iter()
                    .zip(vals)
                    .map(|(m, a)| (m + start, *a))
                    .collect();
                c.push(dof + start, &masters, own.rhs.as_ref().map(|r| r[k]));
            }
        }
        Ok(c)
    }

    /// Constrained dofs, ascending.
    pub fn constrained(&self) -> Res<Vec<i32>> {
        let c = self.constraints(self.conditions.start, 0)?;
        let mut v: Vec<i32> = (0..c.len()).map(|k| c.row(k).0).collect();
        v.sort();
        Ok(v)
    }

    fn sources<'a>(
        &'a self,
        k: &RefKernel,
        u: Option<&'a [f64]>,
        extra: &'a BTreeMap<String, Vec<f64>>,
        held: &'a Held<'a>,
        past: &'a BTreeMap<String, Vec<f64>>,
    ) -> Res<Vec<CoeffSource<'a>>> {
        let mut out = Vec::new();
        for c in &k.needs().coefficients {
            // The unknowns are State in residuals and Known in Jacobians.
            let field = match c.source {
                CoefSource::Coef => None,
                _ => self.field(&c.name),
            };
            let given = extra.get(&c.name);
            let kept = held.get(c.name.as_str());
            let s = if let (Some((f, v)), None) = (kept, given) {
                CoeffSource::Points(f.view(v))
            } else if let (Some(f), None) = (field, given) {
                let Some(u) = u else {
                    return Err(ErrorObject::new(
                        codes::FORM_UNSUPPORTED,
                        format!("this operator depends on {} and needs u", c.name),
                    ));
                };
                CoeffSource::Field {
                    space: &f.space,
                    values: &u[f.range()],
                }
            } else if let Some(v) = given {
                // A module-built coefficient field over the space of the
                // first field it fits (core.assemble.term).
                match self.fields.iter().find(|f| f.space.num_dofs() == v.len()) {
                    Some(f) => CoeffSource::Field {
                        space: &f.space,
                        values: v,
                    },
                    None if v.len() == c.shape.size() => CoeffSource::Constant(v),
                    None => {
                        return Err(ErrorObject::new(
                            codes::BATCH_TYPE_MISMATCH,
                            format!(
                                "coefficient {} has {} values, which fits no field",
                                c.name,
                                v.len()
                            ),
                        ));
                    }
                }
            } else if let Some(v) = past.get(&c.name) {
                match self.remembered(&c.name) {
                    Some(f) => CoeffSource::Field {
                        space: &f.space,
                        values: v,
                    },
                    None => CoeffSource::Constant(v),
                }
            } else if let Some(v) = self.consts.get(&c.name) {
                CoeffSource::Constant(v)
            } else if let Some((size, f)) = self.funcs.get(&c.name) {
                CoeffSource::Function {
                    size: *size,
                    f: f.as_ref() as &PointFn,
                }
            } else if let Some(f) = self.files.get(&c.name) {
                f.source()
            } else {
                return Err(ErrorObject::new(
                    codes::FORM_UNKNOWN_SYMBOL,
                    format!("coefficient {} has no value", c.name),
                ));
            };
            out.push(s);
        }
        Ok(out)
    }

    /// The field whose memory a form knows as `name`.
    fn remembered(&self, name: &str) -> Option<&FieldSpace> {
        let mut all = self.forms.time_operators.iter();
        let of = all.find(|o| o.used.memory == name)?;
        self.field(&of.used.field)
    }

    /// What the time operators are at `t`, if somebody asked since the last
    /// accepted step.
    pub fn time_values(&self, t: f64) -> Option<TimeValues> {
        let all = self.time_values.lock().unwrap_or_else(|e| e.into_inner());
        let of = all.iter().find(|(at, _)| *at == t.to_bits());
        of.map(|(_, v)| v.clone())
    }

    /// Sets them.
    pub fn set_time_values(&self, t: f64, v: TimeValues) {
        let mut all = self.time_values.lock().unwrap_or_else(|e| e.into_inner());
        if all.len() == TIMES_KEPT {
            all.remove(0);
        }
        all.push((t.to_bits(), v));
    }

    /// The history has grown: they are to be asked again.
    pub fn forget_time_values(&self) {
        let mut all = self.time_values.lock().unwrap_or_else(|e| e.into_inner());
        all.clear();
    }

    /// Without a history: no memory, no weight.
    pub(crate) fn no_past(&self) -> TimeValues {
        let mut out = BTreeMap::new();
        for o in &self.forms.time_operators {
            let n = self.field(&o.used.field).map_or(0, |f| f.space.num_dofs());
            out.insert(o.used.memory.clone(), vec![0.0; n]);
            out.insert(o.used.weight.clone(), vec![0.0]);
        }
        Arc::new(out)
    }

    /// The operator of a weak-form term with coefficient fields a module
    /// built, given with their units (`core.assemble.term`).
    pub fn term(
        &self,
        text: &str,
        coefficients: &BTreeMap<String, (usize, Unit)>,
        host: Option<&Arc<fem_host::Host>>,
        out: OutKind,
    ) -> Res<Op> {
        let mut sym = self.forms.symbols.clone();
        for (n, (len, unit)) in coefficients {
            let ncomp = self
                .fields
                .iter()
                .find(|f| f.space.num_dofs() == *len)
                .map_or(*len, |f| f.def.ncomp);
            sym.coefficient(n, ncomp, *unit);
        }
        let form = fem_form::parse_form(text, &sym).map_err(frm)?;
        if let Some(u) = form.time_uses.first() {
            return Err(ErrorObject::new(
                codes::FORM_UNSUPPORTED,
                format!(
                    "{} acts on the history of a field; only the equations of the problem can use it",
                    u.op
                ),
            ));
        }
        let split = Splitter {
            fields: &self.fields,
            mesh: &self.mesh,
            host,
        };
        match out {
            OutKind::Matrix => split.matrix([&form]),
            _ => split.vector([&form]),
        }
    }

    /// What makes `op` depend on the time: `t` itself, or the name of a
    /// coefficient of the problem.
    pub fn time_in(&self, op: &Op) -> Option<String> {
        let nodes = op.parts.iter().flat_map(|p| p.form.graph.nodes());
        let varies = |n: &String| {
            let c = self.forms.coeffs.get(n);
            c.is_some_and(|(_, v)| v.iter().any(Val::depends_on_t))
        };
        nodes.into_iter().find_map(|n| match &n.kind {
            NodeKind::Geom(GeomQty::T) => Some("t".to_string()),
            NodeKind::Coef(c) if varies(c) => Some(c.clone()),
            _ => None,
        })
    }

    /// Plans for the parts of `op` that no operator of the problem has.
    fn more_plans(&self, ctx: &TaskCtx, op: &Op) -> Res<BTreeMap<PlanKey, AssemblyPlan>> {
        let mut out = BTreeMap::new();
        for p in &op.parts {
            if !out.contains_key(&p.key) {
                let (f, kind, tags) = &p.key;
                let cons = self.field_constraints(*f, self.conditions.start, 0)?;
                let space = &self.fields[*f].space;
                let plan =
                    AssemblyPlan::new(ctx, space, *kind, tags, Some(&cons), self.block_size())
                        .map_err(asm)?;
                out.insert(p.key.clone(), plan.batched(self.batch));
            }
        }
        Ok(out)
    }

    /// A term's matrix over the system's pattern, constraints folded.
    pub fn term_matrix(&self, ctx: &TaskCtx, op: &Op, at: At<'_>) -> Res<CsrMatrix> {
        let plans = self.more_plans(ctx, op)?;
        let cons = self.constraints(at.t, 0)?;
        self.with_integrals(&plans, &[(1.0, op)], at, |ints| {
            assemble_matrix(ctx, &self.pattern, ints, Some(&cons)).map_err(asm)
        })
    }

    /// A term's vector, folded (constrained entries 0).
    pub fn term_vector(&self, ctx: &TaskCtx, op: &Op, at: At<'_>) -> Res<Vec<f64>> {
        let plans = self.more_plans(ctx, op)?;
        let y = self.with_integrals(&plans, &[(1.0, op)], at, |ints| {
            assemble_vector(ctx, ints, None).map_err(asm)
        })?;
        fold_vector(&self.constraints(at.t, 0)?, &y).map_err(asm)
    }

    /// The operator called `name`: M, C, K (D-033).
    pub fn named(&self, name: &str) -> Res<&Op> {
        self.named.get(name).ok_or_else(|| {
            ErrorObject::new(
                codes::BATCH_BAD_REF,
                format!(
                    "no operator {name} in this TimeSystem (have: {})",
                    self.named.keys().cloned().collect::<Vec<_>>().join(", ")
                ),
            )
        })
    }

    /// The quadrature degree of a part. What the user asks for comes first.
    /// A part of a residual or of its Jacobian has the highest degree that a
    /// row of the residual needs, of all rows that hang together through
    /// common fields: with a rule of its own the matrix would not be the
    /// derivative of the vector, and Newton's method would lose its
    /// quadratic convergence; and the two blocks of a pair of fields would
    /// not be each other's transpose. Any other part has the degree it needs
    /// itself.
    fn degree(&self, p: &Part) -> u8 {
        if let Some(n) = self.forms.quadrature_degree {
            return n;
        }
        self.row_degree(p).unwrap_or_else(|| self.degree_of(p))
    }

    fn row_degree(&self, p: &Part) -> Option<u8> {
        // On cells with straight sides and a constant Jacobian the rules of
        // both are exact for a linear form.
        let affine = |b: &fem_mesh::CellBlock| match b {
            fem_mesh::CellBlock::Fixed { refcell, order, .. } => {
                *order == 1 && refcell.vertices.len() == self.mesh.dim as usize + 1
            }
            fem_mesh::CellBlock::Poly { .. } => false,
        };
        let pairs = [
            (Some(&self.residual), Some(&self.jacobian)),
            (self.rhs.as_ref(), self.rhs_jacobian.as_ref()),
        ];
        let of = |l: &Op| l.parts.iter().any(|q| std::ptr::eq(q, p));
        let mut pairs = pairs.into_iter();
        let (residual, _) = pairs.find(|(r, j)| r.is_some_and(of) || j.is_some_and(of))?;
        let residual = residual?;
        if !self.forms.nonlinear && !of(residual) && self.mesh.blocks().iter().all(affine) {
            return None;
        }
        let same = |q: &&Part| (q.key.1, &q.key.2) == (p.key.1, &p.key.2);
        let rows: Vec<_> = (residual.parts.iter().filter(same))
            .map(|q| (q.key.0, q.fields.clone()))
            .collect();
        let with = fem_plan::quadrature::coupled(&rows, p.key.0);
        let there = residual.parts.iter().filter(same);
        let there = there.filter(|q| with.contains(&q.key.0));
        there.map(|q| self.degree_of(q)).max()
    }

    /// The degree a part needs itself: that of the test functions, of the
    /// trial functions, and the highest one of a coefficient, `x` included.
    /// A field has one order on every cell block.
    fn degree_of(&self, p: &Part) -> u8 {
        let order = |f: &FieldSpace| {
            let all = f.space.elements().iter();
            all.map(|e| e.spec().degree()).max().unwrap_or(0)
        };
        let test = order(&self.fields[p.key.0]);
        let trial = p.trial.map_or(0, |j| order(&self.fields[j]));
        let coefficients = p.kernel.needs().coefficients.iter();
        let coef = coefficients.map(|c| match c.source {
            CoefSource::Coef if self.funcs.contains_key(&c.name) => test + 1,
            CoefSource::Coef => match self.files.get(&c.name) {
                Some(f) => f.source().order(0, test),
                None => 0,
            },
            _ => {
                let f = self.field(&c.name).or_else(|| self.remembered(&c.name));
                f.map_or(0, order)
            }
        });
        let x = if p.x { test + 1 } else { 0 };
        test + trial + coef.max().unwrap_or(0).max(x)
    }

    /// The rules of a part: those of its test field; of a term with several
    /// fields those with the most points, so that the two blocks of a pair
    /// of fields are integrated in the same way.
    fn rules(&self, p: &Part, degree: u8) -> Option<&dyn RuleSource> {
        let own = self.fields[p.key.0].rules.as_deref();
        if p.fields.len() < 2 || self.fields.iter().all(|f| f.rules.is_none()) {
            return own;
        }
        let points = |r: Option<&dyn RuleSource>| {
            let cells = self.mesh.blocks().iter().filter_map(|b| b.refcell());
            let one = |c: &Arc<fem_mesh::RefCell>| {
                fem_assembly::rule_on(r, c, degree).map_or(0, |r| r.points.len())
            };
            cells.map(one).sum::<usize>()
        };
        let all = p.fields.iter().map(|&i| self.fields[i].rules.as_deref());
        all.max_by_key(|r| points(*r)).unwrap_or(own)
    }

    /// Runs `f` with the integrals of `sum c_k op_k` over `plans`.
    pub(crate) fn with_integrals<R>(
        &self,
        plans: &BTreeMap<PlanKey, AssemblyPlan>,
        terms: &[(f64, &Op)],
        at: At<'_>,
        f: impl FnOnce(&[(&AssemblyPlan, Integral<'_>)]) -> Res<R>,
    ) -> Res<R> {
        let none = BTreeMap::new();
        let extra = at.coefficients.unwrap_or(&none);
        let parts: Vec<(f64, &Part)> = terms
            .iter()
            .flat_map(|(c, op)| op.parts.iter().map(move |p| (*c, p)))
            .collect();
        let held = self.held(terms)?;
        let past = match at.past {
            _ if self.forms.time_operators.is_empty() => Arc::default(),
            Some(v) => v.clone(),
            None => self.time_values(at.t).unwrap_or_default(),
        };
        let sources = parts
            .iter()
            .map(|(_, p)| self.sources(&p.kernel, at.u, extra, &held, &past))
            .collect::<Res<Vec<_>>>()?;
        let ints: Vec<(&AssemblyPlan, Integral<'_>)> = parts
            .iter()
            .zip(&sources)
            .map(|((c, p), s)| {
                let test = &self.fields[p.key.0];
                let (degree, rules) = match self.point_rule(p) {
                    Some((d, r)) => (Some(d), r),
                    None => {
                        let degree = self.degree(p);
                        (Some(degree), self.rules(p, degree))
                    }
                };
                let i = Integral {
                    kernel: &p.kernel,
                    compiled: &p.compiled,
                    test: &test.space,
                    trial: p.trial.map(|j| &*self.fields[j].space),
                    coeffs: s,
                    scale: *c,
                    time: at.t,
                    degree,
                    place: self.place(p.key.0, p.trial),
                    rules,
                };
                (&plans[&p.key], i)
            })
            .collect();
        f(&ints)
    }

    /// `sum c_k op_k` as a folded matrix (identity rows on constrained
    /// dofs, D-090).
    pub fn matrix(&self, ctx: &TaskCtx, terms: &[(f64, &Op)], at: At<'_>) -> Res<CsrMatrix> {
        let cons = self.constraints(at.t, 0)?;
        if self.by_module(terms).is_some() {
            let raw = self.raw_matrix(ctx, terms, at)?;
            return fem_assembly::fold_matrix(&cons, &raw, &self.pattern).map_err(asm);
        }
        self.with_integrals(&self.plans, terms, at, |ints| {
            if ints.is_empty() {
                let mut m = CsrMatrix::zeros(self.pattern.clone());
                for d in self.constrained()? {
                    if let Some(k) = self.pattern.find(d as usize, d) {
                        m.data[k] = 1.0;
                    }
                }
                return Ok(m);
            }
            assemble_matrix(ctx, &self.pattern, ints, Some(&cons)).map_err(asm)
        })
    }

    /// Like [`System::matrix`] for the named matrices of the TimeSystem,
    /// which change neither with t nor with u: as long as the coefficients
    /// (the time step) stay, the last sum is used again.
    pub fn named_matrix(&self, ctx: &TaskCtx, terms: Terms) -> Res<CsrMatrix> {
        let mut last = self.last_sum.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, m)) = last.as_ref().filter(|(t, _)| *t == terms) {
            return Ok(m.clone());
        }
        let ops = terms
            .iter()
            .map(|(c, n)| Ok((*c, self.named(n)?)))
            .collect::<Res<Vec<_>>>()?;
        let m = self.matrix(ctx, &ops, At::time(0.0))?;
        *last = Some((terms, m.clone()));
        Ok(m)
    }

    /// Cells per block; a module may take fewer than usual (0: any number).
    fn block_size(&self) -> usize {
        self.forms.module.as_ref().map_or(0, |m| m.block)
    }

    /// Whether a module makes the global matrices: then there is another
    /// one, without the constraints, next to each.
    pub fn is_whole(&self) -> bool {
        self.whole.is_some()
    }

    /// `sum c_k op_k` with every row and column as assembled, constraints
    /// not applied. It has a pattern of its own.
    pub fn raw_matrix(&self, ctx: &TaskCtx, terms: &[(f64, &Op)], at: At<'_>) -> Res<CsrMatrix> {
        if self.unfolded.get().is_none() {
            let u = self.make_plans(ctx, false)?;
            let _ = self.unfolded.set(u);
        }
        let raw = self.unfolded.get().expect("just set");
        if let Some((w, terms)) = self.by_module(terms) {
            let mut m = CsrMatrix::zeros(raw.pattern.clone());
            for (c, term) in terms {
                w.add_matrix(term, c, at, &mut m)?;
            }
            return Ok(m);
        }
        self.with_integrals(&raw.plans, terms, at, |ints| {
            if ints.is_empty() {
                return Ok(CsrMatrix::zeros(raw.pattern.clone()));
            }
            assemble_matrix(ctx, &raw.pattern, ints, None).map_err(asm)
        })
    }

    /// The terms of a sum that a module assembles as a whole.
    fn by_module(&self, terms: &[(f64, &Op)]) -> Option<(&Whole, Vec<(f64, &'static str)>)> {
        let of: Option<Vec<_>> = terms.iter().map(|(c, op)| Some((*c, op.whole?))).collect();
        Some((self.whole.as_ref()?, of.filter(|l| !l.is_empty())?))
    }

    /// The diagonal lumped matrix of an operator (HRZ, D-101): constrained
    /// entries are 1.
    pub fn lumped(&self, ctx: &TaskCtx, op: &Op, t: f64) -> Res<Vec<f64>> {
        if op.whole.is_some() {
            let m = "a lumped matrix is made of element matrices, and the formulation module assembles the global system itself";
            let e = ErrorObject::new(codes::FORM_UNSUPPORTED, m);
            return Err(e.with_hint("take the consistent matrix (params of the time integrator)"));
        }
        let cons = self.constraints(t, 0)?;
        self.with_integrals(&self.plans, &[(1.0, op)], At::time(t), |ints| {
            fem_assembly::assemble_hrz(ctx, ints, Some(&cons)).map_err(asm)
        })
    }

    /// The sum of each row of an operator at time 0; a constrained entry is
    /// one. The rows count what couples a free dof with the constrained ones,
    /// as HRZ does: an explicit scheme has no other place for the mass that
    /// moves with a prescribed side.
    pub fn row_sums(&self, ctx: &TaskCtx, op: &Op) -> Res<Vec<f64>> {
        let ones = vec![1.0; self.n()];
        let mut d = self.action(ctx, &[(1.0, op)], &ones, At::time(0.0))?;
        for i in self.constrained()? {
            d[i as usize] = 1.0;
        }
        Ok(d)
    }

    /// `y = sum c_k op_k x`, unfolded, then folded (constrained entries 0).
    pub fn action(
        &self,
        ctx: &TaskCtx,
        terms: &[(f64, &Op)],
        x: &[f64],
        at: At<'_>,
    ) -> Res<Vec<f64>> {
        let y = match self.by_module(terms) {
            Some(_) => self.raw_matrix(ctx, terms, at)?.matvec(x),
            None => self.with_integrals(&self.plans, terms, at, |ints| {
                if ints.is_empty() {
                    return Ok(vec![0.0; self.n()]);
                }
                apply_action(ctx, ints, x, None).map_err(asm)
            })?,
        };
        fold_vector(&self.constraints(at.t, 0)?, &y).map_err(asm)
    }

    /// Like [`System::action`] for the named matrices of the TimeSystem,
    /// which change neither with t nor with u. A time loop applies them in
    /// every step, so each is integrated once, stored and multiplied. That
    /// starts with the first use: a resumed run must round as the
    /// uninterrupted one did. Without `keep_named` (the matrices do not fit
    /// the memory budget) it is the matrix-free action of D-089.
    pub fn named_action(
        &self,
        ctx: &TaskCtx,
        terms: &[(f64, &str)],
        x: &[f64],
        t: f64,
    ) -> Res<Vec<f64>> {
        if !self.keep_named {
            let ops = terms
                .iter()
                .map(|&(c, n)| Ok((c, self.named(n)?)))
                .collect::<Res<Vec<_>>>()?;
            return self.action(ctx, &ops, x, At::time(t));
        }
        let mut y = vec![0.0; self.n()];
        for &(c, name) in terms {
            let op = self.named(name)?;
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            let m = match kept.get(name) {
                Some(m) => m.clone(),
                None => {
                    let m = Arc::new(self.raw_matrix(ctx, &[(1.0, op)], At::time(t))?);
                    kept.insert(name.to_string(), m.clone());
                    m
                }
            };
            drop(kept);
            for (y, v) in y.iter_mut().zip(m.matvec(x)) {
                *y += c * v;
            }
        }
        fold_vector(&self.constraints(t, 0)?, &y).map_err(asm)
    }

    /// A vector form at (t, u), folded (constrained entries 0).
    pub fn vector(&self, ctx: &TaskCtx, op: &Op, at: At<'_>) -> Res<Vec<f64>> {
        let y = self.raw_vector(ctx, op, at)?;
        self.folded(&y, at.t)
    }

    /// A vector as it is assembled with the constraints at t folded in.
    pub fn folded(&self, y: &[f64], t: f64) -> Res<Vec<f64>> {
        fold_vector(&self.constraints(t, 0)?, y).map_err(asm)
    }

    /// The same as it is assembled, the constraints not folded in.
    pub fn raw_vector(&self, ctx: &TaskCtx, op: &Op, at: At<'_>) -> Res<Vec<f64>> {
        if let Some((w, terms)) = self.by_module(&[(1.0, op)]) {
            return w.vector(terms[0].1, self.n(), at);
        }
        self.with_integrals(&self.plans, &[(1.0, op)], at, |ints| {
            if ints.is_empty() {
                return Ok(vec![0.0; self.n()]);
            }
            assemble_vector(ctx, ints, None).map_err(asm)
        })
    }

    /// `x` with the constraint values at t written in (or zeros when
    /// homogeneous): `u_c = sum a u_m + g`.
    pub fn apply_constraints(
        &self,
        x: &[f64],
        t: f64,
        deriv: u8,
        homogeneous: bool,
    ) -> Res<Vec<f64>> {
        let mut c = self.constraints(t, deriv)?;
        if homogeneous {
            if let Some(r) = &mut c.rhs {
                r.iter_mut().for_each(|v| *v = 0.0);
            }
        }
        let mut y = x.to_vec();
        fem_assembly::distribute(&c, &mut y).map_err(asm)?;
        Ok(y)
    }

    /// The L2 projection of `v` (one value per component) onto field `i`
    /// (initial data, D-036): `M u = (v, w)`, with the `deriv`-th time
    /// derivative of the constraints at t applied. The linear solve is the
    /// caller's.
    pub fn projection_system(
        &self,
        ctx: &TaskCtx,
        i: usize,
        v: &StartValues,
        t: f64,
        deriv: u8,
    ) -> Res<(CsrMatrix, Vec<f64>)> {
        let field = &self.fields[i];
        let space = &*field.space;
        let mut sym = fem_form::Symbols::new(self.mesh.dim, self.mesh.gdim);
        sym.length_unit = self.mesh.length_unit();
        let nc = field.def.ncomp;
        sym.trial("u", nc, Unit::ONE)
            .test("w", "u")
            .coefficient("g", nc, Unit::ONE);
        let mf = fem_form::parse_form("inner(u, w)*dx", &sym).map_err(frm)?;
        let lf = fem_form::parse_form("inner(g, w)*dx", &sym).map_err(frm)?;
        let mk = RefKernel::new(&mf, &[0], OutKind::Matrix).map_err(frm)?;
        let lk = RefKernel::new(&lf, &[0], OutKind::Vector).map_err(frm)?;
        let cons = self.field_constraints(i, t, deriv)?;
        let plan =
            AssemblyPlan::new(ctx, space, MeasureKind::Dx, &[], Some(&cons), 0).map_err(asm)?;
        let pattern =
            Arc::new(fem_assembly::sparsity(space, space, &[&plan], Some(&cons)).map_err(asm)?);
        let f;
        let g = [match v {
            StartValues::File(v) => v.source(),
            StartValues::Values(v) => {
                f = point_fn(v);
                CoeffSource::Function {
                    size: v.len(),
                    f: f.as_ref() as &PointFn,
                }
            }
        }];
        let integral = |kernel, trial, coeffs| Integral {
            kernel,
            compiled: &[],
            test: space,
            trial,
            coeffs,
            scale: 1.0,
            time: t,
            degree: None,
            place: Place::default(),
            rules: field.rules.as_deref(),
        };
        let a = assemble_matrix(
            ctx,
            &pattern,
            &[(&plan, integral(&mk, Some(space), &[]))],
            Some(&cons),
        )
        .map_err(asm)?;
        let b = assemble_vector(ctx, &[(&plan, integral(&lk, None, &g))], None).map_err(asm)?;
        // Lift the constraint values, then fold.
        let mut lift = vec![0.0; b.len()];
        fem_assembly::distribute(&cons, &mut lift).map_err(asm)?;
        let raw = apply_action(
            ctx,
            &[(&plan, integral(&mk, Some(space), &[]))],
            &lift,
            None,
        )
        .map_err(asm)?;
        let b: Vec<f64> = b.iter().zip(&raw).map(|(b, r)| b - r).collect();
        let b = fold_vector(&cons, &b).map_err(asm)?;
        Ok((a, b))
    }

    /// Value of `v` at every dof point of field `i` (interpolation,
    /// `method = "interpolate"`, D-036), or what the space's module makes of
    /// them (D-043).
    pub fn interpolate(&self, ctx: &TaskCtx, i: usize, v: &[Val], t: f64) -> Res<Vec<f64>> {
        let space = &self.fields[i].space;
        if space.interpolates() {
            let at = |x: &[f64; 3], out: &mut [f64]| {
                out.iter_mut().zip(v).for_each(|(o, v)| *o = v.at(x, t));
            };
            let e = |e: fem_space::SpaceError| ErrorObject::new(e.code(), e.to_string());
            return space.interpolate(ctx, &at).map_err(e);
        }
        let dm = space.dofmap();
        let pts = dm.node_coords().ok_or_else(|| {
            ErrorObject::new(
                codes::PLAN_INITIAL_CONDITIONS,
                "the space has no dof points",
            )
        })?;
        Ok(pts
            .iter()
            .flat_map(|x| v.iter().map(move |v| v.at(x, t)))
            .collect())
    }
}

/// Where operators are evaluated.
#[derive(Copy, Clone, Debug, Default)]
pub struct At<'a> {
    /// Time.
    pub t: f64,
    /// The state, for operators that depend on it.
    pub u: Option<&'a [f64]>,
    /// Coefficients a module built, by name (core.assemble.term).
    pub coefficients: Option<&'a BTreeMap<String, Vec<f64>>>,
    /// The time operators, when not those of `t`.
    pub past: Option<&'a TimeValues>,
}

impl<'a> At<'a> {
    /// At time `t`, for operators that do not depend on the state.
    pub fn time(t: f64) -> At<'a> {
        At { t, ..At::default() }
    }

    /// At time `t` and state `u`.
    pub fn state(t: f64, u: &'a [f64]) -> At<'a> {
        At {
            t,
            u: Some(u),
            ..At::default()
        }
    }

    /// At time `t`, with coefficients a module built.
    pub fn with(t: f64, coefficients: &'a BTreeMap<String, Vec<f64>>) -> At<'a> {
        At {
            t,
            coefficients: Some(coefficients),
            ..At::default()
        }
    }

    /// At time `t` and state `u`, if there is one.
    pub fn new(t: f64, u: Option<&'a [f64]>) -> At<'a> {
        At {
            t,
            u,
            ..At::default()
        }
    }
}

/// What a field starts from.
#[derive(Clone, Debug)]
pub enum StartValues {
    /// A value per component.
    Values(Vec<Val>),
    /// The values of a file.
    File(Arc<Data>),
}

pub(crate) fn point_fn(v: &[Val]) -> Box<SendFn> {
    let v = v.to_vec();
    Box::new(move |x: &[f64], t: f64, out: &mut [f64]| {
        for (o, v) in out.iter_mut().zip(&v) {
            *o = v.at(x, t);
        }
    })
}

impl std::fmt::Debug for Part {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Part").field("key", &self.key).finish()
    }
}

impl std::fmt::Debug for Op {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Op")
            .field("parts", &self.parts)
            .field("out", &self.out)
            .finish()
    }
}

impl std::fmt::Debug for System {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("System")
            .field("dofs", &self.n())
            .field("conditions", &self.conditions)
            .field("named", &self.named.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl std::fmt::Debug for FieldSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FieldSpace")
            .field("def", &self.def)
            .field("dofs", &self.range())
            .finish()
    }
}

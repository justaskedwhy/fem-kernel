//! The discretized system, built right after meshing: mesh, one space per
//! field, Dirichlet constraints, reference kernels per measure, assembly
//! plans and one sparsity pattern (D-030, D-090, LLD 12). The core.*
//! services and the stationary solve assemble through it.
//!
//! The dofs of the fields are numbered one field after the other; inside a
//! field the components of a node are neighbours (D-083).

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

use fem_assembly::{
    AssemblyPlan, Block, CoeffSource, CsrMatrix, Integral, Pattern, Place, PointFn, RuleSource,
    apply_action, assemble_matrix, assemble_vector, facet_needs, fold_vector, system_sparsity,
};
use fem_form::{
    CoefSource, ExprId, Graph, LocalKernel, MeasureKind, NodeKind, OutKind, RefKernel, WeakForm,
    derivative,
};
use fem_ids::codes;
use fem_mesh::{Mesh, Topology, TopologyNeeds};
use fem_runtime::TaskCtx;
use fem_schema::ErrorObject;
use fem_schema::generated::problem::{BcOn, ProblemFile};
use fem_space::{Constraints, DefaultSpace, Element, FunctionSpace, Lagrange, SpaceBuilder};
use fem_units::Unit;

use fem_plan::diag::Diags;
use fem_plan::lower::{FieldDef, Forms};
use fem_plan::units::{UnitCtx, Val};

type Res<T> = Result<T, ErrorObject>;

/// A point function that can move to a worker thread.
type SendFn = dyn Fn(&[f64], f64, &mut [f64]) + Send + Sync;

fn asm(e: fem_assembly::AssemblyError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string()).with_stage("assemble")
}

fn frm(e: fem_form::FormError) -> ErrorObject {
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
    /// The kernel.
    pub kernel: RefKernel,
}

/// An operator: a matrix or vector form split into parts.
pub struct Op {
    /// Its parts.
    pub parts: Vec<Part>,
    /// Matrix or vector.
    pub out: OutKind,
}

/// A Dirichlet condition, resolved to dofs.
pub struct DirichletBc {
    /// The field.
    pub field: usize,
    /// Constrained dofs of the field, ascending.
    pub dofs: Vec<i32>,
    /// The point of each dof.
    pub points: Vec<[f64; 3]>,
    /// The value of each component.
    pub values: Vec<Val>,
}

impl DirichletBc {
    /// The value for its `k`-th dof.
    fn value(&self, k: usize) -> &Val {
        &self.values[self.dofs[k] as usize % self.values.len()]
    }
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
    /// Dirichlet conditions.
    pub bcs: Vec<DirichletBc>,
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
    unfolded: OnceLock<Unfolded>,
    /// Named matrices whose action was asked for, constraints not applied.
    kept: Mutex<BTreeMap<String, Arc<CsrMatrix>>>,
    /// Whether [`System::named_action`] stores the matrices it applies.
    pub keep_named: bool,
    /// The last sum of named matrices, with its terms.
    last_sum: Mutex<Option<(Terms, CsrMatrix)>>,
}

/// Coefficient and name of each matrix in a sum.
type Terms = Vec<(f64, String)>;

/// Tags of a measure (names from the form, ints in the mesh).
fn tag_ids(mesh: &Mesh, names: &[String]) -> Result<Vec<i32>, String> {
    let mut out = Vec::new();
    for n in names {
        match mesh.tag_id(n).or_else(|| n.parse().ok()) {
            Some(t) => out.push(t),
            None => {
                let known: Vec<&String> = mesh.tag_names().values().collect();
                return Err(format!("tag \"{n}\" is not in the mesh (tags: {known:?})"));
            }
        }
    }
    out.sort();
    Ok(out)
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
        let mut groups: BTreeMap<PlanKey, Vec<usize>> = BTreeMap::new();
        for (i, t) in form.terms.iter().enumerate() {
            let tags = tag_ids(self.mesh, &t.measure.tags).map_err(bad)?;
            let test = test_of(&form.graph, t.expr)
                .and_then(|v| form.test_fields.get(v))
                .and_then(|f| self.field(f))
                .ok_or_else(|| bad(format!("{}: no test function", form.term_text(i))))?;
            let key = (test, t.measure.kind, tags);
            groups.entry(key).or_default().push(i);
        }
        let out = if trial.is_some() {
            OutKind::Matrix
        } else {
            OutKind::Vector
        };
        for (key, terms) in groups {
            let mut kernel = RefKernel::new(form, &terms, out).map_err(frm)?;
            for op in kernel.needs().ext_ops.clone() {
                let host = self
                    .host
                    .ok_or_else(|| bad(format!("operator {op} needs a module")))?;
                let eval = fem_host::plugs::ModuleOperator::new(host.clone(), &op)?;
                kernel = kernel.with_op(&op, Arc::new(eval));
            }
            parts.push(Part { key, trial, kernel });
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
        })
    }
}

fn lagrange(mesh: &Mesh, f: &FieldDef, d: &mut Diags) -> Option<Vec<Arc<dyn Element>>> {
    let mut elements: Vec<Arc<dyn Element>> = Vec::new();
    for (b, blk) in mesh.blocks().iter().enumerate() {
        let Some(cell) = blk.refcell() else {
            d.error(
                codes::PLAN_PROBLEM,
                "fields",
                format!("cell block {b} is polyhedral; Lagrange spaces need fixed cells"),
            );
            return None;
        };
        match Lagrange::on(cell.clone(), f.degree) {
            Ok(l) => elements.push(Arc::new(l.blocked(f.ncomp))),
            Err(e) => {
                let at = format!("fields.{}.space.degree", f.name);
                d.error(e.code(), &at, e.to_string());
                return None;
            }
        }
    }
    Some(elements)
}

/// The value given for (field, component) at a point, if there is one.
pub type Given<'a> = dyn Fn(usize, usize, &[f64; 3]) -> Option<f64> + 'a;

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

/// The kernel's own space builder.
fn builder() -> DefaultSpace {
    DefaultSpace { renumber: false }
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
        needs.merge(builder().needs(mesh, e));
    }
    for m in forms.measures().filter(|m| m.kind != MeasureKind::Dx) {
        needs.merge(facet_needs(mesh.dim, !m.tags.is_empty()));
    }
    if !doc.bc.is_empty() {
        needs.merge(facet_needs(mesh.dim, true));
    }
    needs
}

/// The space of one field.
pub fn space(
    ctx: &TaskCtx,
    topo: &Arc<Topology>,
    elements: Elements,
    def: &FieldDef,
    d: &mut Diags,
) -> Option<Arc<FunctionSpace>> {
    let builder = Arc::new(builder());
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
        let empty = |out| Op { parts: vec![], out };
        let mut named = BTreeMap::new();
        for &order in &forms.orders {
            let atoms = forms.eqs.iter().flat_map(|e| &e.time.atoms);
            let of = atoms.filter(|a| a.order == order).map(|a| &a.form);
            if let Some(op) = fail(split.matrix(of)) {
                named.insert(forms.op_name(order), op);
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
        })
    }
}

impl System {
    /// Puts the parts together: the assembly plans and the pattern of
    /// every matrix. Errors are plan-time errors that needed the mesh.
    pub fn new(
        ctx: &TaskCtx,
        mesh: Arc<Mesh>,
        fields: Vec<FieldSpace>,
        forms: Forms,
        bcs: Vec<DirichletBc>,
        ops: Operators,
        d: &mut Diags,
    ) -> Option<System> {
        let mut sys = System {
            mesh,
            fields,
            forms,
            bcs,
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
            unfolded: OnceLock::new(),
            kept: Mutex::default(),
            keep_named: true,
            last_sum: Mutex::default(),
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
            self.constraints(0.0, 0)
        } else {
            Constraints::new()
        };
        let local: Vec<Constraints> = (0..self.fields.len())
            .map(|i| {
                if fold {
                    self.field_constraints(i, 0.0, 0)
                } else {
                    Constraints::new()
                }
            })
            .collect();
        let mut plans = BTreeMap::new();
        for p in self.ops().flat_map(|o| &o.parts) {
            if plans.contains_key(&p.key) {
                continue;
            }
            let (f, kind, tags) = &p.key;
            let space = &self.fields[*f].space;
            let plan =
                AssemblyPlan::new(ctx, space, *kind, tags, Some(&local[*f]), 0).map_err(asm)?;
            plans.insert(p.key.clone(), plan);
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

    fn place(&self, test: usize, trial: Option<usize>) -> Place {
        Place {
            row: self.fields[test].start as i32,
            col: trial.map_or(0, |j| self.fields[j].start as i32),
            total: self.n(),
        }
    }

    fn ops(&self) -> impl Iterator<Item = &Op> {
        self.named
            .values()
            .chain([&self.residual, &self.jacobian])
            .chain(self.rhs.iter())
            .chain(self.rhs_jacobian.iter())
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
    /// space's own (hanging nodes) and the Dirichlet values, or their
    /// `deriv`-th time derivative.
    pub fn field_constraints(&self, i: usize, t: f64, deriv: u8) -> Constraints {
        let mut c = Constraints::new();
        let own = self.fields[i].space.constraints();
        let mut seen = std::collections::BTreeSet::new();
        for k in 0..own.len() {
            let (dof, cols, vals) = own.row(k);
            let masters: Vec<(i32, f64)> = cols.iter().copied().zip(vals.iter().copied()).collect();
            let g = own
                .rhs
                .as_ref()
                .map(|r| if deriv == 0 { r[k] } else { 0.0 });
            c.push(dof, &masters, g);
            seen.insert(dof);
        }
        for bc in self.bcs.iter().filter(|b| b.field == i) {
            let v: Vec<Val> = bc.values.iter().map(|v| v.dt(deriv)).collect();
            for (dof, x) in bc.dofs.iter().zip(&bc.points) {
                if seen.insert(*dof) {
                    c.push(*dof, &[], Some(v[*dof as usize % v.len()].at(x, t)));
                }
            }
        }
        c
    }

    /// The constraints of the whole system.
    pub fn constraints(&self, t: f64, deriv: u8) -> Constraints {
        let mut c = Constraints::new();
        for (i, f) in self.fields.iter().enumerate() {
            let own = self.field_constraints(i, t, deriv);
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
        c
    }

    /// True when some constraint value changes in time.
    pub fn constraints_vary(&self) -> bool {
        self.bcs
            .iter()
            .any(|b| b.values.iter().any(Val::depends_on_t))
    }

    /// Constrained dofs, ascending.
    pub fn constrained(&self) -> Vec<i32> {
        let c = self.constraints(0.0, 0);
        let mut v: Vec<i32> = (0..c.len()).map(|k| c.row(k).0).collect();
        v.sort();
        v
    }

    /// The first boundary point where given values (by field, component
    /// and point; `None` = not given) differ from the constraint values at
    /// `t`: field, point, given, wanted.
    pub fn constraint_mismatch(
        &self,
        given: &Given<'_>,
        t: f64,
    ) -> Option<(String, [f64; 3], f64, f64)> {
        for bc in &self.bcs {
            for (k, x) in bc.points.iter().enumerate() {
                let comp = bc.dofs[k] as usize % bc.values.len();
                let Some(a) = given(bc.field, comp, x) else {
                    continue;
                };
                let b = bc.value(k).at(x, t);
                if (a - b).abs() > 1e-9 * (1.0 + a.abs().max(b.abs())) {
                    return Some((self.fields[bc.field].def.name.clone(), *x, a, b));
                }
            }
        }
        None
    }

    fn sources<'a>(
        &'a self,
        k: &RefKernel,
        u: Option<&'a [f64]>,
        extra: &'a BTreeMap<String, Vec<f64>>,
    ) -> Res<Vec<CoeffSource<'a>>> {
        let mut out = Vec::new();
        for c in &k.needs().coefficients {
            // The unknowns are State in residuals and Known in Jacobians.
            let field = match c.source {
                CoefSource::Coef => None,
                _ => self.field(&c.name),
            };
            let given = extra.get(&c.name);
            let s = if let (Some(f), None) = (field, given) {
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
            } else if let Some(v) = self.consts.get(&c.name) {
                CoeffSource::Constant(v)
            } else if let Some((size, f)) = self.funcs.get(&c.name) {
                CoeffSource::Function {
                    size: *size,
                    f: f.as_ref() as &PointFn,
                }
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

    /// Plans for the parts of `op` that no operator of the problem has.
    fn more_plans(&self, ctx: &TaskCtx, op: &Op) -> Res<BTreeMap<PlanKey, AssemblyPlan>> {
        let mut out = BTreeMap::new();
        for p in &op.parts {
            if !out.contains_key(&p.key) {
                let (f, kind, tags) = &p.key;
                let cons = self.field_constraints(*f, 0.0, 0);
                let space = &self.fields[*f].space;
                let plan =
                    AssemblyPlan::new(ctx, space, *kind, tags, Some(&cons), 0).map_err(asm)?;
                out.insert(p.key.clone(), plan);
            }
        }
        Ok(out)
    }

    /// A term's matrix over the system's pattern, constraints folded.
    pub fn term_matrix(&self, ctx: &TaskCtx, op: &Op, at: At<'_>) -> Res<CsrMatrix> {
        let plans = self.more_plans(ctx, op)?;
        let cons = self.constraints(at.t, 0);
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
        fold_vector(&self.constraints(at.t, 0), &y).map_err(asm)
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

    /// Runs `f` with the integrals of `sum c_k op_k` over `plans`.
    fn with_integrals<R>(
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
        let sources = parts
            .iter()
            .map(|(_, p)| self.sources(&p.kernel, at.u, extra))
            .collect::<Res<Vec<_>>>()?;
        let ints: Vec<(&AssemblyPlan, Integral<'_>)> = parts
            .iter()
            .zip(&sources)
            .map(|((c, p), s)| {
                let test = &self.fields[p.key.0];
                let i = Integral {
                    kernel: &p.kernel,
                    test: &test.space,
                    trial: p.trial.map(|j| &*self.fields[j].space),
                    coeffs: s,
                    scale: *c,
                    time: at.t,
                    degree: None,
                    place: self.place(p.key.0, p.trial),
                    rules: test.rules.as_deref(),
                };
                (&plans[&p.key], i)
            })
            .collect();
        f(&ints)
    }

    /// `sum c_k op_k` as a folded matrix (identity rows on constrained
    /// dofs, D-090).
    pub fn matrix(&self, ctx: &TaskCtx, terms: &[(f64, &Op)], at: At<'_>) -> Res<CsrMatrix> {
        let cons = self.constraints(at.t, 0);
        self.with_integrals(&self.plans, terms, at, |ints| {
            if ints.is_empty() {
                let mut m = CsrMatrix::zeros(self.pattern.clone());
                for d in self.constrained() {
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

    /// `sum c_k op_k` with every row and column as assembled, constraints
    /// not applied. It has a pattern of its own.
    pub fn raw_matrix(&self, ctx: &TaskCtx, terms: &[(f64, &Op)], at: At<'_>) -> Res<CsrMatrix> {
        if self.unfolded.get().is_none() {
            let u = self.make_plans(ctx, false)?;
            let _ = self.unfolded.set(u);
        }
        let raw = self.unfolded.get().expect("just set");
        self.with_integrals(&raw.plans, terms, at, |ints| {
            if ints.is_empty() {
                return Ok(CsrMatrix::zeros(raw.pattern.clone()));
            }
            assemble_matrix(ctx, &raw.pattern, ints, None).map_err(asm)
        })
    }

    /// The diagonal lumped matrix of an operator (HRZ, D-101): constrained
    /// entries are 1.
    pub fn lumped(&self, ctx: &TaskCtx, op: &Op, t: f64) -> Res<Vec<f64>> {
        let cons = self.constraints(t, 0);
        self.with_integrals(&self.plans, &[(1.0, op)], At::time(t), |ints| {
            fem_assembly::assemble_hrz(ctx, ints, Some(&cons)).map_err(asm)
        })
    }

    /// `y = sum c_k op_k x`, unfolded, then folded (constrained entries 0).
    pub fn action(
        &self,
        ctx: &TaskCtx,
        terms: &[(f64, &Op)],
        x: &[f64],
        at: At<'_>,
    ) -> Res<Vec<f64>> {
        let y = self.with_integrals(&self.plans, terms, at, |ints| {
            if ints.is_empty() {
                return Ok(vec![0.0; self.n()]);
            }
            apply_action(ctx, ints, x, None).map_err(asm)
        })?;
        fold_vector(&self.constraints(at.t, 0), &y).map_err(asm)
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
        fold_vector(&self.constraints(t, 0), &y).map_err(asm)
    }

    /// A vector form at (t, u), folded (constrained entries 0).
    pub fn vector(&self, ctx: &TaskCtx, op: &Op, at: At<'_>) -> Res<Vec<f64>> {
        let y = self.with_integrals(&self.plans, &[(1.0, op)], at, |ints| {
            if ints.is_empty() {
                return Ok(vec![0.0; self.n()]);
            }
            assemble_vector(ctx, ints, None).map_err(asm)
        })?;
        fold_vector(&self.constraints(at.t, 0), &y).map_err(asm)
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
        let mut c = self.constraints(t, deriv);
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
        v: &[Val],
        t: f64,
        deriv: u8,
    ) -> Res<(CsrMatrix, Vec<f64>)> {
        let field = &self.fields[i];
        let space = &*field.space;
        let mut sym = fem_form::Symbols::new(self.mesh.dim, self.mesh.gdim);
        sym.length_unit = self.mesh.length_unit();
        sym.trial("u", v.len(), Unit::ONE)
            .test("w", "u")
            .coefficient("g", v.len(), Unit::ONE);
        let mf = fem_form::parse_form("inner(u, w)*dx", &sym).map_err(frm)?;
        let lf = fem_form::parse_form("inner(g, w)*dx", &sym).map_err(frm)?;
        let mk = RefKernel::new(&mf, &[0], OutKind::Matrix).map_err(frm)?;
        let lk = RefKernel::new(&lf, &[0], OutKind::Vector).map_err(frm)?;
        let cons = self.field_constraints(i, t, deriv);
        let plan =
            AssemblyPlan::new(ctx, space, MeasureKind::Dx, &[], Some(&cons), 0).map_err(asm)?;
        let pattern =
            Arc::new(fem_assembly::sparsity(space, space, &[&plan], Some(&cons)).map_err(asm)?);
        let f = point_fn(v);
        let g = [CoeffSource::Function {
            size: v.len(),
            f: f.as_ref() as &PointFn,
        }];
        let integral = |kernel, trial, coeffs| Integral {
            kernel,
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
    /// `method = "interpolate"`, D-036).
    pub fn interpolate(&self, i: usize, v: &[Val], t: f64) -> Res<Vec<f64>> {
        let dm = self.fields[i].space.dofmap();
        let pts = dm.dof_coords().ok_or_else(|| {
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
            coefficients: None,
        }
    }

    /// At time `t`, with coefficients a module built.
    pub fn with(t: f64, coefficients: &'a BTreeMap<String, Vec<f64>>) -> At<'a> {
        At {
            t,
            u: None,
            coefficients: Some(coefficients),
        }
    }

    /// At time `t` and state `u`, if there is one.
    pub fn new(t: f64, u: Option<&'a [f64]>) -> At<'a> {
        At {
            t,
            u,
            coefficients: None,
        }
    }
}

fn point_fn(v: &[Val]) -> Box<SendFn> {
    let v = v.to_vec();
    Box::new(move |x: &[f64], t: f64, out: &mut [f64]| {
        for (o, v) in out.iter_mut().zip(&v) {
            *o = v.at(x, t);
        }
    })
}

/// The `[[bc]]` tables as Dirichlet conditions on dofs.
pub fn dirichlet(
    ctx: &TaskCtx,
    mesh: &Mesh,
    fields: &[FieldSpace],
    doc: &ProblemFile,
    ucx: &UnitCtx,
    d: &mut Diags,
) -> Vec<DirichletBc> {
    let mut bcs = Vec::new();
    for (k, bc) in doc.bc.iter().enumerate() {
        let p = format!("bc[{k}]");
        let Some(i) = fields.iter().position(|f| f.def.name == bc.field) else {
            d.error(
                codes::PLAN_PROBLEM,
                &format!("{p}.field"),
                format!("{} is not an unknown field", bc.field),
            );
            continue;
        };
        let def = &fields[i].def;
        if bc.use_.is_some() {
            d.error(
                codes::PLAN_PROBLEM,
                &format!("{p}.use"),
                "bc modules are not run by this kernel build; give a value for the kernel's Dirichlet default",
            );
            continue;
        }
        let Some(v) = &bc.value else {
            d.error(
                codes::PLAN_PROBLEM,
                &p,
                "bc entries without a value (Dirichlet) are not run by this kernel build",
            );
            continue;
        };
        let comp = bc.params.get("component").map(|c| c.as_u64());
        let comp = match comp {
            None => None,
            Some(Some(c)) if (c as usize) < def.ncomp => Some(c as usize),
            Some(_) => {
                d.error(
                    codes::PLAN_PROBLEM,
                    &format!("{p}.params.component"),
                    format!("component must be 0 to {}", def.ncomp - 1),
                );
                continue;
            }
        };
        let values = match comp {
            None => ucx.values(v, def.ncomp),
            Some(_) => ucx.value(v).map(|v| vec![v; def.ncomp]),
        };
        let values = match values {
            Ok(v) => v,
            Err(e) => {
                d.error(codes::PLAN_PROBLEM, &format!("{p}.value"), e);
                continue;
            }
        };
        let u = values[0].unit();
        if u != def.unit && ucx.check == fem_plan::units::Check::Error {
            d.error(
                codes::UNITS_MISMATCH,
                &format!("{p}.value"),
                format!(
                    "value has unit {}, the field has {}",
                    u.canonical(),
                    def.unit.canonical()
                ),
            );
        }
        let names: Vec<String> = match &bc.on {
            BcOn::String(s) => vec![s.clone()],
            BcOn::Array(a) => a.clone(),
        };
        let tags = match tag_ids(mesh, &names) {
            Ok(t) => t,
            Err(e) => {
                d.error(codes::PLAN_PROBLEM, &format!("{p}.on"), e);
                continue;
            }
        };
        match dirichlet_dofs(ctx, &fields[i].space, &tags, comp) {
            Ok((dofs, points)) => bcs.push(DirichletBc {
                field: i,
                dofs,
                points,
                values,
            }),
            Err(e) => d.object(&e, &p),
        }
    }
    bcs
}

/// Dofs in the closure of the boundary facets tagged `tags` (all
/// components, or component `comp`), with their points.
fn dirichlet_dofs(
    ctx: &TaskCtx,
    space: &FunctionSpace,
    tags: &[i32],
    comp: Option<usize>,
) -> Res<(Vec<i32>, Vec<[f64; 3]>)> {
    let plan = AssemblyPlan::new(ctx, space, MeasureKind::Ds, tags, None, 0).map_err(asm)?;
    let mesh = space.mesh();
    let dm = space.dofmap();
    let bs = dm.block_size();
    let pts = dm.dof_coords().ok_or_else(|| {
        ErrorObject::new(codes::PLAN_PROBLEM, "Dirichlet values need a nodal space")
    })?;
    let mut nodes = std::collections::BTreeSet::new();
    for w in &plan.work {
        let b = w.block as usize;
        let el = &space.elements()[b];
        let cell = mesh.blocks()[b]
            .refcell()
            .ok_or_else(|| ErrorObject::new(codes::PLAN_PROBLEM, "polyhedral cell"))?;
        let fd = cell.dim - 1;
        let fv = &cell.sub_entities(fd)[w.facet as usize];
        let mut local: Vec<u16> = el.entity_dofs(fd, w.facet as usize).to_vec();
        for v in fv.iter() {
            local.extend_from_slice(el.entity_dofs(0, *v as usize));
        }
        for d in 1..fd {
            for (e, verts) in cell.sub_entities(d).iter().enumerate() {
                if verts.iter().all(|x| fv.contains(x)) {
                    local.extend_from_slice(el.entity_dofs(d, e));
                }
            }
        }
        for &c in &w.cells {
            let cn = dm.cell(c as usize);
            for &l in &local {
                // entity_dofs lists local nodes; each carries bs dofs.
                let node = cn[l as usize];
                nodes.insert(node);
            }
        }
    }
    let mut dofs = Vec::new();
    let mut points = Vec::new();
    for n in nodes {
        for c in 0..bs {
            if comp.is_none_or(|k| k == c) {
                dofs.push(n * bs as i32 + c as i32);
                points.push(pts[n as usize]);
            }
        }
    }
    Ok((dofs, points))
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

impl std::fmt::Debug for DirichletBc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirichletBc")
            .field("field", &self.field)
            .field("dofs", &self.dofs.len())
            .field("values", &self.values)
            .finish()
    }
}

impl std::fmt::Debug for System {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("System")
            .field("dofs", &self.n())
            .field("bcs", &self.bcs)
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

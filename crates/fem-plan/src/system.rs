//! The discretized system, built right after meshing: mesh, the default
//! Lagrange space, Dirichlet constraints, reference kernels per measure,
//! assembly plans and one sparsity pattern (D-030, D-090, LLD 12). The
//! core.* services and the stationary solve assemble through it.

use std::collections::BTreeMap;
use std::sync::Arc;

use fem_assembly::{
    AssemblyPlan, CoeffSource, CsrMatrix, Integral, Pattern, PointFn, apply_action,
    assemble_matrix, assemble_vector, fold_vector, sparsity,
};
use fem_form::{CoefSource, LocalKernel, MeasureKind, OutKind, RefKernel, WeakForm};
use fem_ids::codes;
use fem_mesh::{Mesh, Topology};
use fem_runtime::TaskCtx;
use fem_schema::ErrorObject;
use fem_schema::generated::problem::{BcOn, ProblemFile};
use fem_space::{Constraints, DefaultSpace, Element, FunctionSpace, Lagrange};
use fem_units::Unit;

use crate::diag::Diags;
use crate::lower::Forms;
use crate::units::{UnitCtx, Val};

type Res<T> = Result<T, ErrorObject>;

/// A point function that can move to a worker thread.
type SendFn = dyn Fn(&[f64], f64, &mut [f64]) + Send + Sync;

fn asm(e: fem_assembly::AssemblyError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string()).with_stage("assemble")
}

/// One part of an operator: the terms on one measure, one kernel.
pub struct Part {
    /// Measure kind and tags.
    pub key: (MeasureKind, Vec<i32>),
    /// The kernel.
    pub kernel: RefKernel,
}

/// An operator: a matrix or vector form split by measure.
pub struct Op {
    /// Its parts.
    pub parts: Vec<Part>,
    /// Matrix or vector.
    pub out: OutKind,
    /// Unit of its entries (the form's unit).
    pub unit: Unit,
}

/// A Dirichlet condition, resolved to dofs.
pub struct DirichletBc {
    /// Constrained dofs, ascending.
    pub dofs: Vec<i32>,
    /// The point of each dof.
    pub points: Vec<[f64; 3]>,
    /// The value.
    pub value: Val,
}

/// Everything the solve stage assembles with.
pub struct System {
    /// The mesh.
    pub mesh: Arc<Mesh>,
    /// The space of the unknown.
    pub space: Arc<FunctionSpace>,
    /// The lowered forms (re-lowered for the mesh's dimensions).
    pub forms: Forms,
    /// Dirichlet conditions.
    pub bcs: Vec<DirichletBc>,
    /// Plans by measure key.
    pub plans: BTreeMap<(MeasureKind, Vec<i32>), AssemblyPlan>,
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
    funcs: BTreeMap<String, Box<SendFn>>,
}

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

fn op_of(form: &WeakForm, out: OutKind, mesh: &Mesh, unit: Unit) -> Result<Op, String> {
    let mut groups: BTreeMap<(MeasureKind, Vec<i32>), Vec<usize>> = BTreeMap::new();
    for (i, t) in form.terms.iter().enumerate() {
        let tags = tag_ids(mesh, &t.measure.tags)?;
        groups.entry((t.measure.kind, tags)).or_default().push(i);
    }
    let mut parts = Vec::new();
    for (key, terms) in groups {
        // A matrix kernel skips the terms without the trial function; skip
        // groups that have none at all.
        match RefKernel::new(form, &terms, out) {
            Ok(kernel) => parts.push(Part { key, kernel }),
            Err(e) if out == OutKind::Matrix && e.to_string().contains("trial") => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(Op { parts, out, unit })
}

impl System {
    /// Builds the system on a fresh mesh. Errors are plan-time errors that
    /// needed the mesh (tags, constraint match, ...).
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        ctx: &TaskCtx,
        mesh: Arc<Mesh>,
        forms: Forms,
        doc: &ProblemFile,
        ucx: &UnitCtx,
        d: &mut Diags,
    ) -> Option<System> {
        let topo = Arc::new(Topology::new(mesh.clone()));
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
            match Lagrange::on(cell.clone(), forms.field.degree) {
                Ok(l) => elements.push(Arc::new(l.blocked(forms.field.ncomp))),
                Err(e) => {
                    d.error(
                        e.code(),
                        &format!("fields.{}.space.degree", forms.field.name),
                        e.to_string(),
                    );
                    return None;
                }
            }
        }
        let space = match FunctionSpace::build(
            ctx,
            topo,
            elements,
            Arc::new(DefaultSpace { renumber: false }),
            forms.field.unit,
        ) {
            Ok(s) => Arc::new(s),
            Err(e) => {
                d.error(e.code(), "fields", e.to_string());
                return None;
            }
        };
        // Dirichlet conditions.
        let mut bcs = Vec::new();
        for (k, bc) in doc.bc.iter().enumerate() {
            let p = format!("bc[{k}]");
            if bc.field != forms.field.name {
                d.error(
                    codes::PLAN_PROBLEM,
                    &format!("{p}.field"),
                    format!(
                        "{} is not the unknown field ({})",
                        bc.field, forms.field.name
                    ),
                );
                continue;
            }
            if bc.use_.is_some() {
                d.error(
                    codes::PLAN_PROBLEM,
                    &format!("{p}.use"),
                    "bc modules are planned in M4; give a value for the kernel's Dirichlet default",
                );
                continue;
            }
            let Some(v) = &bc.value else {
                d.error(
                    codes::PLAN_PROBLEM,
                    &p,
                    "a bc needs a value (Dirichlet) in this kernel build",
                );
                continue;
            };
            let value = match ucx.value(v) {
                Ok(v) => v,
                Err(e) => {
                    d.error(codes::PLAN_PROBLEM, &format!("{p}.value"), e);
                    continue;
                }
            };
            let u = value.unit();
            if u != forms.field.unit && ucx.check == crate::units::Check::Error {
                d.error(
                    codes::UNITS_MISMATCH,
                    &format!("{p}.value"),
                    format!(
                        "value has unit {}, the field has {}",
                        u.canonical(),
                        forms.field.unit.canonical()
                    ),
                );
            }
            let names: Vec<String> = match &bc.on {
                BcOn::String(s) => vec![s.clone()],
                BcOn::Array(a) => a.clone(),
            };
            let tags = match tag_ids(&mesh, &names) {
                Ok(t) => t,
                Err(e) => {
                    d.error(codes::PLAN_PROBLEM, &format!("{p}.on"), e);
                    continue;
                }
            };
            let comp = bc
                .params
                .get("component")
                .and_then(|c| c.as_u64())
                .map(|c| c as usize);
            match dirichlet_dofs(ctx, &space, &tags, comp) {
                Ok((dofs, points)) => bcs.push(DirichletBc {
                    dofs,
                    points,
                    value,
                }),
                Err(e) => d.object(&e, &p),
            }
        }
        // Operators.
        let mut named = BTreeMap::new();
        let unit = forms.form.unit;
        let fail = |e: String, d: &mut Diags| {
            d.error(codes::PLAN_PROBLEM, "equations.weak_form", e);
        };
        if let Some(cv) = &forms.time.classical {
            for (name, idx) in [("M", cv.m), ("C", cv.c), ("K", cv.k)] {
                if let Some(i) = idx {
                    let a = &forms.time.atoms[i];
                    match op_of(&a.form, OutKind::Matrix, &mesh, a.form.unit) {
                        Ok(op) => {
                            named.insert(name.to_string(), op);
                        }
                        Err(e) => fail(e, d),
                    }
                }
            }
        }
        let stationary = forms.max_order == 0.0;
        let (residual, jacobian) = if stationary {
            match (
                op_of(&forms.form, OutKind::Vector, &mesh, unit),
                op_of(&forms.jacobian, OutKind::Matrix, &mesh, unit),
            ) {
                (Ok(r), Ok(j)) => (r, j),
                (Err(e), _) | (_, Err(e)) => {
                    fail(e, d);
                    return None;
                }
            }
        } else {
            let empty = || Op {
                parts: vec![],
                out: OutKind::Vector,
                unit,
            };
            (
                empty(),
                Op {
                    parts: vec![],
                    out: OutKind::Matrix,
                    unit,
                },
            )
        };
        let rhs = match &forms.time.rhs {
            Some(f) => match op_of(f, OutKind::Vector, &mesh, unit) {
                Ok(o) => Some(o),
                Err(e) => {
                    fail(e, d);
                    None
                }
            },
            None => None,
        };
        let rhs_jacobian = match (&forms.time.rhs, forms.nonlinear) {
            (Some(f), true) => match fem_form::derivative(f, &forms.field.name)
                .map_err(|e| e.to_string())
                .and_then(|j| op_of(&j, OutKind::Matrix, &mesh, unit))
            {
                Ok(o) => Some(o),
                Err(e) => {
                    fail(e, d);
                    None
                }
            },
            _ => None,
        };
        if d.has_errors() {
            return None;
        }
        let mut sys = System {
            mesh,
            space,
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
            named,
            residual,
            jacobian,
            rhs,
            rhs_jacobian,
            consts: BTreeMap::new(),
            funcs: BTreeMap::new(),
        };
        for (n, v) in &sys.forms.coeffs {
            match v {
                Val::Const(c, _) => {
                    sys.consts.insert(n.clone(), vec![*c]);
                }
                Val::Expr(e, _) => {
                    let e = e.clone();
                    let f: Box<SendFn> = Box::new(move |x: &[f64], t: f64, out: &mut [f64]| {
                        out[0] = e.eval(x, t);
                    });
                    sys.funcs.insert(n.clone(), f);
                }
            }
        }
        // Plans and the pattern.
        let cons = sys.constraints(0.0, 0);
        let mut keys: Vec<(MeasureKind, Vec<i32>)> = Vec::new();
        for op in sys.ops() {
            for p in &op.parts {
                if !keys.contains(&p.key) {
                    keys.push(p.key.clone());
                }
            }
        }
        keys.sort();
        for k in keys {
            match AssemblyPlan::new(ctx, &sys.space, k.0, &k.1, Some(&cons), 0) {
                Ok(p) => {
                    sys.plans.insert(k, p);
                }
                Err(e) => {
                    d.object(&asm(e), "equations.weak_form");
                    return None;
                }
            }
        }
        let mat_plans: Vec<&AssemblyPlan> = sys
            .ops()
            .filter(|o| o.out == OutKind::Matrix)
            .flat_map(|o| o.parts.iter().map(|p| &sys.plans[&p.key]))
            .collect();
        let mut uniq: Vec<&AssemblyPlan> = Vec::new();
        for p in mat_plans {
            if !uniq.iter().any(|q| std::ptr::eq(*q, p)) {
                uniq.push(p);
            }
        }
        if uniq.is_empty() {
            uniq.extend(sys.plans.values());
        }
        match sparsity(&sys.space, &sys.space, &uniq, Some(&cons)) {
            Ok(p) => sys.pattern = Arc::new(p),
            Err(e) => {
                d.object(&asm(e), "equations.weak_form");
                return None;
            }
        }
        Some(sys)
    }

    fn ops(&self) -> impl Iterator<Item = &Op> {
        self.named
            .values()
            .chain([&self.residual, &self.jacobian])
            .chain(self.rhs.iter())
            .chain(self.rhs_jacobian.iter())
    }

    /// Dofs.
    pub fn n(&self) -> usize {
        self.space.num_dofs()
    }

    /// The constraints at time `t`: the space's own (hanging nodes) and
    /// the Dirichlet values, or their `deriv`-th time derivative.
    pub fn constraints(&self, t: f64, deriv: u8) -> Constraints {
        let mut c = Constraints::new();
        let own = self.space.constraints();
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
        for bc in &self.bcs {
            let v = bc.value.dt(deriv);
            for (dof, x) in bc.dofs.iter().zip(&bc.points) {
                if seen.insert(*dof) {
                    c.push(*dof, &[], Some(v.at(x, t)));
                }
            }
        }
        c
    }

    /// True when some constraint value changes in time.
    pub fn constraints_vary(&self) -> bool {
        self.bcs.iter().any(|b| b.value.depends_on_t())
    }

    /// Constrained dofs, ascending.
    pub fn constrained(&self) -> Vec<i32> {
        let c = self.constraints(0.0, 0);
        let mut v: Vec<i32> = (0..c.len()).map(|k| c.row(k).0).collect();
        v.sort();
        v
    }

    fn sources<'a>(&'a self, k: &RefKernel, u: Option<&'a [f64]>) -> Res<Vec<CoeffSource<'a>>> {
        let mut out = Vec::new();
        for c in &k.needs().coefficients {
            let s = match c.source {
                CoefSource::Coef => {
                    if let Some(v) = self.consts.get(&c.name) {
                        CoeffSource::Constant(v)
                    } else if let Some(f) = self.funcs.get(&c.name) {
                        CoeffSource::Function {
                            size: 1,
                            f: f.as_ref() as &PointFn,
                        }
                    } else {
                        return Err(ErrorObject::new(
                            codes::FORM_UNKNOWN_SYMBOL,
                            format!("coefficient {} has no value", c.name),
                        ));
                    }
                }
                CoefSource::State => {
                    let Some(u) = u else {
                        return Err(ErrorObject::new(
                            codes::FORM_UNSUPPORTED,
                            format!("this operator depends on {} and needs u", c.name),
                        ));
                    };
                    CoeffSource::Field {
                        space: &self.space,
                        values: u,
                    }
                }
                CoefSource::Known => {
                    return Err(ErrorObject::new(
                        codes::FORM_UNSUPPORTED,
                        format!("known value {} (aux fields, qp_state) is M4", c.name),
                    ));
                }
            };
            out.push(s);
        }
        Ok(out)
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

    /// `sum c_k op_k` as a folded matrix (identity rows on constrained
    /// dofs, D-090).
    pub fn matrix(
        &self,
        ctx: &TaskCtx,
        terms: &[(f64, &Op)],
        t: f64,
        u: Option<&[f64]>,
    ) -> Res<CsrMatrix> {
        let cons = self.constraints(t, 0);
        let srcs: Vec<Vec<Vec<CoeffSource<'_>>>> = terms
            .iter()
            .map(|(_, op)| {
                op.parts
                    .iter()
                    .map(|p| self.sources(&p.kernel, u))
                    .collect::<Res<Vec<_>>>()
            })
            .collect::<Res<_>>()?;
        let mut ints = Vec::new();
        for ((c, op), ss) in terms.iter().zip(&srcs) {
            for (p, s) in op.parts.iter().zip(ss) {
                ints.push((
                    &self.plans[&p.key],
                    self.integral(&p.kernel, s, *c, t, true),
                ));
            }
        }
        if ints.is_empty() {
            let mut m = CsrMatrix::zeros(self.pattern.clone());
            for d in self.constrained() {
                if let Some(k) = self.pattern.find(d as usize, d) {
                    m.data[k] = 1.0;
                }
            }
            return Ok(m);
        }
        assemble_matrix(ctx, &self.pattern, &ints, Some(&cons)).map_err(asm)
    }

    fn integral<'a>(
        &'a self,
        k: &'a RefKernel,
        s: &'a [CoeffSource<'a>],
        scale: f64,
        t: f64,
        mat: bool,
    ) -> Integral<'a> {
        Integral {
            kernel: k,
            test: &self.space,
            trial: mat.then_some(&*self.space),
            coeffs: s,
            scale,
            time: t,
            degree: None,
        }
    }

    /// `y = sum c_k op_k x`, unfolded, then folded (constrained entries 0).
    pub fn action(
        &self,
        ctx: &TaskCtx,
        terms: &[(f64, &Op)],
        x: &[f64],
        t: f64,
        u: Option<&[f64]>,
    ) -> Res<Vec<f64>> {
        let srcs: Vec<Vec<Vec<CoeffSource<'_>>>> = terms
            .iter()
            .map(|(_, op)| {
                op.parts
                    .iter()
                    .map(|p| self.sources(&p.kernel, u))
                    .collect::<Res<Vec<_>>>()
            })
            .collect::<Res<_>>()?;
        let mut ints = Vec::new();
        for ((c, op), ss) in terms.iter().zip(&srcs) {
            for (p, s) in op.parts.iter().zip(ss) {
                ints.push((
                    &self.plans[&p.key],
                    self.integral(&p.kernel, s, *c, t, true),
                ));
            }
        }
        let y = if ints.is_empty() {
            vec![0.0; self.n()]
        } else {
            apply_action(ctx, &ints, x, None).map_err(asm)?
        };
        fold_vector(&self.constraints(t, 0), &y).map_err(asm)
    }

    /// A vector form at (t, u), folded (constrained entries 0).
    pub fn vector(&self, ctx: &TaskCtx, op: &Op, t: f64, u: Option<&[f64]>) -> Res<Vec<f64>> {
        let srcs: Vec<Vec<CoeffSource<'_>>> = op
            .parts
            .iter()
            .map(|p| self.sources(&p.kernel, u))
            .collect::<Res<_>>()?;
        let ints: Vec<_> = op
            .parts
            .iter()
            .zip(&srcs)
            .map(|(p, s)| {
                (
                    &self.plans[&p.key],
                    self.integral(&p.kernel, s, 1.0, t, false),
                )
            })
            .collect();
        let y = if ints.is_empty() {
            vec![0.0; self.n()]
        } else {
            assemble_vector(ctx, &ints, None).map_err(asm)?
        };
        fold_vector(&self.constraints(t, 0), &y).map_err(asm)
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

    /// The L2 projection of `v` (initial data, D-036): `M u = (v, w)`
    /// with the constraints at t0 applied. Uses the mass matrix of the
    /// space with a Gauss rule; the linear solve is the caller's.
    pub fn projection_system(&self, ctx: &TaskCtx, v: &Val, t: f64) -> Res<(CsrMatrix, Vec<f64>)> {
        let sym = {
            let mut s = fem_form::Symbols::new(
                self.space.topology().dim(),
                self.forms.form.graph.ctx().gdim,
            );
            s.length_unit = self.forms.form.graph.ctx().length;
            s.trial("u", self.forms.field.ncomp, Unit::ONE)
                .test("w", "u")
                .coefficient("g", 1, Unit::ONE);
            s
        };
        let mass_src = if self.forms.field.ncomp == 1 {
            "u*w*dx"
        } else {
            "inner(u, w)*dx"
        };
        let load_src = if self.forms.field.ncomp == 1 {
            "g*w*dx"
        } else {
            "g*w[0]*dx"
        };
        let bad = |e: fem_form::FormError| ErrorObject::new(e.code(), e.to_string());
        let mf = fem_form::parse_form(mass_src, &sym).map_err(bad)?;
        let lf = fem_form::parse_form(load_src, &sym).map_err(bad)?;
        let mk = RefKernel::new(&mf, &[0], OutKind::Matrix).map_err(bad)?;
        let lk = RefKernel::new(&lf, &[0], OutKind::Vector).map_err(bad)?;
        let key = (MeasureKind::Dx, Vec::new());
        let plan = self
            .plans
            .get(&key)
            .ok_or_else(|| ErrorObject::new(codes::PLAN_PROBLEM, "the form has no dx term"))?;
        let gc: Vec<f64>;
        let gf: Box<SendFn>;
        let g = match v {
            Val::Const(c, _) => {
                gc = vec![*c];
                CoeffSource::Constant(&gc)
            }
            Val::Expr(e, _) => {
                let e = e.clone();
                gf = Box::new(move |x: &[f64], t: f64, out: &mut [f64]| out[0] = e.eval(x, t));
                CoeffSource::Function {
                    size: 1,
                    f: gf.as_ref() as &PointFn,
                }
            }
        };
        let gs = [g];
        let cons = self.constraints(t, 0);
        let a = assemble_matrix(
            ctx,
            &self.pattern,
            &[(plan, self.integral(&mk, &[], 1.0, t, true))],
            Some(&cons),
        )
        .map_err(asm)?;
        let b = fem_assembly::assemble_vector(
            ctx,
            &[(plan, self.integral(&lk, &gs, 1.0, t, false))],
            Some(&cons),
        )
        .map_err(asm)?;
        Ok((a, b))
    }

    /// Value of `v` at every dof point (interpolation, `method =
    /// "interpolate"`, D-036).
    pub fn interpolate(&self, v: &Val, t: f64) -> Res<Vec<f64>> {
        let pts = self.space.dofmap().dof_coords().ok_or_else(|| {
            ErrorObject::new(
                codes::PLAN_INITIAL_CONDITIONS,
                "the space has no dof points",
            )
        })?;
        let bs = self.space.dofmap().block_size();
        let mut out = vec![0.0; self.n()];
        for (node, x) in pts.iter().enumerate() {
            for c in 0..bs {
                out[node * bs + c] = v.at(x, t);
            }
        }
        Ok(out)
    }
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
            .field("dofs", &self.dofs.len())
            .field("value", &self.value)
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

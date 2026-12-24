//! The LocalKernel plug (D-063, D-086) and the reference evaluator (L-38).
//!
//! A kernel gets plain numbers for a batch of cells or facets (a
//! [`CellBatch`]) and writes local matrices or vectors. The reference
//! evaluator flattens the graph once into a tape of steps in dependency
//! order. Each step then runs over the whole batch at once: every
//! quadrature point of every cell, in one contiguous array per step, so
//! the loops vectorise and a module operator gets one call per batch
//! (D-086). Steps that do not depend on the test or trial basis function
//! run once per batch, steps that depend on only one of them once per
//! basis function, and only the rest for every pair (invariant hoisting);
//! their arrays are reused from pair to pair.
//!
//! Interior facets (dS) are two-sided: the batch holds the '+' side in its
//! usual fields and the '-' side in [`CellBatch::minus`]; local dofs are
//! the '+' cell's followed by the '-' cell's.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use smallvec::SmallVec;

use crate::check::{Deg, degree};
use crate::error::{FormError, Result};
use crate::eval::{Val, apply};
use crate::graph::{DepSet, ExprId, GeomQty, Graph, NodeKind, Side};
use crate::lower::{MeasureKind, WeakForm, text};
use crate::ops::Op;
use crate::shape::Shape;

/// What a kernel produces.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OutKind {
    /// Local matrices (n, rows = test dofs, cols = trial dofs).
    Matrix,
    /// Local vectors (n, test dofs).
    Vector,
    /// One number per cell.
    Scalar,
}

/// Where a coefficient's values come from.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CoefSource {
    /// A named coefficient.
    Coef,
    /// A known value (previous step, aux field, qp_state, current iterate).
    Known,
    /// The current value of a trial field (vector kernels of nonlinear forms).
    State,
}

/// One coefficient a kernel reads.
#[derive(Clone, Debug, PartialEq)]
pub struct CoefNeed {
    /// Its name.
    pub name: String,
    /// Where it comes from.
    pub source: CoefSource,
    /// Shape at a point.
    pub shape: Shape,
    /// True when its gradient is needed too.
    pub grad: bool,
}

/// Geometry a kernel reads besides det J and J^-1.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GeomNeeds {
    /// Physical points.
    pub x: bool,
    /// Facet normals.
    pub normal: bool,
    /// Cell sizes.
    pub h: bool,
}

/// What a kernel needs in its batches.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelNeeds {
    /// Cells or facets.
    pub measure: MeasureKind,
    /// What it writes.
    pub out: OutKind,
    /// Fields whose basis it needs, in the order of [`CellBatch::basis`].
    pub fields: Vec<String>,
    /// Index in `fields` of the test field (rows).
    pub test: Option<usize>,
    /// Index in `fields` of the trial field (columns, matrices only).
    pub trial: Option<usize>,
    /// True when basis derivatives are needed.
    pub basis_derivs: bool,
    /// Coefficients, in the order of [`CellBatch::coeffs`].
    pub coefficients: Vec<CoefNeed>,
    /// Geometry.
    pub geom: GeomNeeds,
    /// The qp_state field the kernel writes, if any (D-041).
    pub qp_state: Option<QpNeed>,
    /// Module operators the kernel calls, each needing an [`OpEval`]
    /// (D-032).
    pub ext_ops: Vec<String>,
}

/// A qp_state field a kernel writes at every quadrature point.
#[derive(Clone, Debug, PartialEq)]
pub struct QpNeed {
    /// The field.
    pub name: String,
    /// Shape at a point.
    pub shape: Shape,
}

impl KernelNeeds {
    /// Length of the output for `batch`.
    pub fn out_len(&self, batch: &CellBatch) -> Result<usize> {
        let size = |i: Option<usize>| -> Result<usize> {
            match i {
                None => Ok(1),
                Some(i) => batch
                    .basis
                    .get(i)
                    .map(|b| {
                        let minus = batch
                            .minus
                            .as_ref()
                            .and_then(|m| m.basis.get(i))
                            .map_or(0, |m| m.ndofs * m.block);
                        b.ndofs * b.block
                            + if self.measure == MeasureKind::DS {
                                minus
                            } else {
                                0
                            }
                    })
                    .ok_or_else(|| {
                        FormError::Unsupported(format!(
                            "the batch has no basis for field {}",
                            self.fields[i]
                        ))
                    }),
            }
        };
        Ok(batch.n_cells
            * match self.out {
                OutKind::Matrix => size(self.test)? * size(self.trial)?,
                OutKind::Vector => size(self.test)?,
                OutKind::Scalar => 1,
            })
    }
}

/// Reference basis of one field: scalar functions, repeated over `block`
/// components (local dof `a * block + k` is function `a` in component `k`).
#[derive(Copy, Clone, Debug)]
pub struct BasisView<'a> {
    /// Scalar basis functions.
    pub ndofs: usize,
    /// Components (1 for a scalar field).
    pub block: usize,
    /// Reference dimension.
    pub dim: usize,
    /// Values `[q * ndofs + a]`.
    pub values: &'a [f64],
    /// Reference derivatives `[(q * ndofs + a) * dim + r]` (may be empty).
    pub derivs: &'a [f64],
}

/// Geometry at the quadrature points of a batch.
#[derive(Copy, Clone, Debug)]
pub struct GeomView<'a> {
    /// Space dimension.
    pub gdim: usize,
    /// Reference dimension.
    pub dim: usize,
    /// Points `[(c * Q + q) * gdim + i]` (may be empty).
    pub x: &'a [f64],
    /// Measure factor `[c * Q + q]` (|det J|, or the facet measure).
    pub detj: &'a [f64],
    /// `[((c * Q + q) * dim + r) * gdim + i]` = dξ_r/dx_i.
    pub jinv: &'a [f64],
    /// Facet normals `[(c * Q + q) * gdim + i]` (may be empty).
    pub normal: &'a [f64],
    /// Cell sizes `[c]` (may be empty).
    pub h: &'a [f64],
}

/// A coefficient at the quadrature points.
#[derive(Copy, Clone, Debug)]
pub struct CoefView<'a> {
    /// Values `[(c * Q + q) * size + s]`.
    pub values: &'a [f64],
    /// Physical gradients `[((c * Q + q) * size + s) * gdim + i]` (may be empty).
    pub grads: &'a [f64],
}

/// Plain numbers for a batch of cells (D-086), filled by fem-assembly.
#[derive(Copy, Clone, Debug)]
pub struct CellBatch<'a> {
    /// Cells in the batch.
    pub n_cells: usize,
    /// Quadrature points per cell.
    pub n_qp: usize,
    /// Quadrature weights (Q,).
    pub qweights: &'a [f64],
    /// Basis per field, in the order of [`KernelNeeds::fields`].
    pub basis: &'a [BasisView<'a>],
    /// Geometry.
    pub geom: GeomView<'a>,
    /// Coefficients, in the order of [`KernelNeeds::coefficients`].
    pub coeffs: &'a [CoefView<'a>],
    /// Current time.
    pub time: f64,
    /// Which cells or facets these are.
    pub items: Items<'a>,
    /// The '-' side of interior facets (dS only).
    pub minus: Option<SideView<'a>>,
    /// The qp_state field the kernel writes: the step's trial copy (D-041,
    /// LLD 7 step staging), `[(c * Q + q) * size + s]`.
    pub qp_state: Option<QpStateView<'a>>,
}

/// The cells or facets of a batch in the mesh. A kernel that computes from
/// the other arrays alone does not need them, so they may be empty.
#[derive(Copy, Clone, Debug, Default)]
pub struct Items<'a> {
    /// Cells; on facets those of the '+' side.
    pub cells: &'a [i32],
    /// The facet's number in its '+' cell.
    pub facet: u8,
    /// Cells of the '-' side.
    pub minus: &'a [i32],
}

/// What differs on the '-' side of an interior facet. Points, weights,
/// the facet measure and x are shared; the normal there is -n('+').
#[derive(Copy, Clone, Debug)]
pub struct SideView<'a> {
    /// Basis per field, at the facet points seen from the '-' cell.
    pub basis: &'a [BasisView<'a>],
    /// J^-1 of the '-' cell, laid out like [`GeomView::jinv`].
    pub jinv: &'a [f64],
    /// Coefficients from the '-' cell, laid out like [`CellBatch::coeffs`].
    pub coeffs: &'a [CoefView<'a>],
    /// Sizes of the '-' cells (may be empty).
    pub h: &'a [f64],
}

/// A writable per-point array shared by reference, so a batch stays a
/// plain `Copy` value. Each kernel call writes it from one thread.
#[derive(Copy, Clone, Debug)]
pub struct QpStateView<'a> {
    /// Values per point.
    pub size: usize,
    /// `[(c * Q + q) * size + s]`.
    pub values: &'a [Cell<f64>],
}

impl<'a> QpStateView<'a> {
    /// A view of `values` (the trial copy's slice for these cells).
    pub fn new(values: &'a mut [f64], size: usize) -> QpStateView<'a> {
        QpStateView {
            size,
            values: Cell::from_mut(values).as_slice_of_cells(),
        }
    }

    /// The values as plain numbers.
    pub fn to_vec(&self) -> Vec<f64> {
        self.values.iter().map(Cell::get).collect()
    }
}

/// Where a kernel writes (overwritten, not added to).
#[derive(Debug)]
pub enum LocalOut<'a> {
    /// (n, rows, cols)
    Matrix(&'a mut [f64]),
    /// (n, rows)
    Vector(&'a mut [f64]),
    /// (n,)
    Scalar(&'a mut [f64]),
}

/// The plug between forms and assembly (D-063): the reference evaluator
/// implements it, and so do compiled kernels loaded through fem-host.
pub trait LocalKernel: Send + Sync {
    /// What the kernel needs in a batch.
    fn needs(&self) -> &KernelNeeds;
    /// Evaluates one batch.
    fn eval(&self, batch: &CellBatch, out: LocalOut) -> Result<()>;
    /// True when [`LocalKernel::eval_action`] works (D-089).
    fn has_action(&self) -> bool {
        false
    }
    /// The matrices times `u`, one vector per cell, without making them.
    /// `u` holds the local dofs of the trial field cell after cell, `out`
    /// those of the test field.
    fn eval_action(&self, _batch: &CellBatch, _u: &[f64], _out: &mut [f64]) -> Result<()> {
        Err(FormError::Unsupported("the kernel has no action".into()))
    }
    /// It also takes interior facets between cells of different types.
    fn any_sides(&self) -> bool {
        false
    }
}

/// The evaluation of a module operator for the reference evaluator
/// (D-032): fem-host backs it with one batched call to the operator's
/// module per batch.
pub trait OpEval: Send + Sync {
    /// Evaluates the operator at `n` points. `args[k]` holds `n * size_k`
    /// values, point after point; `out` gets `n * result size`.
    fn eval(&self, n: usize, args: &[&[f64]], out: &mut [f64]) -> Result<()>;
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Deriv {
    Value,
    Grad,
    Div,
    Curl,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Arg {
    Test,
    Trial,
}

#[derive(Clone, Debug)]
enum Step {
    Const(f64),
    /// Coefficient `k` from the given side (`Plus` = the batch's own).
    Coef(usize, Deriv, Side),
    /// The current test or trial basis function; on interior facets only
    /// its value on one side (`None`: both sides, i.e. not on dS).
    Basis(Arg, Deriv, Option<Side>),
    Geom(GeomQty, Side),
    Op(Op, SmallVec<[usize; 3]>),
    Ext(String, SmallVec<[usize; 3]>),
    Fd(String, usize, SmallVec<[usize; 3]>),
}

/// One step of the tape; its result lives in the slot with its index.
#[derive(Clone, Debug)]
struct TapeStep {
    step: Step,
    shape: Shape,
    /// Bit 0: depends on the test function, bit 1: on the trial function.
    level: u8,
}

/// The reference evaluator for some terms of a form (one measure).
pub struct RefKernel {
    needs: KernelNeeds,
    steps: Vec<TapeStep>,
    roots: Vec<usize>,
    update: Option<usize>,
    ops: BTreeMap<String, Arc<dyn OpEval>>,
}

impl std::fmt::Debug for RefKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RefKernel")
            .field("needs", &self.needs)
            .field("steps", &self.steps.len())
            .field("ops", &self.ops.keys().collect::<Vec<_>>())
            .finish()
    }
}

fn unsupported(msg: String) -> FormError {
    FormError::Unsupported(msg)
}

/// Builds the tape: one step per (node, side), in dependency order.
struct Builder<'f> {
    g: &'f Graph,
    out: OutKind,
    measure: MeasureKind,
    needs: KernelNeeds,
    steps: Vec<TapeStep>,
    memo: HashMap<(u32, Option<Side>), usize>,
    /// Read trial fields as their current values even in a matrix kernel
    /// (qp_state updates).
    trial_as_state: bool,
}

impl Builder<'_> {
    fn emit(&mut self, step: Step, shape: Shape, level: u8) -> usize {
        self.steps.push(TapeStep { step, shape, level });
        self.steps.len() - 1
    }

    fn level(&self, slots: &[usize]) -> u8 {
        slots.iter().fold(0, |l, s| l | self.steps[*s].level)
    }

    fn coef_index(&mut self, name: &str, src: CoefSource, shape: Shape, grad: bool) -> usize {
        let needs = &mut self.needs;
        match needs
            .coefficients
            .iter()
            .position(|c| c.name == name && c.source == src)
        {
            Some(i) => {
                needs.coefficients[i].grad |= grad;
                i
            }
            None => {
                needs.coefficients.push(CoefNeed {
                    name: name.into(),
                    source: src,
                    shape,
                    grad,
                });
                needs.coefficients.len() - 1
            }
        }
    }

    /// A field or coefficient, or a derivative of one; `None` if `x` is
    /// not a leaf.
    fn leaf(
        &mut self,
        x: ExprId,
        d: Deriv,
        side: Option<Side>,
        shape: Shape,
    ) -> Result<Option<usize>> {
        let ln = self.g.node(x);
        let ds = self.measure == MeasureKind::DS;
        let name = text(self.g, x);
        let need_side = || {
            unsupported(format!(
                "on interior facets (dS) write {name}('+'), {name}('-'), jump({name}) or avg({name}) instead of {name} alone"
            ))
        };
        let (arg, level) = match &ln.kind {
            NodeKind::Test(_) if self.out == OutKind::Scalar => {
                return Err(unsupported(format!(
                    "a qp_state update cannot use the test function {name}"
                )));
            }
            NodeKind::Test(_) => (Arg::Test, 1),
            NodeKind::Trial(_) if self.out == OutKind::Matrix && !self.trial_as_state => {
                (Arg::Trial, 2)
            }
            NodeKind::Trial(c) | NodeKind::Coef(c) | NodeKind::Known(c) => {
                if ds && side.is_none() && d != Deriv::Value {
                    return Err(need_side());
                }
                let src = match &ln.kind {
                    NodeKind::Trial(_) => CoefSource::State,
                    NodeKind::Coef(_) => CoefSource::Coef,
                    _ => CoefSource::Known,
                };
                // A bare coefficient on dS takes the '+' value (like UFL's
                // default restriction of continuous coefficients).
                let k = self.coef_index(c, src, ln.shape, d != Deriv::Value);
                let side = side.unwrap_or(Side::Plus);
                return Ok(Some(self.emit(Step::Coef(k, d, side), shape, 0)));
            }
            _ => return Ok(None),
        };
        if ds && side.is_none() {
            return Err(need_side());
        }
        self.needs.basis_derivs |= d != Deriv::Value;
        Ok(Some(self.emit(Step::Basis(arg, d, side), shape, level)))
    }

    fn args(&mut self, args: &[ExprId], side: Option<Side>) -> Result<SmallVec<[usize; 3]>> {
        let mut out = SmallVec::new();
        for a in args {
            out.push(self.compile(*a, side)?);
        }
        Ok(out)
    }

    fn compile(&mut self, id: ExprId, side: Option<Side>) -> Result<usize> {
        if let Some(&s) = self.memo.get(&(id.0, side)) {
            return Ok(s);
        }
        let g = self.g;
        let n = g.node(id);
        let ds = self.measure == MeasureKind::DS;
        let facets_only = |what: &str| {
            unsupported(format!(
                "{what} exists only on interior facets (dS), not in {}",
                text(g, id)
            ))
        };
        let slot = match &n.kind {
            NodeKind::Const(x) => self.emit(Step::Const(*x), n.shape, 0),
            NodeKind::Coef(_) | NodeKind::Trial(_) | NodeKind::Test(_) | NodeKind::Known(_) => {
                self.leaf(id, Deriv::Value, side, n.shape)?.expect("leaf")
            }
            NodeKind::Geom(q) => {
                match q {
                    GeomQty::X => self.needs.geom.x = true,
                    GeomQty::N if self.measure != MeasureKind::Dx => self.needs.geom.normal = true,
                    GeomQty::N => {
                        return Err(unsupported(
                            "the normal n exists only on facets (ds, dS)".into(),
                        ));
                    }
                    GeomQty::H => self.needs.geom.h = true,
                    GeomQty::T => {}
                    GeomQty::Alpha => {
                        return Err(unsupported(
                            "alpha may appear only in dt_dist weights".into(),
                        ));
                    }
                }
                self.emit(Step::Geom(*q, side.unwrap_or(Side::Plus)), n.shape, 0)
            }
            NodeKind::Time(..) => {
                return Err(unsupported(
                    "time derivatives are not evaluated by a kernel".into(),
                ));
            }
            NodeKind::Op(op @ (Op::Grad | Op::Div | Op::Curl), args) => {
                let d = match op {
                    Op::Grad => Deriv::Grad,
                    Op::Div => Deriv::Div,
                    _ => Deriv::Curl,
                };
                // grad(u('-')) is grad(u)('-').
                let (x, side) = match &g.node(args[0]).kind {
                    NodeKind::Op(Op::Restrict(s), inner) if ds && side.is_none() => {
                        (inner[0], Some(*s))
                    }
                    _ => (args[0], side),
                };
                match self.leaf(x, d, side, n.shape)? {
                    Some(s) => s,
                    None => {
                        return Err(unsupported(format!(
                            "{}({}): the reference evaluator takes derivatives of fields and coefficients only, not of compound expressions",
                            op.json_name(),
                            text(g, args[0])
                        )));
                    }
                }
            }
            NodeKind::Op(Op::Restrict(s), args) => {
                if !ds {
                    return Err(facets_only("a side restriction ('+' or '-')"));
                }
                if side.is_some() {
                    return Err(unsupported(format!(
                        "{} is restricted to a side twice",
                        text(g, id)
                    )));
                }
                self.compile(args[0], Some(*s))?
            }
            NodeKind::Op(op @ (Op::Jump | Op::Avg), args) => {
                if !ds {
                    return Err(facets_only(&op.json_name()));
                }
                if side.is_some() {
                    return Err(unsupported(format!(
                        "{} is inside a side restriction",
                        text(g, id)
                    )));
                }
                let a = self.compile(args[0], Some(Side::Plus))?;
                let b = self.compile(args[0], Some(Side::Minus))?;
                let lv = self.level(&[a, b]);
                if *op == Op::Jump {
                    let nb = self.emit(
                        Step::Op(Op::Neg, SmallVec::from_slice(&[b])),
                        n.shape,
                        self.steps[b].level,
                    );
                    self.emit(
                        Step::Op(Op::Add, SmallVec::from_slice(&[a, nb])),
                        n.shape,
                        lv,
                    )
                } else {
                    let sum = self.emit(
                        Step::Op(Op::Add, SmallVec::from_slice(&[a, b])),
                        n.shape,
                        lv,
                    );
                    let half = self.emit(Step::Const(0.5), Shape::Scalar, 0);
                    self.emit(
                        Step::Op(Op::Mul, SmallVec::from_slice(&[half, sum])),
                        n.shape,
                        lv,
                    )
                }
            }
            NodeKind::Op(Op::Ext(name), args) => {
                let slots = self.args(args, side)?;
                if !self.needs.ext_ops.contains(name) {
                    self.needs.ext_ops.push(name.clone());
                }
                let lv = self.level(&slots);
                self.emit(Step::Ext(name.clone(), slots), n.shape, lv)
            }
            NodeKind::Op(Op::Fd(name, k), args) => {
                let slots = self.args(args, side)?;
                if !self.needs.ext_ops.contains(name) {
                    self.needs.ext_ops.push(name.clone());
                }
                let lv = self.level(&slots);
                self.emit(Step::Fd(name.clone(), *k as usize, slots), n.shape, lv)
            }
            NodeKind::Op(op, args) => {
                let slots = self.args(args, side)?;
                let lv = self.level(&slots);
                self.emit(Step::Op(op.clone(), slots), n.shape, lv)
            }
        };
        self.memo.insert((id.0, side), slot);
        Ok(slot)
    }
}

impl RefKernel {
    /// Builds the evaluator for `terms` (indices into `form.terms`, all on
    /// the same measure). `Matrix` evaluates the bilinear part (terms
    /// linear in the trial function; terms without it are skipped);
    /// `Vector` evaluates the residual with trial fields read as their
    /// current values.
    pub fn new(form: &WeakForm, terms: &[usize], out: OutKind) -> Result<RefKernel> {
        let g = &form.graph;
        if terms.is_empty() {
            return Err(unsupported("a kernel needs at least one term".into()));
        }
        if out == OutKind::Scalar {
            return Err(FormError::NotSupported(
                "functionals (scalar output) are not supported yet by the reference evaluator"
                    .into(),
            ));
        }
        let measure = form.terms[terms[0]].measure.kind;
        let mut roots = Vec::new();
        for &t in terms {
            let term = &form.terms[t];
            if term.measure.kind != measure {
                return Err(unsupported(
                    "all terms of one kernel must use the same measure".into(),
                ));
            }
            let n = g.node(term.expr);
            if n.deps.has(DepSet::TIME) {
                return Err(unsupported(format!(
                    "term {} has a time derivative; evaluate the TimeSystem atoms from split_time instead",
                    form.term_text(t)
                )));
            }
            if out == OutKind::Matrix {
                match degree(g, term.expr, &|_, n| matches!(n.kind, NodeKind::Trial(_))) {
                    Deg::Zero => continue,
                    Deg::Lin => {}
                    Deg::Other => {
                        return Err(unsupported(format!(
                            "term {} is not linear in the trial function; take derivative() first",
                            form.term_text(t)
                        )));
                    }
                }
            }
            roots.push(term.expr);
        }
        // Reachable nodes, in index (dependency) order.
        let mut reach = vec![false; g.len()];
        for r in &roots {
            mark(g, *r, &mut reach);
        }
        let mut tests = BTreeMap::new();
        let mut trials = BTreeMap::new();
        for (i, n) in g.nodes().iter().enumerate() {
            if !reach[i] {
                continue;
            }
            match &n.kind {
                NodeKind::Test(v) => {
                    tests.insert(v.clone(), ());
                }
                NodeKind::Trial(u) if out == OutKind::Matrix => {
                    trials.insert(u.clone(), ());
                }
                _ => {}
            }
        }
        if tests.len() > 1 {
            return Err(unsupported(
                "terms of one kernel must use one test function; split them by test function"
                    .into(),
            ));
        }
        if trials.len() > 1 {
            return Err(unsupported(
                "terms of one matrix kernel must use one trial field; split them by field".into(),
            ));
        }
        let test_name = tests.keys().next().cloned();
        let test_field = test_name.as_ref().map(|v| {
            form.test_fields
                .get(v)
                .cloned()
                .unwrap_or_else(|| v.clone())
        });
        let trial_field = trials.keys().next().cloned();
        let mut fields: Vec<String> = Vec::new();
        let mut field_index = |f: &Option<String>| -> Option<usize> {
            f.as_ref()
                .map(|f| match fields.iter().position(|x| x == f) {
                    Some(i) => i,
                    None => {
                        fields.push(f.clone());
                        fields.len() - 1
                    }
                })
        };
        let test = field_index(&test_field);
        let trial = field_index(&trial_field);
        let needs = KernelNeeds {
            measure,
            out,
            fields,
            test,
            trial,
            basis_derivs: false,
            coefficients: Vec::new(),
            geom: GeomNeeds::default(),
            qp_state: None,
            ext_ops: Vec::new(),
        };
        let mut b = Builder {
            g,
            out,
            measure,
            needs,
            steps: Vec::new(),
            memo: HashMap::new(),
            trial_as_state: false,
        };
        let roots = roots
            .iter()
            .map(|r| b.compile(*r, None))
            .collect::<Result<Vec<_>>>()?;
        for r in &roots {
            if b.steps[*r].shape != Shape::Scalar {
                return Err(unsupported("a term must be a scalar".into()));
            }
        }
        Ok(RefKernel {
            needs: b.needs,
            steps: b.steps,
            roots,
            update: None,
            ops: BTreeMap::new(),
        })
    }

    /// A kernel that only writes `expr` (a node of `form.graph`) into the
    /// qp_state field `field` at every quadrature point of every cell
    /// (D-041); it integrates nothing (scalar output, all zero). Trial
    /// fields are read as their current values.
    pub fn qp_update(form: &WeakForm, field: &str, expr: ExprId) -> Result<RefKernel> {
        let needs = KernelNeeds {
            measure: MeasureKind::Dx,
            out: OutKind::Scalar,
            fields: Vec::new(),
            test: None,
            trial: None,
            basis_derivs: false,
            coefficients: Vec::new(),
            geom: GeomNeeds::default(),
            qp_state: None,
            ext_ops: Vec::new(),
        };
        RefKernel {
            needs,
            steps: Vec::new(),
            roots: Vec::new(),
            update: None,
            ops: BTreeMap::new(),
        }
        .with_qp_update(form, field, expr)
    }

    /// The same kernel, writing also `expr` (a node of the same form's
    /// graph, with no test or trial basis function) into the qp_state
    /// field `field` at every quadrature point (D-041). Assembly passes
    /// the step's trial copy as [`CellBatch::qp_state`] (LLD 7).
    pub fn with_qp_update(self, form: &WeakForm, field: &str, expr: ExprId) -> Result<RefKernel> {
        if self.update.is_some() {
            return Err(unsupported(
                "a kernel writes at most one qp_state field".into(),
            ));
        }
        if self.needs.measure != MeasureKind::Dx {
            return Err(unsupported(
                "qp_state lives at the cell quadrature points; update it from a dx kernel".into(),
            ));
        }
        let out = self.needs.out;
        let mut b = Builder {
            g: &form.graph,
            out: OutKind::Scalar,
            measure: MeasureKind::Dx,
            needs: self.needs,
            steps: self.steps,
            memo: HashMap::new(),
            trial_as_state: true,
        };
        let slot = b.compile(expr, None)?;
        debug_assert_eq!(b.steps[slot].level, 0);
        let shape = b.steps[slot].shape;
        b.needs.qp_state = Some(QpNeed {
            name: field.into(),
            shape,
        });
        b.needs.out = out;
        Ok(RefKernel {
            needs: b.needs,
            steps: b.steps,
            roots: self.roots,
            update: Some(slot),
            ops: self.ops,
        })
    }

    /// Asks for geometry the form itself does not read, for a kernel that
    /// takes this one's place.
    pub fn need_geometry(&mut self, geom: GeomNeeds) {
        self.needs.geom.x |= geom.x;
        self.needs.geom.normal |= geom.normal;
        self.needs.geom.h |= geom.h;
    }

    /// The same kernel with the evaluation of module operator `name`
    /// (fem-host provides it, D-032).
    pub fn with_op(mut self, name: &str, eval: Arc<dyn OpEval>) -> RefKernel {
        self.ops.insert(name.into(), eval);
        self
    }
}

fn mark(g: &Graph, id: ExprId, reach: &mut [bool]) {
    if reach[id.index()] {
        return;
    }
    reach[id.index()] = true;
    for a in g.args(id) {
        mark(g, a, reach);
    }
}

/// Curl from a gradient matrix G[s][i] = ∂u_s/∂x_i.
fn curl(gm: &[f64], size: usize, gdim: usize) -> Val {
    let g = |s: usize, i: usize| gm[s * gdim + i];
    if size == 2 {
        SmallVec::from_slice(&[g(1, 0) - g(0, 1)])
    } else {
        SmallVec::from_slice(&[g(2, 1) - g(1, 2), g(0, 2) - g(2, 0), g(1, 0) - g(0, 1)])
    }
}

/// Everything one batch evaluation reads.
struct Run<'b, 'a> {
    b: &'b CellBatch<'a>,
    /// Points in the batch: cells (or facets) times quadrature points.
    np: usize,
    /// Test and trial dofs on the '+' side (all of them off dS).
    plus_rows: usize,
    plus_cols: usize,
}

fn short(what: &str) -> FormError {
    unsupported(format!("the batch lacks {what} or it is too short"))
}

fn slice<'x>(v: &'x [f64], len: usize, what: &str) -> Result<&'x [f64]> {
    v.get(..len).ok_or_else(|| short(what))
}

impl RefKernel {
    fn basis_step(
        &self,
        r: &Run,
        arg: Arg,
        d: Deriv,
        side: Option<Side>,
        l: usize,
        out: &mut [f64],
    ) -> Result<()> {
        let b = r.b;
        let (fi, nplus) = match arg {
            Arg::Test => (self.needs.test, r.plus_rows),
            Arg::Trial => (self.needs.trial, r.plus_cols),
        };
        let fi = fi.ok_or_else(|| short("a basis"))?;
        let (here, local) = if l < nplus {
            (Side::Plus, l)
        } else {
            (Side::Minus, l - nplus)
        };
        if side.is_some_and(|s| s != here) {
            return Ok(()); // zero on the other side
        }
        let (view, jinv) = match here {
            Side::Plus => (b.basis.get(fi), b.geom.jinv),
            Side::Minus => {
                let m = b.minus.as_ref().ok_or_else(|| short("the '-' side"))?;
                (m.basis.get(fi), m.jinv)
            }
        };
        let view = view.ok_or_else(|| short("a basis"))?;
        let (nq, nd, bs) = (b.n_qp, view.ndofs, view.block);
        let (a, k) = (local / bs, local % bs);
        slice(view.values, nq * nd, "basis values")?;
        if d == Deriv::Value {
            for p in 0..r.np {
                out[p * bs + k] = view.values[(p % nq) * nd + a];
            }
            return Ok(());
        }
        let (dim, gd) = (b.geom.dim, b.geom.gdim);
        slice(view.derivs, nq * nd * dim, "basis derivatives")?;
        slice(jinv, r.np * dim * gd, "J^-1")?;
        let mut gx = [0.0f64; 3];
        let size = out.len() / r.np.max(1);
        for p in 0..r.np {
            let q = p % nq;
            gx[..gd].fill(0.0);
            for rr in 0..dim {
                let dphi = view.derivs[(q * nd + a) * dim + rr];
                let row = &jinv[(p * dim + rr) * gd..][..gd];
                for (g, j) in gx.iter_mut().zip(row) {
                    *g += dphi * j;
                }
            }
            let o = &mut out[p * size..(p + 1) * size];
            match d {
                Deriv::Grad => o[k * gd..(k + 1) * gd].copy_from_slice(&gx[..gd]),
                Deriv::Div => o[0] = if k < gd { gx[k] } else { 0.0 },
                Deriv::Curl => {
                    let mut gm = [0.0f64; 9];
                    gm[k * gd..(k + 1) * gd].copy_from_slice(&gx[..gd]);
                    o.copy_from_slice(&curl(&gm[..bs * gd], bs, gd));
                }
                Deriv::Value => unreachable!(),
            }
        }
        Ok(())
    }

    fn coef_step(&self, r: &Run, k: usize, d: Deriv, side: Side, out: &mut [f64]) -> Result<()> {
        let b = r.b;
        let views = match side {
            Side::Plus => b.coeffs,
            Side::Minus => {
                b.minus
                    .as_ref()
                    .ok_or_else(|| short("the '-' side"))?
                    .coeffs
            }
        };
        let view = views.get(k).ok_or_else(|| short("a coefficient"))?;
        let size = self.needs.coefficients[k].shape.size();
        let gd = b.geom.gdim;
        match d {
            Deriv::Value => {
                out.copy_from_slice(slice(view.values, r.np * size, "coefficient values")?)
            }
            Deriv::Grad => out.copy_from_slice(slice(
                view.grads,
                r.np * size * gd,
                "coefficient gradients",
            )?),
            Deriv::Div | Deriv::Curl => {
                let gm = slice(view.grads, r.np * size * gd, "coefficient gradients")?;
                if d == Deriv::Div && size == 1 {
                    return Err(unsupported("div of a scalar".into()));
                }
                let os = out.len() / r.np.max(1);
                for p in 0..r.np {
                    let g = &gm[p * size * gd..(p + 1) * size * gd];
                    let o = &mut out[p * os..(p + 1) * os];
                    if d == Deriv::Div {
                        o[0] = (0..size.min(gd)).map(|s| g[s * gd + s]).sum();
                    } else {
                        o.copy_from_slice(&curl(g, size, gd));
                    }
                }
            }
        }
        Ok(())
    }

    fn geom_step(&self, r: &Run, q: GeomQty, side: Side, out: &mut [f64]) -> Result<()> {
        let b = r.b;
        let gd = b.geom.gdim;
        match q {
            GeomQty::X => out.copy_from_slice(slice(b.geom.x, r.np * gd, "x")?),
            GeomQty::N => {
                out.copy_from_slice(slice(b.geom.normal, r.np * gd, "normals")?);
                if side == Side::Minus {
                    out.iter_mut().for_each(|x| *x = -*x);
                }
            }
            GeomQty::H => {
                let h = match side {
                    Side::Plus => b.geom.h,
                    Side::Minus => b.minus.as_ref().ok_or_else(|| short("the '-' side"))?.h,
                };
                let h = slice(h, b.n_cells, "h")?;
                for (p, o) in out.iter_mut().enumerate() {
                    *o = h[p / b.n_qp];
                }
            }
            GeomQty::T => out.fill(b.time),
            GeomQty::Alpha => unreachable!(),
        }
        Ok(())
    }

    fn op_eval(&self, name: &str) -> Result<&Arc<dyn OpEval>> {
        self.ops.get(name).ok_or_else(|| {
            unsupported(format!(
                "module operator '{name}' has no evaluation service; the reference evaluator needs its provider to offer one"
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_step<'v>(
        &self,
        r: &Run,
        st: &TapeStep,
        i: usize,
        j: usize,
        get: &dyn Fn(usize) -> &'v [f64],
        out: &mut [f64],
    ) -> Result<()> {
        let np = r.np;
        match &st.step {
            Step::Const(x) => out.fill(*x),
            Step::Geom(q, side) => self.geom_step(r, *q, *side, out)?,
            Step::Coef(k, d, side) => self.coef_step(r, *k, *d, *side, out)?,
            Step::Basis(arg, d, side) => {
                let l = if *arg == Arg::Test { i } else { j };
                self.basis_step(r, *arg, *d, *side, l, out)?
            }
            Step::Op(op, args) => {
                let a: SmallVec<[&[f64]; 3]> = args.iter().map(|s| get(*s)).collect();
                let sz: SmallVec<[usize; 3]> =
                    args.iter().map(|s| self.steps[*s].shape.size()).collect();
                match (op, a.as_slice(), sz.as_slice()) {
                    (Op::Add, [x, y], _) => {
                        for ((o, x), y) in out.iter_mut().zip(*x).zip(*y) {
                            *o = x + y;
                        }
                    }
                    (Op::Neg, [x], _) => {
                        for (o, x) in out.iter_mut().zip(*x) {
                            *o = -x;
                        }
                    }
                    (Op::Mul, [x, y], [1, s]) | (Op::Mul, [y, x], [s, 1]) => {
                        let s = *s;
                        for p in 0..np {
                            let xp = x[p];
                            for t in 0..s {
                                out[p * s + t] = xp * y[p * s + t];
                            }
                        }
                    }
                    (Op::Divide, [x, y], [s, 1]) => {
                        let s = *s;
                        for p in 0..np {
                            let yp = y[p];
                            for t in 0..s {
                                out[p * s + t] = x[p * s + t] / yp;
                            }
                        }
                    }
                    (Op::Inner, [x, y], [s, t]) if s == t => {
                        let s = *s;
                        for (p, o) in out.iter_mut().enumerate() {
                            let xs = &x[p * s..(p + 1) * s];
                            let ys = &y[p * s..(p + 1) * s];
                            *o = xs.iter().zip(ys).map(|(a, b)| a * b).sum();
                        }
                    }
                    _ => {
                        let os = st.shape.size();
                        for p in 0..np {
                            let pa: SmallVec<[(&[f64], Shape); 3]> = args
                                .iter()
                                .zip(&a)
                                .zip(&sz)
                                .map(|((s, v), n)| (&v[p * n..(p + 1) * n], self.steps[*s].shape))
                                .collect();
                            out[p * os..(p + 1) * os].copy_from_slice(&apply(op, &pa)?);
                        }
                    }
                }
            }
            Step::Ext(name, args) => {
                let a: SmallVec<[&[f64]; 3]> = args.iter().map(|s| get(*s)).collect();
                self.op_eval(name)?.eval(np, &a, out)?;
            }
            Step::Fd(name, k, args) => {
                let f = self.op_eval(name)?;
                let n = args.len() - 1;
                let base: SmallVec<[&[f64]; 3]> = args[..n].iter().map(|s| get(*s)).collect();
                let dir = get(args[n]);
                let sz = self.steps[args[*k]].shape.size();
                let x = base[*k];
                // Central difference with a step relative to |x| (D-086).
                let mut h = vec![0.0; np];
                let (mut xp, mut xm) = (x.to_vec(), x.to_vec());
                for (p, hp) in h.iter_mut().enumerate() {
                    let w = p * sz..(p + 1) * sz;
                    let nx = x[w.clone()].iter().map(|v| v * v).sum::<f64>().sqrt();
                    let nd = dir[w.clone()].iter().map(|v| v * v).sum::<f64>().sqrt();
                    if nd > 0.0 {
                        *hp = f64::EPSILON.cbrt() * (1.0 + nx) / nd;
                    }
                    for t in w {
                        xp[t] += *hp * dir[t];
                        xm[t] -= *hp * dir[t];
                    }
                }
                let mut fp = vec![0.0; out.len()];
                let mut fm = vec![0.0; out.len()];
                let mut a: SmallVec<[&[f64]; 3]> = base.iter().copied().collect();
                a[*k] = &xp;
                f.eval(np, &a, &mut fp)?;
                a[*k] = &xm;
                f.eval(np, &a, &mut fm)?;
                let os = st.shape.size();
                for (t, o) in out.iter_mut().enumerate() {
                    let hp = h[t / os];
                    *o = if hp > 0.0 {
                        (fp[t] - fm[t]) / (2.0 * hp)
                    } else {
                        0.0
                    };
                }
            }
        }
        Ok(())
    }

    /// Runs every step of `level` into `cur` (indexed by slot); steps of
    /// other levels are read from `lv`.
    fn run_level(
        &self,
        r: &Run,
        level: u8,
        i: usize,
        j: usize,
        cur: &mut [Vec<f64>],
        lv: [&[Vec<f64>]; 4],
    ) -> Result<()> {
        for (slot, st) in self.steps.iter().enumerate() {
            if st.level != level {
                continue;
            }
            let mut out = std::mem::take(&mut cur[slot]);
            out.clear();
            out.resize(r.np * st.shape.size(), 0.0);
            {
                let cur_ro: &[Vec<f64>] = cur;
                let get = |a: usize| -> &[f64] {
                    let l = self.steps[a].level;
                    if l == level {
                        &cur_ro[a]
                    } else {
                        &lv[l as usize][a]
                    }
                };
                self.eval_step(r, st, i, j, &get, &mut out)?;
            }
            cur[slot] = out;
        }
        Ok(())
    }
}

impl LocalKernel for RefKernel {
    fn needs(&self) -> &KernelNeeds {
        &self.needs
    }

    fn eval(&self, batch: &CellBatch, out: LocalOut) -> Result<()> {
        let len = self.needs.out_len(batch)?;
        let (data, kind) = match out {
            LocalOut::Matrix(d) => (d, OutKind::Matrix),
            LocalOut::Vector(d) => (d, OutKind::Vector),
            LocalOut::Scalar(d) => (d, OutKind::Scalar),
        };
        if kind != self.needs.out {
            return Err(unsupported(format!(
                "kernel writes {:?} but got {:?}",
                self.needs.out, kind
            )));
        }
        if data.len() != len {
            return Err(unsupported(format!(
                "output has length {} but the batch needs {len}",
                data.len()
            )));
        }
        if batch.coeffs.len() < self.needs.coefficients.len() {
            return Err(unsupported(
                "the batch has fewer coefficients than the kernel needs".into(),
            ));
        }
        let ds = self.needs.measure == MeasureKind::DS;
        if ds && batch.minus.is_none() {
            return Err(short("the '-' side of the interior facets"));
        }
        data.fill(0.0);
        let np = batch.n_cells * batch.n_qp;
        let nq = batch.n_qp;
        let dofs = |f: Option<usize>| -> (usize, usize) {
            match f {
                None => (1, 1),
                Some(f) => {
                    let p = batch.basis[f].ndofs * batch.basis[f].block;
                    let m = match (&batch.minus, ds) {
                        (Some(m), true) => m.basis.get(f).map_or(0, |b| b.ndofs * b.block),
                        _ => 0,
                    };
                    (p, p + m)
                }
            }
        };
        let (plus_rows, rows) = dofs(self.needs.test);
        let (plus_cols, cols) = match self.needs.out {
            OutKind::Matrix => dofs(self.needs.trial),
            _ => (1, 1),
        };
        let r = Run {
            b: batch,
            np,
            plus_rows,
            plus_cols,
        };
        let detj = slice(batch.geom.detj, np, "det J")?;
        let qw = slice(batch.qweights, nq, "quadrature weights")?;
        let wq: Vec<f64> = (0..np).map(|p| qw[p % nq] * detj[p].abs()).collect();
        let n = self.steps.len();
        let empty: Vec<Vec<f64>> = vec![Vec::new(); n];
        let mut l0 = empty.clone();
        self.run_level(&r, 0, 0, 0, &mut l0, [&empty, &empty, &empty, &empty])?;
        if let Some(slot) = self.update {
            let qs = batch
                .qp_state
                .as_ref()
                .ok_or_else(|| short("the qp_state array"))?;
            let v = &l0[slot];
            if qs.values.len() != v.len() || qs.size != self.steps[slot].shape.size() {
                return Err(unsupported(format!(
                    "qp_state array has {} values of size {} but the batch needs {} of size {}",
                    qs.values.len(),
                    qs.size,
                    v.len(),
                    self.steps[slot].shape.size()
                )));
            }
            for (c, x) in qs.values.iter().zip(v) {
                c.set(*x);
            }
        }
        if self.roots.is_empty() {
            return Ok(());
        }
        let mut l2: Vec<Vec<Vec<f64>>> = vec![empty.clone(); cols];
        if self.needs.out == OutKind::Matrix {
            for (j, l2j) in l2.iter_mut().enumerate() {
                self.run_level(&r, 2, 0, j, l2j, [&l0, &empty, &empty, &empty])?;
            }
        }
        let mut l1 = empty.clone();
        let mut l3 = empty.clone();
        let mut s = vec![0.0; np];
        for i in 0..rows {
            self.run_level(&r, 1, i, 0, &mut l1, [&l0, &empty, &empty, &empty])?;
            for (j, l2j) in l2.iter().enumerate() {
                self.run_level(&r, 3, i, j, &mut l3, [&l0, &l1, l2j, &empty])?;
                let all = [&l0, &l1, l2j, &l3];
                s.fill(0.0);
                for root in &self.roots {
                    let v = &all[self.steps[*root].level as usize][*root];
                    for (a, b) in s.iter_mut().zip(v) {
                        *a += b;
                    }
                }
                for c in 0..batch.n_cells {
                    let w = &wq[c * nq..(c + 1) * nq];
                    let x = &s[c * nq..(c + 1) * nq];
                    data[(c * rows + i) * cols + j] +=
                        w.iter().zip(x).map(|(a, b)| a * b).sum::<f64>();
                }
            }
        }
        Ok(())
    }
}

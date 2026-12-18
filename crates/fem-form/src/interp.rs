//! The LocalKernel plug (D-063, D-086) and the reference evaluator (L-38).
//!
//! A kernel gets plain numbers for a batch of cells (a [`CellBatch`]) and
//! writes local matrices or vectors. The reference evaluator flattens the
//! graph once into a tape of steps in dependency order and runs it at every
//! quadrature point. Steps that do not depend on the test or trial basis
//! function are computed once per point, steps that depend on only one of
//! them once per basis function, and only the rest for every pair
//! (invariant hoisting).

use std::collections::BTreeMap;

use smallvec::SmallVec;

use crate::check::{Deg, degree};
use crate::error::{FormError, Result};
use crate::eval::{Val, apply};
use crate::graph::{DepSet, ExprId, GeomQty, Graph, NodeKind};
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
                    .map(|b| b.ndofs * b.block)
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
    Coef(usize, Deriv),
    Basis(Arg, Deriv),
    Geom(GeomQty),
    Op(Op, SmallVec<[usize; 3]>),
}

/// The reference evaluator for some terms of a form (one measure).
#[derive(Debug)]
pub struct RefKernel {
    needs: KernelNeeds,
    steps: Vec<(usize, Step, Shape, u8)>, // (slot, step, shape, level)
    roots: Vec<usize>,
    nslots: usize,
}

fn unsupported(msg: String) -> FormError {
    FormError::Unsupported(msg)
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
            return Err(unsupported(
                "the reference evaluator does not evaluate functionals (scalar output) yet".into(),
            ));
        }
        let measure = form.terms[terms[0]].measure.kind;
        if measure == MeasureKind::DS {
            return Err(unsupported(
                "interior-facet terms (dS) are not handled by the reference evaluator yet".into(),
            ));
        }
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
        let mut needs = KernelNeeds {
            measure,
            out,
            fields,
            test,
            trial,
            basis_derivs: false,
            coefficients: Vec::new(),
            geom: GeomNeeds::default(),
        };
        let mut slot_of = vec![usize::MAX; g.len()];
        let mut steps = Vec::new();
        let mut coef_index = |needs: &mut KernelNeeds,
                              name: &str,
                              src: CoefSource,
                              shape: Shape,
                              grad: bool|
         -> usize {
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
        };
        let mut nslots = 0;
        for (i, n) in g.nodes().iter().enumerate() {
            if !reach[i] {
                continue;
            }
            let id = ExprId(i as u32);
            let leaf = |needs: &mut KernelNeeds,
                        coef_index: &mut dyn FnMut(
                &mut KernelNeeds,
                &str,
                CoefSource,
                Shape,
                bool,
            ) -> usize,
                        x: ExprId,
                        d: Deriv|
             -> Result<Option<Step>> {
                let ln = g.node(x);
                Ok(Some(match &ln.kind {
                    NodeKind::Test(_) => {
                        needs.basis_derivs |= d != Deriv::Value;
                        Step::Basis(Arg::Test, d)
                    }
                    NodeKind::Trial(u) if out == OutKind::Matrix => {
                        let _ = u;
                        needs.basis_derivs |= d != Deriv::Value;
                        Step::Basis(Arg::Trial, d)
                    }
                    NodeKind::Trial(u) => Step::Coef(
                        coef_index(needs, u, CoefSource::State, ln.shape, d != Deriv::Value),
                        d,
                    ),
                    NodeKind::Coef(c) => Step::Coef(
                        coef_index(needs, c, CoefSource::Coef, ln.shape, d != Deriv::Value),
                        d,
                    ),
                    NodeKind::Known(c) => Step::Coef(
                        coef_index(needs, c, CoefSource::Known, ln.shape, d != Deriv::Value),
                        d,
                    ),
                    _ => return Ok(None),
                }))
            };
            let step = match &n.kind {
                NodeKind::Const(x) => Step::Const(*x),
                NodeKind::Coef(_) | NodeKind::Trial(_) | NodeKind::Test(_) | NodeKind::Known(_) => {
                    leaf(&mut needs, &mut coef_index, id, Deriv::Value)?.expect("leaf")
                }
                NodeKind::Geom(q) => {
                    match q {
                        GeomQty::X => needs.geom.x = true,
                        GeomQty::N if measure == MeasureKind::Ds => needs.geom.normal = true,
                        GeomQty::N => {
                            return Err(unsupported(
                                "the normal n exists only on facets (ds, dS)".into(),
                            ));
                        }
                        GeomQty::H => needs.geom.h = true,
                        GeomQty::T => {}
                        GeomQty::Alpha => {
                            return Err(unsupported(
                                "alpha may appear only in dt_dist weights".into(),
                            ));
                        }
                    }
                    Step::Geom(*q)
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
                    match leaf(&mut needs, &mut coef_index, args[0], d)? {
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
                NodeKind::Op(op @ (Op::Jump | Op::Avg | Op::Restrict(_) | Op::Ext(_)), _) => {
                    return Err(unsupported(format!(
                        "operator '{}' is not handled by the reference evaluator yet",
                        op.json_name()
                    )));
                }
                NodeKind::Op(op, args) => {
                    // Arguments consumed only by grad/div/curl have no slot.
                    let slots: Result<SmallVec<[usize; 3]>> = args
                        .iter()
                        .map(|a| {
                            let s = slot_of[a.index()];
                            if s == usize::MAX {
                                Err(FormError::Unsupported(format!(
                                    "internal: argument {} has no slot",
                                    a.0
                                )))
                            } else {
                                Ok(s)
                            }
                        })
                        .collect();
                    Step::Op(op.clone(), slots?)
                }
            };
            // grad(u) consumes u; u itself still gets a slot if used elsewhere.
            let level = level_of(n.deps, out);
            slot_of[i] = nslots;
            steps.push((nslots, step, n.shape, level));
            nslots += 1;
        }
        let roots = roots.iter().map(|r| slot_of[r.index()]).collect();
        Ok(RefKernel {
            needs,
            steps,
            roots,
            nslots,
        })
    }
}

fn level_of(d: DepSet, out: OutKind) -> u8 {
    let t = d.has(DepSet::TEST) as u8;
    let u = (out == OutKind::Matrix && d.has(DepSet::TRIAL)) as u8;
    t | (u << 1)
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

struct Point<'b, 'a> {
    b: &'b CellBatch<'a>,
    c: usize,
    q: usize,
}

impl Point<'_, '_> {
    fn row(&self) -> usize {
        self.c * self.b.n_qp + self.q
    }

    /// Physical gradient of scalar basis function `a` of `view`.
    fn grad_phi(&self, view: &BasisView, a: usize) -> Result<SmallVec<[f64; 3]>> {
        let gm = &self.b.geom;
        let (dim, gdim) = (gm.dim, gm.gdim);
        let r = self.row();
        if view.derivs.len() < (self.q * view.ndofs + a + 1) * dim
            || gm.jinv.len() < (r + 1) * dim * gdim
        {
            return Err(unsupported(
                "the batch lacks basis derivatives or J^-1".into(),
            ));
        }
        let mut gx: SmallVec<[f64; 3]> = SmallVec::from_elem(0.0, gdim);
        for (rr, dphi) in view.derivs[(self.q * view.ndofs + a) * dim..][..dim]
            .iter()
            .enumerate()
        {
            for (i, o) in gx.iter_mut().enumerate() {
                *o += dphi * gm.jinv[(r * dim + rr) * gdim + i];
            }
        }
        Ok(gx)
    }

    fn basis(&self, view: &BasisView, l: usize, d: Deriv) -> Result<Val> {
        let bs = view.block;
        let (a, k) = (l / bs, l % bs);
        Ok(match d {
            Deriv::Value => {
                let phi = view.values[self.q * view.ndofs + a];
                if bs == 1 {
                    SmallVec::from_slice(&[phi])
                } else {
                    let mut v: Val = SmallVec::from_elem(0.0, bs);
                    v[k] = phi;
                    v
                }
            }
            Deriv::Grad => {
                let gx = self.grad_phi(view, a)?;
                if bs == 1 {
                    SmallVec::from_slice(&gx)
                } else {
                    let gd = gx.len();
                    let mut v: Val = SmallVec::from_elem(0.0, bs * gd);
                    v[k * gd..(k + 1) * gd].copy_from_slice(&gx);
                    v
                }
            }
            Deriv::Div => SmallVec::from_slice(&[self.grad_phi(view, a)?[k]]),
            Deriv::Curl => {
                let gx = self.grad_phi(view, a)?;
                // grad(u)[s][i] has one nonzero row s = k.
                let mut gm: Val = SmallVec::from_elem(0.0, bs * gx.len());
                gm[k * gx.len()..(k + 1) * gx.len()].copy_from_slice(&gx);
                curl(&gm, bs, gx.len())
            }
        })
    }

    fn coef(&self, view: &CoefView, shape: Shape, d: Deriv) -> Result<Val> {
        let size = shape.size();
        let r = self.row();
        let gdim = self.b.geom.gdim;
        let short = || unsupported("a coefficient view is shorter than the batch".into());
        if d == Deriv::Value {
            return Ok(SmallVec::from_slice(
                view.values
                    .get(r * size..(r + 1) * size)
                    .ok_or_else(short)?,
            ));
        }
        let gm = view
            .grads
            .get(r * size * gdim..(r + 1) * size * gdim)
            .ok_or_else(short)?;
        Ok(match d {
            Deriv::Grad => SmallVec::from_slice(gm),
            Deriv::Div => {
                if size == 1 {
                    return Err(unsupported("div of a scalar".into()));
                }
                SmallVec::from_slice(&[(0..size.min(gdim)).map(|s| gm[s * gdim + s]).sum()])
            }
            Deriv::Curl => curl(gm, size, gdim),
            Deriv::Value => unreachable!(),
        })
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

impl RefKernel {
    #[allow(clippy::too_many_arguments)]
    fn run_level(
        &self,
        level: u8,
        p: &Point,
        i: usize,
        j: usize,
        cur: &mut [Val],
        lv: [&[Val]; 4],
        lv_level: u8,
    ) -> Result<()> {
        let b = p.b;
        for (slot, step, shape, l) in &self.steps {
            if *l != level {
                continue;
            }
            let v: Val = match step {
                Step::Const(x) => SmallVec::from_slice(&[*x]),
                Step::Geom(q) => match q {
                    GeomQty::X => {
                        let gd = b.geom.gdim;
                        SmallVec::from_slice(
                            b.geom
                                .x
                                .get(p.row() * gd..(p.row() + 1) * gd)
                                .ok_or_else(|| unsupported("the batch lacks x".into()))?,
                        )
                    }
                    GeomQty::N => {
                        let gd = b.geom.gdim;
                        SmallVec::from_slice(
                            b.geom
                                .normal
                                .get(p.row() * gd..(p.row() + 1) * gd)
                                .ok_or_else(|| unsupported("the batch lacks normals".into()))?,
                        )
                    }
                    GeomQty::H => SmallVec::from_slice(&[*b
                        .geom
                        .h
                        .get(p.c)
                        .ok_or_else(|| unsupported("the batch lacks h".into()))?]),
                    GeomQty::T => SmallVec::from_slice(&[b.time]),
                    GeomQty::Alpha => unreachable!(),
                },
                Step::Coef(k, d) => p.coef(&b.coeffs[*k], self.needs.coefficients[*k].shape, *d)?,
                Step::Basis(arg, d) => {
                    let (fi, l) = match arg {
                        Arg::Test => (self.needs.test, i),
                        Arg::Trial => (self.needs.trial, j),
                    };
                    let view = fi
                        .and_then(|f| b.basis.get(f))
                        .ok_or_else(|| unsupported("the batch lacks a basis".into()))?;
                    p.basis(view, l, *d)?
                }
                Step::Op(op, args) => {
                    let mut owned: SmallVec<[(Val, Shape); 3]> = SmallVec::new();
                    for a in args {
                        let (_, _, ashape, alevel) = &self.steps[*a];
                        let v = if *alevel == lv_level {
                            cur[*a].clone()
                        } else {
                            lv[*alevel as usize][*a].clone()
                        };
                        owned.push((v, *ashape));
                    }
                    let refs: SmallVec<[(&[f64], Shape); 3]> =
                        owned.iter().map(|(v, s)| (v.as_slice(), *s)).collect();
                    apply(op, &refs)?
                }
            };
            debug_assert_eq!(v.len(), shape.size());
            cur[*slot] = v;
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
        data.fill(0.0);
        let rows = self
            .needs
            .test
            .map(|f| batch.basis[f].ndofs * batch.basis[f].block)
            .unwrap_or(1);
        let cols = match self.needs.out {
            OutKind::Matrix => self
                .needs
                .trial
                .map(|f| batch.basis[f].ndofs * batch.basis[f].block)
                .unwrap_or(1),
            _ => 1,
        };
        let empty: Vec<Val> = vec![SmallVec::new(); self.nslots];
        let mut l0 = empty.clone();
        let mut l1 = empty.clone();
        let mut l2: Vec<Vec<Val>> = vec![empty.clone(); cols];
        let mut l3 = empty.clone();
        for c in 0..batch.n_cells {
            for q in 0..batch.n_qp {
                let p = Point { b: batch, c, q };
                let w = batch.qweights[q] * batch.geom.detj[c * batch.n_qp + q].abs();
                self.run_level(0, &p, 0, 0, &mut l0, [&empty, &empty, &empty, &empty], 0)?;
                if self.needs.out == OutKind::Matrix {
                    for (j, l2j) in l2.iter_mut().enumerate() {
                        self.run_level(2, &p, 0, j, l2j, [&l0, &empty, &empty, &empty], 2)?;
                    }
                }
                for i in 0..rows {
                    self.run_level(1, &p, i, 0, &mut l1, [&l0, &empty, &empty, &empty], 1)?;
                    for (j, l2j) in l2.iter().enumerate().take(cols) {
                        self.run_level(3, &p, i, j, &mut l3, [&l0, &l1, l2j, &empty], 3)?;
                        let all = [&l0, &l1, l2j, &l3];
                        let mut s = 0.0;
                        for r in &self.roots {
                            let lvl = self.steps[*r].3 as usize;
                            s += all[lvl][*r][0];
                        }
                        data[(c * rows + i) * cols + j] += w * s;
                    }
                }
            }
        }
        Ok(())
    }
}

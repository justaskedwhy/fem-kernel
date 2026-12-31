//! The expression graph: every node has a known shape, unit and dependency
//! set. Identical sub-expressions are stored once (hash-consing, L-39), and
//! numbers are folded where that is exact.

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use fem_units::Unit;
use smallvec::SmallVec;

use crate::error::{FormError, Result};
use crate::eval;
use crate::ops::{Op, infer};
use crate::shape::Shape;
use crate::symbols::OpSig;

/// Index of a node in a [`Graph`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExprId(pub u32);

impl ExprId {
    /// As an index.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Side of an interior facet.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Side {
    /// `'+'`
    Plus,
    /// `'-'`
    Minus,
}

/// Geometric and parameter quantities.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GeomQty {
    /// Coordinates `x`.
    X,
    /// Facet normal `n`.
    N,
    /// The size of the cell, `cell_size`.
    H,
    /// Time `t`.
    T,
    /// The order variable `alpha` of distributed-order weights (D-031).
    Alpha,
}

impl GeomQty {
    /// The name in the text and in JSON.
    pub fn name(self) -> &'static str {
        match self {
            GeomQty::X => "x",
            GeomQty::N => "n",
            GeomQty::H => "cell_size",
            GeomQty::T => "t",
            GeomQty::Alpha => "alpha",
        }
    }

    pub(crate) fn from_name(n: &str) -> Option<GeomQty> {
        Some(match n {
            "x" => GeomQty::X,
            "n" => GeomQty::N,
            "cell_size" => GeomQty::H,
            "t" => GeomQty::T,
            "alpha" => GeomQty::Alpha,
            _ => return None,
        })
    }
}

/// Time derivative operators (D-031).
#[derive(Copy, Clone, Debug)]
pub enum TimeOp {
    /// Integer order 1 (`dt`) or 2 (`dt2`).
    Dt(u8),
    /// Caputo derivative of order a (`dt_frac(u, a)`).
    Frac(f64),
    /// ∫ w(α) D^α u dα over [a, b] (`dt_dist(u, w, a, b)`).
    Dist {
        /// The weight, an expression in `alpha` (and maybe `x`).
        weight: ExprId,
        /// Lower order.
        a: f64,
        /// Upper order.
        b: f64,
    },
}

impl PartialEq for TimeOp {
    fn eq(&self, o: &TimeOp) -> bool {
        match (self, o) {
            (TimeOp::Dt(a), TimeOp::Dt(b)) => a == b,
            (TimeOp::Frac(a), TimeOp::Frac(b)) => a.to_bits() == b.to_bits(),
            (
                TimeOp::Dist {
                    weight: w1,
                    a: a1,
                    b: b1,
                },
                TimeOp::Dist {
                    weight: w2,
                    a: a2,
                    b: b2,
                },
            ) => w1 == w2 && a1.to_bits() == a2.to_bits() && b1.to_bits() == b2.to_bits(),
            _ => false,
        }
    }
}
impl Eq for TimeOp {}
impl Hash for TimeOp {
    fn hash<H: Hasher>(&self, h: &mut H) {
        match self {
            TimeOp::Dt(k) => (0u8, *k).hash(h),
            TimeOp::Frac(a) => (1u8, a.to_bits()).hash(h),
            TimeOp::Dist { weight, a, b } => (2u8, *weight, a.to_bits(), b.to_bits()).hash(h),
        }
    }
}

/// What a node is.
#[derive(Clone, Debug)]
pub enum NodeKind {
    /// A number (never -0.0, never NaN).
    Const(f64),
    /// A named coefficient.
    Coef(String),
    /// The unknown of a field.
    Trial(String),
    /// A test function.
    Test(String),
    /// A known value: previous step, aux field, qp_state (D-041), or in a
    /// Jacobian the current iterate of the unknown.
    Known(String),
    /// x, n, h, t or alpha.
    Geom(GeomQty),
    /// An operator applied to arguments.
    Op(Op, SmallVec<[ExprId; 3]>),
    /// A time derivative of the argument.
    Time(TimeOp, ExprId),
}

impl PartialEq for NodeKind {
    fn eq(&self, o: &NodeKind) -> bool {
        match (self, o) {
            (NodeKind::Const(a), NodeKind::Const(b)) => a.to_bits() == b.to_bits(),
            (NodeKind::Coef(a), NodeKind::Coef(b))
            | (NodeKind::Trial(a), NodeKind::Trial(b))
            | (NodeKind::Test(a), NodeKind::Test(b))
            | (NodeKind::Known(a), NodeKind::Known(b)) => a == b,
            (NodeKind::Geom(a), NodeKind::Geom(b)) => a == b,
            (NodeKind::Op(a, x), NodeKind::Op(b, y)) => a == b && x == y,
            (NodeKind::Time(a, x), NodeKind::Time(b, y)) => a == b && x == y,
            _ => false,
        }
    }
}
impl Eq for NodeKind {}
impl Hash for NodeKind {
    fn hash<H: Hasher>(&self, h: &mut H) {
        std::mem::discriminant(self).hash(h);
        match self {
            NodeKind::Const(a) => a.to_bits().hash(h),
            NodeKind::Coef(a) | NodeKind::Trial(a) | NodeKind::Test(a) | NodeKind::Known(a) => {
                a.hash(h)
            }
            NodeKind::Geom(g) => g.hash(h),
            NodeKind::Op(op, args) => {
                op.hash(h);
                args.hash(h);
            }
            NodeKind::Time(t, a) => {
                t.hash(h);
                a.hash(h);
            }
        }
    }
}

/// What a node depends on (a small bit set, for fast checks).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct DepSet(pub u8);

impl DepSet {
    /// A trial function.
    pub const TRIAL: DepSet = DepSet(1);
    /// A test function.
    pub const TEST: DepSet = DepSet(2);
    /// A time derivative.
    pub const TIME: DepSet = DepSet(4);
    /// Position: x, n or h.
    pub const X: DepSet = DepSet(8);
    /// The time value t.
    pub const T: DepSet = DepSet(16);
    /// A known value.
    pub const KNOWN: DepSet = DepSet(32);
    /// The order variable alpha.
    pub const ALPHA: DepSet = DepSet(64);
    /// A coefficient.
    pub const COEF: DepSet = DepSet(128);

    /// True when any bit of `o` is set.
    pub fn has(self, o: DepSet) -> bool {
        self.0 & o.0 != 0
    }

    /// Union.
    pub fn or(self, o: DepSet) -> DepSet {
        DepSet(self.0 | o.0)
    }
}

/// One node.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// What it is.
    pub kind: NodeKind,
    /// Its shape.
    pub shape: Shape,
    /// Its unit.
    pub unit: Unit,
    /// What it depends on.
    pub deps: DepSet,
}

/// What the shape and unit rules need to know about the problem.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphCtx {
    /// Reference (cell) dimension.
    pub dim: u8,
    /// Space dimension.
    pub gdim: u8,
    /// Unit of length.
    pub length: Unit,
    /// Unit of time.
    pub time: Unit,
    /// Module operators.
    pub ops: BTreeMap<String, OpSig>,
}

/// The graph.
#[derive(Clone, Debug)]
pub struct Graph {
    ctx: Arc<GraphCtx>,
    nodes: Vec<Node>,
    dedup: HashMap<NodeKind, ExprId>,
}

impl PartialEq for Graph {
    fn eq(&self, o: &Graph) -> bool {
        self.ctx == o.ctx && self.nodes == o.nodes
    }
}

impl Graph {
    /// An empty graph.
    pub fn new(ctx: Arc<GraphCtx>) -> Graph {
        Graph {
            ctx,
            nodes: Vec::new(),
            dedup: HashMap::new(),
        }
    }

    /// The context.
    pub fn ctx(&self) -> &Arc<GraphCtx> {
        &self.ctx
    }

    /// A node.
    pub fn node(&self, id: ExprId) -> &Node {
        &self.nodes[id.index()]
    }

    /// All nodes, in creation order (arguments before users).
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The value of a number node.
    pub fn const_value(&self, id: ExprId) -> Option<f64> {
        match self.node(id).kind {
            NodeKind::Const(x) => Some(x),
            _ => None,
        }
    }

    fn intern(&mut self, kind: NodeKind, shape: Shape, unit: Unit, deps: DepSet) -> ExprId {
        if let Some(&id) = self.dedup.get(&kind) {
            return id;
        }
        let id = ExprId(self.nodes.len() as u32);
        self.dedup.insert(kind.clone(), id);
        self.nodes.push(Node {
            kind,
            shape,
            unit,
            deps,
        });
        id
    }

    /// A dimensionless number.
    pub fn constant(&mut self, x: f64) -> ExprId {
        let x = if x == 0.0 { 0.0 } else { x };
        self.intern(
            NodeKind::Const(x),
            Shape::Scalar,
            Unit::ONE,
            DepSet::default(),
        )
    }

    /// A named leaf (coefficient, trial, test or known) of the given shape and unit.
    pub fn leaf(&mut self, kind: NodeKind, shape: Shape, unit: Unit) -> ExprId {
        let deps = match &kind {
            NodeKind::Coef(_) => DepSet::COEF,
            NodeKind::Trial(_) => DepSet::TRIAL,
            NodeKind::Test(_) => DepSet::TEST,
            NodeKind::Known(_) => DepSet::KNOWN,
            _ => panic!("leaf() takes a coefficient, trial, test or known"),
        };
        self.intern(kind, shape, unit, deps)
    }

    /// x, n, h, t or alpha.
    pub fn geom(&mut self, q: GeomQty) -> ExprId {
        let c = &self.ctx;
        let (shape, unit, deps) = match q {
            GeomQty::X => (Shape::Vector(c.gdim.into()), c.length, DepSet::X),
            GeomQty::N => (Shape::Vector(c.gdim.into()), Unit::ONE, DepSet::X),
            GeomQty::H => (Shape::Scalar, c.length, DepSet::X),
            GeomQty::T => (Shape::Scalar, c.time, DepSet::T),
            GeomQty::Alpha => (Shape::Scalar, Unit::ONE, DepSet::ALPHA),
        };
        self.intern(NodeKind::Geom(q), shape, unit, deps)
    }

    /// `op(args)`, with shape and unit checked; numbers are folded.
    pub fn op(&mut self, op: Op, args: &[ExprId]) -> Result<ExprId> {
        let sig: SmallVec<[(Shape, Unit); 3]> = args
            .iter()
            .map(|a| (self.node(*a).shape, self.node(*a).unit))
            .collect();
        let consts: SmallVec<[Option<f64>; 3]> =
            args.iter().map(|a| self.const_value(*a)).collect();
        let (shape, unit) = infer(&op, &sig, &consts, &self.ctx)?;
        // Exact simplifications.
        match (&op, args) {
            (Op::Mul, [a, b]) if self.const_value(*a) == Some(1.0) => return Ok(*b),
            (Op::Mul, [a, b]) if self.const_value(*b) == Some(1.0) => return Ok(*a),
            (Op::Divide, [a, b]) if self.const_value(*b) == Some(1.0) => return Ok(*a),
            (Op::Pow, [a, b]) if self.const_value(*b) == Some(1.0) => return Ok(*a),
            (Op::Neg, [a]) => {
                if let NodeKind::Op(Op::Neg, inner) = &self.node(*a).kind {
                    return Ok(inner[0]);
                }
            }
            _ => {}
        }
        if consts.iter().all(Option::is_some) && shape == Shape::Scalar && !args.is_empty() {
            let vals: SmallVec<[f64; 3]> = consts.iter().map(|c| c.unwrap_or(0.0)).collect();
            if let Some(x) = eval::fold(&op, &vals) {
                if x.is_finite() {
                    return Ok(self.constant(x));
                }
            }
        }
        let deps = args
            .iter()
            .fold(DepSet::default(), |d, a| d.or(self.node(*a).deps));
        Ok(self.intern(
            NodeKind::Op(op, args.iter().copied().collect()),
            shape,
            unit,
            deps,
        ))
    }

    /// A time derivative of `arg` (D-031).
    pub fn time(&mut self, t: TimeOp, arg: ExprId) -> Result<ExprId> {
        let (shape, unit) = (self.node(arg).shape, self.node(arg).unit);
        let ctx = self.ctx.clone();
        let unit = match t {
            TimeOp::Dt(k) => {
                let tk = ctx
                    .time
                    .powi(k as i8)
                    .map_err(|e| FormError::Units(e.to_string()))?;
                unit.div(tk).map_err(|e| FormError::Units(e.to_string()))?
            }
            TimeOp::Frac(_) | TimeOp::Dist { .. } => {
                if !ctx.time.is_dimensionless() {
                    return Err(FormError::Units(format!(
                        "fractional time derivatives need dimensionless time, but time is in {}; set [units] time_scale",
                        ctx.time.canonical()
                    )));
                }
                if let TimeOp::Dist { weight, .. } = t {
                    let w = self.node(weight);
                    if w.shape != Shape::Scalar || !w.unit.is_dimensionless() {
                        return Err(FormError::Units(format!(
                            "the weight of dt_dist must be a dimensionless scalar, found {} in {}",
                            w.shape,
                            w.unit.canonical()
                        )));
                    }
                }
                unit
            }
        };
        let mut deps = self.node(arg).deps.or(DepSet::TIME);
        if let TimeOp::Dist { weight, .. } = t {
            deps = deps.or(self.node(weight).deps);
        }
        Ok(self.intern(NodeKind::Time(t, arg), shape, unit, deps))
    }

    /// Copies a node of `src` (whose arguments are already mapped by `map`)
    /// into this graph. Shapes and units are kept as they are.
    pub(crate) fn import(&mut self, src: &Node, map: &dyn Fn(ExprId) -> ExprId) -> ExprId {
        let kind = match &src.kind {
            NodeKind::Op(op, args) => {
                NodeKind::Op(op.clone(), args.iter().map(|a| map(*a)).collect())
            }
            NodeKind::Time(TimeOp::Dist { weight, a, b }, x) => NodeKind::Time(
                TimeOp::Dist {
                    weight: map(*weight),
                    a: *a,
                    b: *b,
                },
                map(*x),
            ),
            NodeKind::Time(t, x) => NodeKind::Time(*t, map(*x)),
            k => k.clone(),
        };
        self.intern(kind, src.shape, src.unit, src.deps)
    }

    /// The arguments of a node, in order (including a dt_dist weight).
    pub fn args(&self, id: ExprId) -> SmallVec<[ExprId; 3]> {
        match &self.node(id).kind {
            NodeKind::Op(_, a) => a.clone(),
            NodeKind::Time(TimeOp::Dist { weight, .. }, x) => SmallVec::from_slice(&[*x, *weight]),
            NodeKind::Time(_, x) => SmallVec::from_slice(&[*x]),
            _ => SmallVec::new(),
        }
    }

    /// A new graph holding only what `roots` reach, numbered in depth-first
    /// post-order from the roots in turn. The same form always compacts to
    /// the same graph, whichever way it was built.
    pub fn compact(&self, roots: &[ExprId]) -> (Graph, Vec<ExprId>) {
        let mut out = Graph::new(self.ctx.clone());
        let mut map: Vec<Option<ExprId>> = vec![None; self.nodes.len()];
        let mut new_roots = Vec::with_capacity(roots.len());
        for &r in roots {
            // Iterative post-order DFS.
            let mut stack: Vec<(ExprId, bool)> = vec![(r, false)];
            while let Some((id, expanded)) = stack.pop() {
                if map[id.index()].is_some() {
                    continue;
                }
                if expanded {
                    let m = &map;
                    let nid =
                        out.import(self.node(id), &|a| m[a.index()].expect("argument mapped"));
                    map[id.index()] = Some(nid);
                } else {
                    stack.push((id, true));
                    for a in self.args(id).iter().rev() {
                        if map[a.index()].is_none() {
                            stack.push((*a, false));
                        }
                    }
                }
            }
            new_roots.push(map[r.index()].expect("root mapped"));
        }
        (out, new_roots)
    }
}

/// What [`rewrite`] does with one source node.
#[derive(Clone, Debug)]
pub(crate) enum Rw {
    /// Copy it (with rewritten arguments).
    Keep,
    /// Use the rewrite of another source node instead.
    Redirect(ExprId),
    /// Use this new leaf.
    Leaf(NodeKind, Shape, Unit),
}

/// Copies `id` from `src` into `dst`, applying `f` to every node.
pub(crate) fn rewrite(
    src: &Graph,
    dst: &mut Graph,
    id: ExprId,
    memo: &mut HashMap<ExprId, ExprId>,
    f: &dyn Fn(ExprId, &Node) -> Rw,
) -> Result<ExprId> {
    if let Some(x) = memo.get(&id) {
        return Ok(*x);
    }
    let n = src.node(id);
    let out = match f(id, n) {
        Rw::Redirect(other) => rewrite(src, dst, other, memo, f)?,
        Rw::Leaf(kind, shape, unit) => dst.leaf(kind, shape, unit),
        Rw::Keep => match &n.kind {
            // Arguments may have changed shape-preserving but unit-changing
            // (a time derivative removed): recompute through the rules.
            NodeKind::Op(op, args) => {
                let mut mapped = Vec::with_capacity(args.len());
                for a in args {
                    mapped.push(rewrite(src, dst, *a, memo, f)?);
                }
                dst.op(op.clone(), &mapped)?
            }
            NodeKind::Time(t, x) => {
                let t = match t {
                    TimeOp::Dist { weight, a, b } => TimeOp::Dist {
                        weight: rewrite(src, dst, *weight, memo, f)?,
                        a: *a,
                        b: *b,
                    },
                    t => *t,
                };
                let x = rewrite(src, dst, *x, memo, f)?;
                dst.time(t, x)?
            }
            NodeKind::Geom(q) => dst.geom(*q),
            NodeKind::Const(x) => dst.constant(*x),
            k => dst.leaf(k.clone(), n.shape, n.unit),
        },
    };
    memo.insert(id, out);
    Ok(out)
}

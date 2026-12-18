//! Numeric evaluation of operators on small tensors (row-major), shared by
//! constant folding, weight evaluation and the reference evaluator.

use smallvec::SmallVec;

use crate::error::{FormError, Result};
use crate::graph::{ExprId, GeomQty, Graph, NodeKind};
use crate::ops::Op;
use crate::shape::Shape;

/// A value at one point.
pub(crate) type Val = SmallVec<[f64; 9]>;

/// Γ(x), Lanczos approximation (g = 7, n = 9), relative error about 1e-15.
pub fn gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        std::f64::consts::PI / ((std::f64::consts::PI * x).sin() * gamma(1.0 - x))
    } else {
        let x = x - 1.0;
        let mut a = G[0];
        let t = x + 7.5;
        for (i, g) in G.iter().enumerate().skip(1) {
            a += g / (x + i as f64);
        }
        (2.0 * std::f64::consts::PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * a
    }
}

/// Folds a scalar operator on numbers, when that is meaningful.
pub(crate) fn fold(op: &Op, v: &[f64]) -> Option<f64> {
    Some(match (op, v) {
        (Op::Add, [a, b]) => a + b,
        (Op::Neg, [a]) => -a,
        (Op::Mul, [a, b]) => a * b,
        (Op::Divide, [a, b]) => a / b,
        (Op::Pow, [a, b]) => a.powf(*b),
        (Op::Exp, [a]) => a.exp(),
        (Op::Log, [a]) => a.ln(),
        (Op::Sqrt, [a]) => a.sqrt(),
        (Op::Sin, [a]) => a.sin(),
        (Op::Cos, [a]) => a.cos(),
        (Op::Abs, [a]) => a.abs(),
        (Op::Gamma, [a]) => gamma(*a),
        (Op::Min, [a, b]) => a.min(*b),
        (Op::Max, [a, b]) => a.max(*b),
        (Op::IfElse, [c, a, b]) => {
            if *c > 0.0 {
                *a
            } else {
                *b
            }
        }
        (Op::Indicator, [x, a, b]) => {
            if a <= x && x <= b {
                1.0
            } else {
                0.0
            }
        }
        _ => return None,
    })
}

fn det(a: &[f64], n: usize) -> f64 {
    match n {
        1 => a[0],
        2 => a[0] * a[3] - a[1] * a[2],
        3 => {
            a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6])
                + a[2] * (a[3] * a[7] - a[4] * a[6])
        }
        _ => f64::NAN,
    }
}

/// Adjugate (transpose of the cofactor matrix), so inv = adj / det.
fn adj(a: &[f64], n: usize) -> Val {
    match n {
        1 => SmallVec::from_slice(&[1.0]),
        2 => SmallVec::from_slice(&[a[3], -a[1], -a[2], a[0]]),
        _ => {
            let m = |i: usize, j: usize| a[i * 3 + j];
            let mut o: Val = SmallVec::from_elem(0.0, 9);
            for i in 0..3 {
                for j in 0..3 {
                    // cofactor C_ji
                    let (r1, r2) = ((j + 1) % 3, (j + 2) % 3);
                    let (c1, c2) = ((i + 1) % 3, (i + 2) % 3);
                    o[i * 3 + j] = m(r1, c1) * m(r2, c2) - m(r1, c2) * m(r2, c1);
                }
            }
            o
        }
    }
}

fn transpose(a: &[f64], r: usize, c: usize) -> Val {
    let mut o: Val = SmallVec::from_elem(0.0, r * c);
    for i in 0..r {
        for j in 0..c {
            o[j * r + i] = a[i * c + j];
        }
    }
    o
}

fn matmul(a: &[f64], b: &[f64], r: usize, k: usize, c: usize) -> Val {
    let mut o: Val = SmallVec::from_elem(0.0, r * c);
    for i in 0..r {
        for j in 0..c {
            let mut s = 0.0;
            for l in 0..k {
                s += a[i * k + l] * b[l * c + j];
            }
            o[i * c + j] = s;
        }
    }
    o
}

fn dims(s: Shape) -> (usize, usize) {
    match s {
        Shape::Scalar => (1, 1),
        Shape::Vector(n) => (n as usize, 1),
        Shape::Matrix(r, c) => (r as usize, c as usize),
    }
}

/// Applies an operator to values. Grad, div, curl and facet operators are
/// not handled here (the evaluator treats them as loads).
pub(crate) fn apply(op: &Op, args: &[(&[f64], Shape)]) -> Result<Val> {
    let sc = |v: &[f64]| v[0];
    Ok(match op {
        Op::Add => args[0]
            .0
            .iter()
            .zip(args[1].0)
            .map(|(a, b)| a + b)
            .collect(),
        Op::Neg => args[0].0.iter().map(|a| -a).collect(),
        Op::Mul => {
            let ((a, sa), (b, sb)) = (args[0], args[1]);
            match (sa, sb) {
                (Shape::Scalar, _) => b.iter().map(|x| a[0] * x).collect(),
                (_, Shape::Scalar) => a.iter().map(|x| x * b[0]).collect(),
                _ => {
                    let (r, k) = dims(sa);
                    let (_, c) = dims(sb);
                    matmul(a, b, r, k, c)
                }
            }
        }
        Op::Divide => args[0].0.iter().map(|a| a / args[1].0[0]).collect(),
        Op::Inner => {
            SmallVec::from_slice(&[args[0].0.iter().zip(args[1].0).map(|(a, b)| a * b).sum()])
        }
        Op::Dot => {
            let ((a, sa), (b, sb)) = (args[0], args[1]);
            match (sa, sb) {
                (Shape::Vector(_), Shape::Vector(_)) => {
                    SmallVec::from_slice(&[a.iter().zip(b).map(|(x, y)| x * y).sum()])
                }
                (Shape::Vector(n), Shape::Matrix(_, c)) => matmul(a, b, 1, n as usize, c as usize),
                _ => {
                    let (r, k) = dims(sa);
                    let (_, c) = dims(sb);
                    matmul(a, b, r, k, c)
                }
            }
        }
        Op::Outer => {
            let (a, b) = (args[0].0, args[1].0);
            a.iter()
                .flat_map(|x| b.iter().map(move |y| x * y))
                .collect()
        }
        Op::Cross => {
            let (a, b) = (args[0].0, args[1].0);
            if a.len() == 2 {
                SmallVec::from_slice(&[a[0] * b[1] - a[1] * b[0]])
            } else {
                SmallVec::from_slice(&[
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ])
            }
        }
        Op::Tr => {
            let n = dims(args[0].1).0;
            SmallVec::from_slice(&[(0..n).map(|i| args[0].0[i * n + i]).sum()])
        }
        Op::Det => SmallVec::from_slice(&[det(args[0].0, dims(args[0].1).0)]),
        Op::Inv => {
            let n = dims(args[0].1).0;
            let d = det(args[0].0, n);
            adj(args[0].0, n).iter().map(|x| x / d).collect()
        }
        Op::Cofac => {
            let n = dims(args[0].1).0;
            let a = adj(args[0].0, n);
            transpose(&a, n, n)
        }
        Op::Transpose => {
            let (r, c) = dims(args[0].1);
            transpose(args[0].0, r, c)
        }
        Op::Sym | Op::Skew => {
            let n = dims(args[0].1).0;
            let a = args[0].0;
            let t = transpose(a, n, n);
            let s = if *op == Op::Sym { 1.0 } else { -1.0 };
            a.iter().zip(&t).map(|(x, y)| 0.5 * (x + s * y)).collect()
        }
        Op::Dev => {
            let n = dims(args[0].1).0;
            let a = args[0].0;
            let tr: f64 = (0..n).map(|i| a[i * n + i]).sum();
            let mut o: Val = SmallVec::from_slice(a);
            for i in 0..n {
                o[i * n + i] -= tr / n as f64;
            }
            o
        }
        Op::Identity(d) => {
            let n = *d as usize;
            let mut o: Val = SmallVec::from_elem(0.0, n * n);
            for i in 0..n {
                o[i * n + i] = 1.0;
            }
            o
        }
        Op::Pow
        | Op::Exp
        | Op::Log
        | Op::Sqrt
        | Op::Sin
        | Op::Cos
        | Op::Abs
        | Op::Gamma
        | Op::Min
        | Op::Max
        | Op::IfElse
        | Op::Indicator => {
            if *op == Op::IfElse {
                return Ok(if sc(args[0].0) > 0.0 {
                    SmallVec::from_slice(args[1].0)
                } else {
                    SmallVec::from_slice(args[2].0)
                });
            }
            let v: SmallVec<[f64; 3]> = args.iter().map(|a| sc(a.0)).collect();
            SmallVec::from_slice(&[fold(op, &v).unwrap_or(f64::NAN)])
        }
        Op::Grad
        | Op::Div
        | Op::Curl
        | Op::Jump
        | Op::Avg
        | Op::Restrict(_)
        | Op::Ext(_)
        | Op::Fd(..) => {
            return Err(FormError::Unsupported(format!(
                "the reference evaluator cannot apply '{}' here",
                op.json_name()
            )));
        }
    })
}

/// Evaluates a scalar expression of numbers, `alpha` and `t` only, e.g. a
/// distributed-order weight w(alpha) (D-031).
pub fn eval_scalar(g: &Graph, id: ExprId, alpha: f64, t: f64) -> Result<f64> {
    let mut vals: Vec<Option<Val>> = vec![None; id.index() + 1];
    for i in 0..=id.index() {
        let n = &g.nodes()[i];
        let v: Option<Val> = match &n.kind {
            NodeKind::Const(x) => Some(SmallVec::from_slice(&[*x])),
            NodeKind::Geom(GeomQty::Alpha) => Some(SmallVec::from_slice(&[alpha])),
            NodeKind::Geom(GeomQty::T) => Some(SmallVec::from_slice(&[t])),
            NodeKind::Op(op, args) => {
                if args.iter().all(|a| vals[a.index()].is_some()) {
                    let a: SmallVec<[(&[f64], Shape); 3]> = args
                        .iter()
                        .map(|a| (vals[a.index()].as_deref().unwrap_or(&[]), g.node(*a).shape))
                        .collect();
                    apply(op, &a).ok()
                } else {
                    None
                }
            }
            _ => None,
        };
        vals[i] = v;
    }
    match &vals[id.index()] {
        Some(v) if v.len() == 1 => Ok(v[0]),
        _ => Err(FormError::Unsupported(
            "only expressions of numbers, alpha and t can be evaluated as weights".into(),
        )),
    }
}

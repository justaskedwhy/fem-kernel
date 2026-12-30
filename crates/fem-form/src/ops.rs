//! Built-in operators (D-031) and their shape and unit rules.

use fem_units::{Dim, Scale, Unit};

use crate::error::{FormError, Result};
use crate::graph::{GraphCtx, Side};
use crate::shape::Shape;

/// An operator node. Every operator in the text is a function call; the
/// arithmetic signs map to `Add`, `Neg`, `Mul`, `Divide` and `Pow`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Op {
    /// a + b
    Add,
    /// -a
    Neg,
    /// a * b: scalar times anything, matrix times vector, matrix times matrix
    Mul,
    /// a / b, b scalar
    Divide,
    /// a ^ c, c a number
    Pow,
    /// Full contraction a : b
    Inner,
    /// Contraction of the last index of a with the first of b
    Dot,
    /// a ⊗ b
    Outer,
    /// a × b
    Cross,
    /// Trace
    Tr,
    /// Determinant
    Det,
    /// Inverse
    Inv,
    /// Transpose (`.T`)
    Transpose,
    /// (A + A^T) / 2
    Sym,
    /// (A - A^T) / 2
    Skew,
    /// A - tr(A)/n I
    Dev,
    /// Cofactor matrix det(A) A^-T
    Cofac,
    /// The d x d identity
    Identity(u8),
    /// Gradient
    Grad,
    /// Divergence
    Div,
    /// Curl
    Curl,
    /// e^a
    Exp,
    /// ln a
    Log,
    /// √a
    Sqrt,
    /// sin a
    Sin,
    /// cos a
    Cos,
    /// |a|
    Abs,
    /// Γ(a)
    Gamma,
    /// min(a, b)
    Min,
    /// max(a, b)
    Max,
    /// ifelse(c, a, b): a where c > 0, else b
    IfElse,
    /// indicator(x, a, b): 1 where a ≤ x ≤ b, else 0
    Indicator,
    /// u('+') - u('-') on interior facets
    Jump,
    /// (u('+') + u('-')) / 2 on interior facets
    Avg,
    /// u('+') or u('-')
    Restrict(Side),
    /// A module operator `ext.<module>.<op>` (D-032)
    Ext(String),
    /// Directional derivative of module operator `.0` in its argument
    /// `.1`, along the last argument, by central differences. Made by
    /// `derivative()` only for operators whose manifest sets `allow_fd`
    /// (D-086, L-37). Arguments: the operator's own, then the direction.
    Fd(String, u8),
}

/// Built-in names callable from the text, with their arity.
pub(crate) const BUILTINS: &[(&str, usize)] = &[
    ("inner", 2),
    ("dot", 2),
    ("outer", 2),
    ("cross", 2),
    ("tr", 1),
    ("det", 1),
    ("inv", 1),
    ("transpose", 1),
    ("sym", 1),
    ("skew", 1),
    ("dev", 1),
    ("cofac", 1),
    ("Identity", 1),
    ("grad", 1),
    ("div", 1),
    ("curl", 1),
    ("exp", 1),
    ("log", 1),
    ("sqrt", 1),
    ("sin", 1),
    ("cos", 1),
    ("abs", 1),
    ("gamma", 1),
    ("min", 2),
    ("max", 2),
    ("ifelse", 3),
    ("indicator", 3),
    ("jump", 1),
    ("avg", 1),
    ("pow", 2),
    ("dt", 1),
    ("dt2", 1),
    ("dt_frac", 2),
    ("dt_dist", 4),
];

/// True for the name of a built-in operator.
pub fn is_operator(name: &str) -> bool {
    BUILTINS.iter().any(|(n, _)| *n == name)
}

impl Op {
    /// The operator for a built-in name called from the text.
    pub(crate) fn from_name(name: &str) -> Option<Op> {
        Some(match name {
            "inner" => Op::Inner,
            "dot" => Op::Dot,
            "outer" => Op::Outer,
            "cross" => Op::Cross,
            "tr" => Op::Tr,
            "det" => Op::Det,
            "inv" => Op::Inv,
            "transpose" => Op::Transpose,
            "sym" => Op::Sym,
            "skew" => Op::Skew,
            "dev" => Op::Dev,
            "cofac" => Op::Cofac,
            "grad" => Op::Grad,
            "div" => Op::Div,
            "curl" => Op::Curl,
            "exp" => Op::Exp,
            "log" => Op::Log,
            "sqrt" => Op::Sqrt,
            "sin" => Op::Sin,
            "cos" => Op::Cos,
            "abs" => Op::Abs,
            "gamma" => Op::Gamma,
            "min" => Op::Min,
            "max" => Op::Max,
            "ifelse" => Op::IfElse,
            "indicator" => Op::Indicator,
            "jump" => Op::Jump,
            "avg" => Op::Avg,
            "pow" => Op::Pow,
            _ => return None,
        })
    }

    /// The name used in `WeakForm/1.0` JSON.
    pub fn json_name(&self) -> String {
        match self {
            Op::Add => "add".into(),
            Op::Neg => "neg".into(),
            Op::Mul => "mul".into(),
            Op::Divide => "divide".into(),
            Op::Pow => "pow".into(),
            Op::Inner => "inner".into(),
            Op::Dot => "dot".into(),
            Op::Outer => "outer".into(),
            Op::Cross => "cross".into(),
            Op::Tr => "tr".into(),
            Op::Det => "det".into(),
            Op::Inv => "inv".into(),
            Op::Transpose => "transpose".into(),
            Op::Sym => "sym".into(),
            Op::Skew => "skew".into(),
            Op::Dev => "dev".into(),
            Op::Cofac => "cofac".into(),
            Op::Identity(_) => "Identity".into(),
            Op::Grad => "grad".into(),
            Op::Div => "div".into(),
            Op::Curl => "curl".into(),
            Op::Exp => "exp".into(),
            Op::Log => "log".into(),
            Op::Sqrt => "sqrt".into(),
            Op::Sin => "sin".into(),
            Op::Cos => "cos".into(),
            Op::Abs => "abs".into(),
            Op::Gamma => "gamma".into(),
            Op::Min => "min".into(),
            Op::Max => "max".into(),
            Op::IfElse => "ifelse".into(),
            Op::Indicator => "indicator".into(),
            Op::Jump => "jump".into(),
            Op::Avg => "avg".into(),
            Op::Restrict(_) => "restrict".into(),
            Op::Ext(n) => n.clone(),
            Op::Fd(..) => "fd".into(),
        }
    }

    /// The operator for a JSON name (`restrict` and `Identity` carry extra
    /// data and are handled by the reader).
    pub(crate) fn from_json_name(name: &str) -> Option<Op> {
        match name {
            "add" => Some(Op::Add),
            "neg" => Some(Op::Neg),
            "mul" => Some(Op::Mul),
            "divide" => Some(Op::Divide),
            n if n.starts_with("ext.") => Some(Op::Ext(n.into())),
            n => Op::from_name(n),
        }
    }

    /// True for operators linear in all their arguments jointly
    /// (f(a + b) = f(a) + f(b)): used for the linearity checks.
    pub(crate) fn is_linear(&self) -> bool {
        matches!(
            self,
            Op::Add
                | Op::Neg
                | Op::Tr
                | Op::Transpose
                | Op::Sym
                | Op::Skew
                | Op::Dev
                | Op::Grad
                | Op::Div
                | Op::Curl
                | Op::Jump
                | Op::Avg
                | Op::Restrict(_)
        )
    }

    /// True for operators linear in each argument separately (products).
    pub(crate) fn is_bilinear(&self) -> bool {
        matches!(self, Op::Mul | Op::Inner | Op::Dot | Op::Outer | Op::Cross)
    }
}

fn u(x: Unit) -> String {
    x.canonical()
}

fn shape_err(msg: String) -> FormError {
    FormError::Shape(msg)
}

fn unit_err(msg: String) -> FormError {
    FormError::Units(msg)
}

fn mul_units(a: Unit, b: Unit) -> Result<Unit> {
    a.mul(b).map_err(|e| unit_err(e.to_string()))
}

fn div_units(a: Unit, b: Unit) -> Result<Unit> {
    a.div(b).map_err(|e| unit_err(e.to_string()))
}

fn pow_units(a: Unit, n: i32) -> Result<Unit> {
    let n =
        i8::try_from(n).map_err(|_| unit_err(format!("exponent {n} is too large for units")))?;
    a.powi(n).map_err(|e| unit_err(e.to_string()))
}

fn isqrt(x: u64) -> Option<u64> {
    let r = (x as f64).sqrt().round() as u64;
    (r.checked_mul(r) == Some(x)).then_some(r)
}

/// √unit, when it exists with integer exponents.
pub(crate) fn sqrt_unit(a: Unit) -> Option<Unit> {
    let mut dim = [0i8; 7];
    for (o, e) in dim.iter_mut().zip(a.dim.0) {
        if e % 2 != 0 {
            return None;
        }
        *o = e / 2;
    }
    let s = a.scale;
    if s.pow10 % 2 != 0 || s.pi_pow % 2 != 0 {
        return None;
    }
    let scale = Scale::new(s.pow10 / 2, s.pi_pow / 2, isqrt(s.num)?, isqrt(s.den)?).ok()?;
    Some(Unit {
        dim: Dim(dim),
        scale,
    })
}

fn square(op: &str, s: Shape) -> Result<u32> {
    match s {
        Shape::Matrix(r, c) if r == c => Ok(r),
        _ => Err(shape_err(format!("{op} needs a square matrix, found {s}"))),
    }
}

fn dimensionless(op: &str, x: Unit) -> Result<()> {
    if x.is_dimensionless() {
        Ok(())
    } else {
        Err(unit_err(format!(
            "{op} needs a dimensionless argument, found {}",
            u(x)
        )))
    }
}

fn scalar(op: &str, s: Shape) -> Result<()> {
    if s == Shape::Scalar {
        Ok(())
    } else {
        Err(shape_err(format!(
            "{op} needs a scalar argument, found {s}"
        )))
    }
}

/// Shape and unit of `op(args)`. `consts` holds the value of each argument
/// that is a number (exponents, orders).
pub(crate) fn infer(
    op: &Op,
    args: &[(Shape, Unit)],
    consts: &[Option<f64>],
    ctx: &GraphCtx,
) -> Result<(Shape, Unit)> {
    let name = op.json_name();
    let want = match op {
        Op::Identity(_) => 0,
        Op::Neg
        | Op::Tr
        | Op::Det
        | Op::Inv
        | Op::Transpose
        | Op::Sym
        | Op::Skew
        | Op::Dev
        | Op::Cofac
        | Op::Grad
        | Op::Div
        | Op::Curl
        | Op::Exp
        | Op::Log
        | Op::Sqrt
        | Op::Sin
        | Op::Cos
        | Op::Abs
        | Op::Gamma
        | Op::Jump
        | Op::Avg
        | Op::Restrict(_) => 1,
        Op::IfElse | Op::Indicator => 3,
        Op::Ext(n) => match ctx.ops.get(n) {
            Some(sig) => sig.args.len(),
            None => return Err(FormError::UnknownOp(format!("unknown operator '{n}'"))),
        },
        Op::Fd(n, _) => match ctx.ops.get(n) {
            Some(sig) => sig.args.len() + 1,
            None => return Err(FormError::UnknownOp(format!("unknown operator '{n}'"))),
        },
        _ => 2,
    };
    if args.len() != want {
        return Err(shape_err(format!(
            "{name} takes {want} argument(s), found {}",
            args.len()
        )));
    }
    let g = u32::from(ctx.gdim);
    let len = ctx.length;
    Ok(match op {
        Op::Add | Op::Min | Op::Max => {
            let ((sa, ua), (sb, ub)) = (args[0], args[1]);
            if sa != sb {
                return Err(shape_err(format!(
                    "cannot {} {sa} and {sb}",
                    if *op == Op::Add { "add" } else { "compare" }
                )));
            }
            if ua != ub {
                return Err(unit_err(format!(
                    "cannot {} {} and {}: units differ",
                    if *op == Op::Add { "add" } else { "compare" },
                    u(ua),
                    u(ub)
                )));
            }
            if *op != Op::Add {
                scalar(&name, sa)?;
            }
            (sa, ua)
        }
        Op::Neg | Op::Jump | Op::Avg | Op::Restrict(_) => args[0],
        Op::Mul => {
            let ((sa, ua), (sb, ub)) = (args[0], args[1]);
            let s = match (sa, sb) {
                (Shape::Scalar, s) | (s, Shape::Scalar) => s,
                (Shape::Matrix(r, k), Shape::Vector(n)) if k == n => Shape::Vector(r),
                (Shape::Matrix(r, k), Shape::Matrix(n, c)) if k == n => Shape::Matrix(r, c),
                _ => {
                    return Err(shape_err(format!(
                        "cannot multiply {sa} by {sb}; use dot, inner or outer"
                    )));
                }
            };
            (s, mul_units(ua, ub)?)
        }
        Op::Divide => {
            let ((sa, ua), (sb, ub)) = (args[0], args[1]);
            if sb != Shape::Scalar {
                return Err(shape_err(format!(
                    "cannot divide by {sb}; only by a scalar"
                )));
            }
            (sa, div_units(ua, ub)?)
        }
        Op::Pow => {
            let ((sa, ua), (sb, ub)) = (args[0], args[1]);
            scalar("pow", sa)?;
            let Some(c) = consts[1] else {
                return Err(shape_err("the exponent of '^' must be a number".into()));
            };
            if sb != Shape::Scalar || !ub.is_dimensionless() {
                return Err(unit_err(
                    "the exponent of '^' must be a dimensionless number".into(),
                ));
            }
            if c.fract() == 0.0 && c.abs() <= 127.0 {
                (Shape::Scalar, pow_units(ua, c as i32)?)
            } else if ua.is_dimensionless() {
                (Shape::Scalar, Unit::ONE)
            } else {
                return Err(unit_err(format!(
                    "non-integer power {c} of a quantity in {}: only dimensionless bases may have non-integer exponents (D-037)",
                    u(ua)
                )));
            }
        }
        Op::Inner => {
            let ((sa, ua), (sb, ub)) = (args[0], args[1]);
            if sa != sb {
                return Err(shape_err(format!(
                    "inner needs equal shapes, found {sa} and {sb}"
                )));
            }
            (Shape::Scalar, mul_units(ua, ub)?)
        }
        Op::Dot => {
            let ((sa, ua), (sb, ub)) = (args[0], args[1]);
            let s = match (sa, sb) {
                (Shape::Vector(a), Shape::Vector(b)) if a == b => Shape::Scalar,
                (Shape::Matrix(r, k), Shape::Vector(n)) if k == n => Shape::Vector(r),
                (Shape::Vector(n), Shape::Matrix(k, c)) if k == n => Shape::Vector(c),
                (Shape::Matrix(r, k), Shape::Matrix(n, c)) if k == n => Shape::Matrix(r, c),
                _ => return Err(shape_err(format!("dot cannot contract {sa} with {sb}"))),
            };
            (s, mul_units(ua, ub)?)
        }
        Op::Outer => {
            let ((sa, ua), (sb, ub)) = (args[0], args[1]);
            match (sa, sb) {
                (Shape::Vector(a), Shape::Vector(b)) => (Shape::Matrix(a, b), mul_units(ua, ub)?),
                _ => {
                    return Err(shape_err(format!(
                        "outer needs two vectors, found {sa} and {sb}"
                    )));
                }
            }
        }
        Op::Cross => {
            let ((sa, ua), (sb, ub)) = (args[0], args[1]);
            let s = match (sa, sb) {
                (Shape::Vector(3), Shape::Vector(3)) => Shape::Vector(3),
                (Shape::Vector(2), Shape::Vector(2)) => Shape::Scalar,
                _ => {
                    return Err(shape_err(format!(
                        "cross needs two vectors of 2 or 3 components, found {sa} and {sb}"
                    )));
                }
            };
            (s, mul_units(ua, ub)?)
        }
        Op::Tr => {
            square("tr", args[0].0)?;
            (Shape::Scalar, args[0].1)
        }
        Op::Det => {
            let n = square("det", args[0].0)?;
            (Shape::Scalar, pow_units(args[0].1, n as i32)?)
        }
        Op::Inv => {
            square("inv", args[0].0)?;
            (args[0].0, pow_units(args[0].1, -1)?)
        }
        Op::Cofac => {
            let n = square("cofac", args[0].0)?;
            (args[0].0, pow_units(args[0].1, n as i32 - 1)?)
        }
        Op::Sym | Op::Skew | Op::Dev => {
            square(&name, args[0].0)?;
            args[0]
        }
        Op::Transpose => match args[0].0 {
            Shape::Matrix(r, c) => (Shape::Matrix(c, r), args[0].1),
            s => return Err(shape_err(format!("transpose needs a matrix, found {s}"))),
        },
        Op::Identity(d) => (Shape::Matrix((*d).into(), (*d).into()), Unit::ONE),
        Op::Grad => {
            let s = match args[0].0 {
                Shape::Scalar => Shape::Vector(g),
                Shape::Vector(n) => Shape::Matrix(n, g),
                s => return Err(shape_err(format!("grad of a {s} is not supported"))),
            };
            (s, div_units(args[0].1, len)?)
        }
        Op::Div => {
            let s = match args[0].0 {
                Shape::Vector(n) if n == g => Shape::Scalar,
                Shape::Matrix(r, c) if c == g => Shape::Vector(r),
                s => {
                    return Err(shape_err(format!(
                        "div needs a vector({g}) or a matrix with {g} columns, found {s}"
                    )));
                }
            };
            (s, div_units(args[0].1, len)?)
        }
        Op::Curl => {
            let s = match args[0].0 {
                Shape::Vector(3) if g == 3 => Shape::Vector(3),
                Shape::Vector(2) if g == 2 => Shape::Scalar,
                s => {
                    return Err(shape_err(format!(
                        "curl needs a vector({g}) in {g}D, found {s}"
                    )));
                }
            };
            (s, div_units(args[0].1, len)?)
        }
        Op::Exp | Op::Log | Op::Sin | Op::Cos | Op::Gamma => {
            scalar(&name, args[0].0)?;
            dimensionless(&name, args[0].1)?;
            (Shape::Scalar, Unit::ONE)
        }
        Op::Sqrt => {
            scalar("sqrt", args[0].0)?;
            match sqrt_unit(args[0].1) {
                Some(x) => (Shape::Scalar, x),
                None => {
                    return Err(unit_err(format!(
                        "sqrt of {} has no unit with integer exponents",
                        u(args[0].1)
                    )));
                }
            }
        }
        Op::Abs => {
            scalar("abs", args[0].0)?;
            args[0]
        }
        Op::IfElse => {
            scalar("the condition of ifelse", args[0].0)?;
            let ((sa, ua), (sb, ub)) = (args[1], args[2]);
            if sa != sb {
                return Err(shape_err(format!(
                    "ifelse branches differ in shape: {sa} and {sb}"
                )));
            }
            if ua != ub {
                return Err(unit_err(format!(
                    "ifelse branches differ in units: {} and {}",
                    u(ua),
                    u(ub)
                )));
            }
            (sa, ua)
        }
        Op::Indicator => {
            for a in args {
                scalar("indicator", a.0)?;
            }
            if args[0].1 != args[1].1 || args[0].1 != args[2].1 {
                return Err(unit_err(format!(
                    "indicator bounds differ in units: {}, {} and {}",
                    u(args[0].1),
                    u(args[1].1),
                    u(args[2].1)
                )));
            }
            (Shape::Scalar, Unit::ONE)
        }
        Op::Ext(n) => {
            let sig = &ctx.ops[n];
            for (i, (a, want)) in args.iter().zip(&sig.args).enumerate() {
                if a.0 != want.shape {
                    return Err(shape_err(format!(
                        "{n}: argument {} must be {}, found {}",
                        i + 1,
                        want.shape,
                        a.0
                    )));
                }
                if a.1 != want.unit {
                    return Err(unit_err(format!(
                        "{n}: argument {} must be in {}, found {}",
                        i + 1,
                        u(want.unit),
                        u(a.1)
                    )));
                }
            }
            (sig.result.shape, sig.result.unit)
        }
        Op::Fd(n, k) => {
            let sig = &ctx.ops[n];
            let k = *k as usize;
            let want = sig
                .args
                .get(k)
                .ok_or_else(|| shape_err(format!("{n} has no argument {}", k + 1)))?;
            for (i, (a, w)) in args.iter().zip(&sig.args).enumerate() {
                if a.0 != w.shape || a.1 != w.unit {
                    return Err(shape_err(format!(
                        "fd of {n}: argument {} must be {} in {}, found {} in {}",
                        i + 1,
                        w.shape,
                        u(w.unit),
                        a.0,
                        u(a.1)
                    )));
                }
            }
            let d = args[sig.args.len()];
            if d.0 != want.shape || d.1 != want.unit {
                return Err(shape_err(format!(
                    "fd of {n}: the direction must be {} in {} like argument {}, found {} in {}",
                    want.shape,
                    u(want.unit),
                    k + 1,
                    d.0,
                    u(d.1)
                )));
            }
            (sig.result.shape, sig.result.unit)
        }
    })
}

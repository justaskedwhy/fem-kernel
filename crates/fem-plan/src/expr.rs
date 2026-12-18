//! Point expressions: the `expr` of a coefficient, a boundary value or an
//! initial value (D-104), evaluated at physical points `x` and time `t`.
//!
//! The weak-form parser has no component indexing, and these expressions
//! need it (`x[0]`, as in the problem-file schema's examples), so they have
//! this small grammar of their own: numbers, `x[i]` (also `x`, `y`, `z` for
//! the components), `t`, `pi`, `+ - * / ^`, unary minus, parentheses and the
//! scalar functions of the weak-form grammar (`exp log sqrt sin cos abs
//! min max pow ifelse`). Comparisons are not part of the grammar; `ifelse`
//! takes a condition value and picks its second argument when the value is
//! positive.

use std::fmt;

/// A parsed expression.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// A number.
    Num(f64),
    /// Component `i` of the position.
    X(usize),
    /// Time.
    T,
    /// `-a`
    Neg(Box<Expr>),
    /// `a op b`
    Bin(char, Box<Expr>, Box<Expr>),
    /// A function call.
    Call(Func, Vec<Expr>),
}

/// Scalar functions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Func {
    Exp,
    Log,
    Sqrt,
    Sin,
    Cos,
    Abs,
    Min,
    Max,
    Pow,
    IfElse,
}

impl Func {
    fn of(name: &str) -> Option<(Func, usize)> {
        Some(match name {
            "exp" => (Func::Exp, 1),
            "log" => (Func::Log, 1),
            "sqrt" => (Func::Sqrt, 1),
            "sin" => (Func::Sin, 1),
            "cos" => (Func::Cos, 1),
            "abs" => (Func::Abs, 1),
            "min" => (Func::Min, 2),
            "max" => (Func::Max, 2),
            "pow" => (Func::Pow, 2),
            "ifelse" => (Func::IfElse, 3),
            _ => return None,
        })
    }
}

/// A parse error with the byte offset where it happened.
#[derive(Clone, Debug, PartialEq)]
pub struct ExprError {
    /// Byte offset in the source.
    pub at: usize,
    /// What is wrong.
    pub message: String,
}

impl fmt::Display for ExprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "at column {}: {}", self.at + 1, self.message)
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
    Op(char),
    End,
}

fn lex(src: &str) -> Result<Vec<(usize, Tok)>, ExprError> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || (c == '.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let s = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
                    j += 1;
                }
                if j < b.len() && b[j].is_ascii_digit() {
                    i = j;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let v: f64 = src[s..i].parse().map_err(|_| ExprError {
                at: s,
                message: format!("bad number '{}'", &src[s..i]),
            })?;
            out.push((s, Tok::Num(v)));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push((s, Tok::Name(src[s..i].to_string())));
        } else if "+-*/^()[],".contains(c) {
            out.push((i, Tok::Op(c)));
            i += 1;
        } else {
            return Err(ExprError {
                at: i,
                message: format!("unexpected character '{c}'"),
            });
        }
    }
    out.push((src.len(), Tok::End));
    Ok(out)
}

struct P {
    toks: Vec<(usize, Tok)>,
    k: usize,
}

impl P {
    fn peek(&self) -> &Tok {
        &self.toks[self.k].1
    }
    fn at(&self) -> usize {
        self.toks[self.k].0
    }
    fn next(&mut self) -> Tok {
        let t = self.toks[self.k].1.clone();
        if self.k + 1 < self.toks.len() {
            self.k += 1;
        }
        t
    }
    fn err<T>(&self, m: impl Into<String>) -> Result<T, ExprError> {
        Err(ExprError {
            at: self.at(),
            message: m.into(),
        })
    }
    fn expect(&mut self, c: char) -> Result<(), ExprError> {
        if *self.peek() == Tok::Op(c) {
            self.next();
            Ok(())
        } else {
            self.err(format!("expected '{c}'"))
        }
    }

    fn expr(&mut self, min_bp: u8) -> Result<Expr, ExprError> {
        let mut lhs = match self.next() {
            Tok::Num(v) => Expr::Num(v),
            Tok::Op('-') => Expr::Neg(Box::new(self.expr(5)?)),
            Tok::Op('+') => self.expr(5)?,
            Tok::Op('(') => {
                let e = self.expr(0)?;
                self.expect(')')?;
                e
            }
            Tok::Name(n) => self.name(&n)?,
            Tok::End => return self.err("unexpected end of expression"),
            Tok::Op(c) => return self.err(format!("unexpected '{c}'")),
        };
        loop {
            let (op, l, r) = match self.peek() {
                Tok::Op('+') => ('+', 1, 2),
                Tok::Op('-') => ('-', 1, 2),
                Tok::Op('*') => ('*', 3, 4),
                Tok::Op('/') => ('/', 3, 4),
                // Right associative, above unary minus: -x^2 = -(x^2).
                Tok::Op('^') => ('^', 7, 6),
                _ => break,
            };
            if l < min_bp {
                break;
            }
            self.next();
            let rhs = self.expr(r)?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn name(&mut self, n: &str) -> Result<Expr, ExprError> {
        match n {
            "t" => Ok(Expr::T),
            "pi" => Ok(Expr::Num(std::f64::consts::PI)),
            "y" => Ok(Expr::X(1)),
            "z" => Ok(Expr::X(2)),
            "x" => {
                if *self.peek() == Tok::Op('[') {
                    self.next();
                    let i = match self.next() {
                        Tok::Num(v) if v.fract() == 0.0 && (0.0..3.0).contains(&v) => v as usize,
                        _ => return self.err("x[i] needs i = 0, 1 or 2"),
                    };
                    self.expect(']')?;
                    Ok(Expr::X(i))
                } else {
                    Ok(Expr::X(0))
                }
            }
            _ => {
                let Some((f, nargs)) = Func::of(n) else {
                    return self.err(format!(
                        "unknown name '{n}' (point expressions know x[i], x, y, z, t, pi and exp, log, sqrt, sin, cos, abs, min, max, pow, ifelse)"
                    ));
                };
                self.expect('(')?;
                let mut args = vec![self.expr(0)?];
                while *self.peek() == Tok::Op(',') {
                    self.next();
                    args.push(self.expr(0)?);
                }
                self.expect(')')?;
                if args.len() != nargs {
                    return self.err(format!("{n} takes {nargs} argument(s), got {}", args.len()));
                }
                Ok(Expr::Call(f, args))
            }
        }
    }
}

impl Expr {
    /// Parses `src`.
    pub fn parse(src: &str) -> Result<Expr, ExprError> {
        let mut p = P {
            toks: lex(src)?,
            k: 0,
        };
        let e = p.expr(0)?;
        if *p.peek() != Tok::End {
            return p.err("unexpected text after the expression");
        }
        Ok(e)
    }

    /// The value at point `x` and time `t`.
    pub fn eval(&self, x: &[f64], t: f64) -> f64 {
        match self {
            Expr::Num(v) => *v,
            Expr::X(i) => x.get(*i).copied().unwrap_or(0.0),
            Expr::T => t,
            Expr::Neg(a) => -a.eval(x, t),
            Expr::Bin(op, a, b) => {
                let (a, b) = (a.eval(x, t), b.eval(x, t));
                match op {
                    '+' => a + b,
                    '-' => a - b,
                    '*' => a * b,
                    '/' => a / b,
                    _ => a.powf(b),
                }
            }
            Expr::Call(f, args) => {
                let v: Vec<f64> = args.iter().map(|a| a.eval(x, t)).collect();
                match f {
                    Func::Exp => v[0].exp(),
                    Func::Log => v[0].ln(),
                    Func::Sqrt => v[0].sqrt(),
                    Func::Sin => v[0].sin(),
                    Func::Cos => v[0].cos(),
                    Func::Abs => v[0].abs(),
                    Func::Min => v[0].min(v[1]),
                    Func::Max => v[0].max(v[1]),
                    Func::Pow => v[0].powf(v[1]),
                    Func::IfElse => {
                        if v[0] > 0.0 {
                            v[1]
                        } else {
                            v[2]
                        }
                    }
                }
            }
        }
    }

    /// True when the value changes with t.
    pub fn depends_on_t(&self) -> bool {
        match self {
            Expr::T => true,
            Expr::Num(_) | Expr::X(_) => false,
            Expr::Neg(a) => a.depends_on_t(),
            Expr::Bin(_, a, b) => a.depends_on_t() || b.depends_on_t(),
            Expr::Call(_, a) => a.iter().any(Expr::depends_on_t),
        }
    }

    /// d/dt by differentiating the tree (constraint rates, D-033
    /// `core.constraints.values` with derivative 1 or 2).
    pub fn dt(&self) -> Expr {
        use Expr::*;
        let b = |e: Expr| Box::new(e);
        if !self.depends_on_t() {
            return Num(0.0);
        }
        match self {
            T => Num(1.0),
            Neg(a) => Neg(b(a.dt())),
            Bin('+', p, q) => Bin('+', b(p.dt()), b(q.dt())),
            Bin('-', p, q) => Bin('-', b(p.dt()), b(q.dt())),
            Bin('*', p, q) => Bin(
                '+',
                b(Bin('*', b(p.dt()), q.clone())),
                b(Bin('*', p.clone(), b(q.dt()))),
            ),
            Bin('/', p, q) => Bin(
                '/',
                b(Bin(
                    '-',
                    b(Bin('*', b(p.dt()), q.clone())),
                    b(Bin('*', p.clone(), b(q.dt()))),
                )),
                b(Bin('*', q.clone(), q.clone())),
            ),
            Call(f, a) if a.len() == 1 => {
                let a0 = a[0].clone();
                let da = a0.dt();
                let chain = |g: Expr| Bin('*', b(g), b(da.clone()));
                match f {
                    Func::Exp => chain(self.clone()),
                    Func::Log => Bin('/', b(da.clone()), b(a0)),
                    Func::Sqrt => Bin(
                        '/',
                        b(da.clone()),
                        b(Bin('*', b(Num(2.0)), b(self.clone()))),
                    ),
                    Func::Sin => chain(Call(Func::Cos, vec![a0])),
                    Func::Cos => Neg(b(chain(Call(Func::Sin, vec![a0])))),
                    _ => Dt(self.clone()).into_fd(),
                }
            }
            _ => Dt(self.clone()).into_fd(),
        }
    }
}

/// A derivative the tree rules do not cover (powers in t, abs, min, max,
/// ifelse): a central difference with a fixed step, still a pure function
/// of (x, t).
struct Dt(Expr);

impl Dt {
    fn into_fd(self) -> Expr {
        // (f(t + h) - f(t - h)) / 2h with h = 1e-6, written as a tree.
        let h = 1e-6;
        let shift = |e: &Expr, s: f64| e.subst_t(s);
        Expr::Bin(
            '/',
            Box::new(Expr::Bin(
                '-',
                Box::new(shift(&self.0, h)),
                Box::new(shift(&self.0, -h)),
            )),
            Box::new(Expr::Num(2.0 * h)),
        )
    }
}

impl Expr {
    fn subst_t(&self, s: f64) -> Expr {
        match self {
            Expr::T => Expr::Bin('+', Box::new(Expr::T), Box::new(Expr::Num(s))),
            Expr::Num(_) | Expr::X(_) => self.clone(),
            Expr::Neg(a) => Expr::Neg(Box::new(a.subst_t(s))),
            Expr::Bin(o, a, b) => Expr::Bin(*o, Box::new(a.subst_t(s)), Box::new(b.subst_t(s))),
            Expr::Call(f, a) => Expr::Call(*f, a.iter().map(|e| e.subst_t(s)).collect()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_evaluates() {
        let e = Expr::parse("1e5 * exp(-((x[0]-0.5)^2 + (x[1]-0.25)^2) / 0.01)").unwrap();
        assert!((e.eval(&[0.5, 0.25, 0.0], 0.0) - 1e5).abs() < 1e-9);
        let e = Expr::parse("-x^2 + 2*t").unwrap();
        assert_eq!(e.eval(&[3.0, 0.0, 0.0], 1.0), -7.0);
        assert_eq!(Expr::parse("y*z").unwrap().eval(&[1.0, 2.0, 3.0], 0.0), 6.0);
        assert!(Expr::parse("foo(1)").is_err());
        assert!(Expr::parse("x[3]").is_err());
        assert!(Expr::parse("1 +").is_err());
        let d = Expr::parse("t*t + sin(t) + 3*x").unwrap().dt();
        assert!((d.eval(&[0.0; 3], 0.5) - (1.0 + 0.5f64.cos())).abs() < 1e-12);
        assert!(!Expr::parse("x*y").unwrap().depends_on_t());
    }
}

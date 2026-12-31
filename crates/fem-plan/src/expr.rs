//! Point expressions: the `expr` of a coefficient, a boundary value or an
//! initial value (D-104), evaluated at physical points `x` and time `t`.
//!
//! The weak-form parser has no component indexing, and these expressions
//! need it (`x[0]`, as in the problem-file schema's examples), so they have
//! this small grammar of their own: numbers, `x[i]` (also `x`, `y`, `z` for
//! the components), `t`, `pi`, `+ - * / ^`, unary minus, parentheses and the
//! scalar functions of the weak-form grammar (`exp log sqrt sin cos abs
//! min max pow ifelse`) and `atan2(y, x)`, the angle of a point. Comparisons are not part of the grammar; `ifelse`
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
    Atan2,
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
            "atan2" => (Func::Atan2, 2),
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

struct P<'a> {
    toks: Vec<(usize, Tok)>,
    k: usize,
    /// Names that stand for something else; they win over the built-in ones.
    names: &'a [(String, Expr)],
    /// Calls of `expr` that are open.
    open: usize,
}

/// Expressions are worked on by functions that call themselves, once a level;
/// deeper ones would overflow the stack. A sum of n terms has n levels.
const MOST_LEVELS: usize = 1000;
/// And as deep as this in parentheses and functions, which cost the parser
/// more.
const MOST_OPEN: usize = 200;

impl P<'_> {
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

    /// `levels` of an expression, unless they are too many.
    fn fits(&self, levels: usize) -> Result<usize, ExprError> {
        if levels > MOST_LEVELS {
            return self.err(format!(
                "the expression is too long: {MOST_LEVELS} terms or levels are the most; `file` takes values from a table"
            ));
        }
        Ok(levels)
    }

    /// An expression and its levels.
    fn expr(&mut self, min_bp: u8) -> Result<(Expr, usize), ExprError> {
        if self.open == MOST_OPEN {
            return self.err(format!(
                "too many parentheses or functions inside each other: {MOST_OPEN} are the most"
            ));
        }
        self.open += 1;
        let r = self.expr_in(min_bp);
        self.open -= 1;
        r
    }

    fn expr_in(&mut self, min_bp: u8) -> Result<(Expr, usize), ExprError> {
        let (mut lhs, mut levels) = match self.next() {
            Tok::Num(v) => (Expr::Num(v), 1),
            Tok::Op('-') => {
                let (e, n) = self.expr(5)?;
                (Expr::Neg(Box::new(e)), self.fits(n + 1)?)
            }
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
            let (rhs, right) = self.expr(r)?;
            levels = self.fits(levels.max(right) + 1)?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok((lhs, levels))
    }

    fn name(&mut self, n: &str) -> Result<(Expr, usize), ExprError> {
        if let Some((_, e)) = self.names.iter().find(|(k, _)| k == n) {
            return Ok((e.clone(), e.levels()));
        }
        if let Some((f, nargs)) = Func::of(n) {
            return self.call(n, f, nargs);
        }
        let e = match n {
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
                return self.err(format!(
                    "unknown name '{n}' (point expressions know x[i], x, y, z, t, pi and exp, log, sqrt, sin, cos, abs, min, max, pow, ifelse)"
                ));
            }
        };
        Ok((e?, 1))
    }

    fn call(&mut self, n: &str, f: Func, nargs: usize) -> Result<(Expr, usize), ExprError> {
        self.expect('(')?;
        let (first, mut levels) = self.expr(0)?;
        let mut args = vec![first];
        while *self.peek() == Tok::Op(',') {
            self.next();
            let (e, n) = self.expr(0)?;
            levels = levels.max(n);
            args.push(e);
        }
        self.expect(')')?;
        if args.len() != nargs {
            return self.err(format!("{n} takes {nargs} argument(s), got {}", args.len()));
        }
        Ok((Expr::Call(f, args), self.fits(levels + 1)?))
    }
}

impl Expr {
    /// Parses `src`.
    pub fn parse(src: &str) -> Result<Expr, ExprError> {
        Expr::parse_with(src, &[])
    }

    /// Parses `src`, where each of `names` stands for its expression.
    pub fn parse_with(src: &str, names: &[(String, Expr)]) -> Result<Expr, ExprError> {
        let mut p = P {
            toks: lex(src)?,
            k: 0,
            names,
            open: 0,
        };
        let (e, _) = p.expr(0)?;
        if *p.peek() != Tok::End {
            return p.err("unexpected text after the expression");
        }
        Ok(e)
    }

    /// How deep it is.
    fn levels(&self) -> usize {
        1 + match self {
            Expr::Num(_) | Expr::X(_) | Expr::T => 0,
            Expr::Neg(a) => a.levels(),
            Expr::Bin(_, a, b) => a.levels().max(b.levels()),
            Expr::Call(_, a) => a.iter().map(Expr::levels).max().unwrap_or(0),
        }
    }

    /// The expression times `by`.
    pub fn scaled(self, by: fem_units::Scale) -> Expr {
        if by == fem_units::Scale::ONE {
            return self;
        }
        // 1e-3 is no exact number, 1e3 is.
        let (op, by) = match by.recip() {
            Ok(r) if by.to_f64() < 1.0 => ('/', r),
            _ => ('*', by),
        };
        Expr::Bin(op, Box::new(self), Box::new(Expr::Num(by.apply(1.0))))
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
                // No function takes more than three arguments.
                let mut v = [0.0; 3];
                for (v, a) in v.iter_mut().zip(args) {
                    *v = a.eval(x, t);
                }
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
                    Func::Atan2 => v[0].atan2(v[1]),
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
        self.depends_on(Var::T)
    }

    /// True when the value changes with component `i` of the position.
    pub fn depends_on_x(&self, i: usize) -> bool {
        self.depends_on(Var::X(i))
    }

    /// True when the value changes with `v`.
    fn depends_on(&self, v: Var) -> bool {
        match self {
            Expr::T => v == Var::T,
            Expr::X(i) => v == Var::X(*i),
            Expr::Num(_) => false,
            Expr::Neg(a) => a.depends_on(v),
            Expr::Bin(_, a, b) => a.depends_on(v) || b.depends_on(v),
            Expr::Call(_, a) => a.iter().any(|e| e.depends_on(v)),
        }
    }

    /// d/dt (constraint rates, D-033 `core.constraints.values` with
    /// derivative 1 or 2).
    pub fn dt(&self) -> Expr {
        self.diff(Var::T)
    }

    /// d/dx_i (gradients of exact solutions in `[expect]`).
    pub fn dx(&self, i: usize) -> Expr {
        self.diff(Var::X(i))
    }

    /// Of a sum, whose many levels must not each take the stack that the
    /// other rules do.
    fn diff(&self, v: Var) -> Expr {
        if !self.depends_on(v) {
            return Expr::Num(0.0);
        }
        match self {
            Expr::Bin(op @ ('+' | '-'), p, q) => {
                Expr::Bin(*op, Box::new(p.diff(v)), Box::new(q.diff(v)))
            }
            _ => self.diff_other(v),
        }
    }

    #[inline(never)]
    fn diff_other(&self, v: Var) -> Expr {
        use Expr::*;
        let b = |e: Expr| Box::new(e);
        let mul = |p: Expr, q: Expr| Bin('*', b(p), b(q));
        // a^n with a constant exponent.
        let power = |a: &Expr, n: f64| {
            mul(
                mul(Num(n), Bin('^', b(a.clone()), b(Num(n - 1.0)))),
                a.diff(v),
            )
        };
        match self {
            T | X(_) => Num(1.0),
            Neg(a) => Neg(b(a.diff(v))),
            Bin('*', p, q) => Bin(
                '+',
                b(mul(p.diff(v), (**q).clone())),
                b(mul((**p).clone(), q.diff(v))),
            ),
            Bin('/', p, q) => Bin(
                '/',
                b(Bin(
                    '-',
                    b(mul(p.diff(v), (**q).clone())),
                    b(mul((**p).clone(), q.diff(v))),
                )),
                b(mul((**q).clone(), (**q).clone())),
            ),
            Bin('^', p, q) if constant(q).is_some() => power(p, constant(q).unwrap_or(0.0)),
            Call(Func::Pow, a) if constant(&a[1]).is_some() => {
                power(&a[0], constant(&a[1]).unwrap_or(0.0))
            }
            Call(Func::IfElse, a) if !a[0].depends_on(v) => {
                Call(Func::IfElse, vec![a[0].clone(), a[1].diff(v), a[2].diff(v)])
            }
            Call(Func::Atan2, a) => {
                let (y, x) = (&a[0], &a[1]);
                let up = Bin(
                    '-',
                    b(mul(x.clone(), y.diff(v))),
                    b(mul(y.clone(), x.diff(v))),
                );
                let square = |e: &Expr| mul(e.clone(), e.clone());
                Bin('/', b(up), b(Bin('+', b(square(x)), b(square(y)))))
            }
            Call(f, a) if a.len() == 1 && *f != Func::Abs => {
                let a0 = a[0].clone();
                let da = a0.diff(v);
                match f {
                    Func::Exp => mul(self.clone(), da),
                    Func::Log => Bin('/', b(da), b(a0)),
                    Func::Sqrt => Bin('/', b(da), b(mul(Num(2.0), self.clone()))),
                    Func::Sin => mul(Call(Func::Cos, vec![a0]), da),
                    _ => Neg(b(mul(Call(Func::Sin, vec![a0]), da))),
                }
            }
            _ => self.difference(v),
        }
    }

    /// A derivative the tree rules do not cover (varying exponents, abs,
    /// min, max, ifelse): a central difference with a fixed step, still a
    /// pure function of (x, t).
    fn difference(&self, v: Var) -> Expr {
        let h = 1e-6;
        Expr::Bin(
            '/',
            Box::new(Expr::Bin(
                '-',
                Box::new(self.shift(v, h)),
                Box::new(self.shift(v, -h)),
            )),
            Box::new(Expr::Num(2.0 * h)),
        )
    }

    fn shift(&self, v: Var, s: f64) -> Expr {
        let moved = |e: Expr| Expr::Bin('+', Box::new(e), Box::new(Expr::Num(s)));
        match self {
            Expr::T if v == Var::T => moved(Expr::T),
            Expr::X(i) if v == Var::X(*i) => moved(Expr::X(*i)),
            Expr::Num(_) | Expr::X(_) | Expr::T => self.clone(),
            Expr::Neg(a) => Expr::Neg(Box::new(a.shift(v, s))),
            Expr::Bin(o, a, b) => Expr::Bin(*o, Box::new(a.shift(v, s)), Box::new(b.shift(v, s))),
            Expr::Call(f, a) => Expr::Call(*f, a.iter().map(|e| e.shift(v, s)).collect()),
        }
    }
}

/// What an expression is differentiated by.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Var {
    X(usize),
    T,
}

/// The value of an expression without x and t.
fn constant(e: &Expr) -> Option<f64> {
    let free = |v| !e.depends_on(v);
    (free(Var::T) && (0..3).all(|i| free(Var::X(i)))).then(|| e.eval(&[0.0; 3], 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_and_deep_expressions_have_a_limit() {
        // The stack of a worker thread, not that of the program.
        let sum = |n: usize| vec!["x*t"; n].join(" + ");
        let e = Expr::parse(&sum(950)).unwrap();
        assert_eq!(e.eval(&[1.0], 2.0), 1900.0);
        assert_eq!(e.dt().eval(&[1.0], 2.0), 950.0);
        assert_eq!(e.dt().dt().eval(&[1.0], 2.0), 0.0);
        // Every level of a product makes the derivative one deeper.
        let e2 = Expr::parse(&vec!["t"; 300].join("*")).unwrap();
        assert_eq!(e2.dt().eval(&[1.0], 1.0), 300.0);
        let say = |s: &str| Expr::parse(s).unwrap_err().message;
        assert!(say(&sum(200_000)).contains("too long"));
        let deep = |n: usize| format!("{}x{}", "(".repeat(n), ")".repeat(n));
        assert!(Expr::parse(&deep(190)).is_ok());
        assert!(say(&deep(200_000)).contains("inside each other"));
        assert!(say(&"-".repeat(200_000)).contains("inside each other"));
        assert!(say(&"sin(".repeat(200_000)).contains("inside each other"));
        // Names count with what they stand for.
        let names = [("k".to_string(), e)];
        let e = Expr::parse_with(&vec!["k"; 200].join(" + "), &names).unwrap_err();
        assert!(e.message.contains("too long"), "{e}");
    }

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

    #[test]
    fn gradients_match_differences() {
        let p = [0.3, 0.7, 0.2];
        for s in [
            "sin(pi*x)*cos(y) + z",
            "atan2(y - 2, x*z + t)",
            "x^3*y^2/(1 + z)",
            "pow(x + y, 2.5)",
            "exp(-x*y) + sqrt(1 + x) + log(2 + y)",
            "x^y",
            "max(x, y)*x",
        ] {
            let e = Expr::parse(s).unwrap();
            for i in 0..3 {
                let (mut a, mut b) = (p, p);
                a[i] += 1e-5;
                b[i] -= 1e-5;
                let fd = (e.eval(&a, 0.0) - e.eval(&b, 0.0)) / 2e-5;
                let d = e.dx(i).eval(&p, 0.0);
                assert!((d - fd).abs() < 1e-7, "{s} d{i}: {d} vs {fd}");
            }
        }
    }
}

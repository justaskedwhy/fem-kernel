//! Quantities and values of the problem file (D-015, D-037, D-104).
//!
//! The kernel never converts a value between units (D-015): a quantity is
//! its number and its unit, and units are only compared.

use fem_schema::generated::problem::{ExprText, Quantity, Units, UnitsSystem, Value};
use fem_units::{Unit, UnitTable};

use crate::expr::Expr;

/// How unit mismatches are reported (`[units] check`, D-015).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Check {
    /// Mismatch is a plan error.
    Error,
    /// Mismatch is a warning.
    Warn,
    /// Not checked.
    Off,
}

/// A value of the problem file.
#[derive(Clone, Debug)]
pub enum Val {
    /// The same number everywhere.
    Const(f64, Unit),
    /// A function of (x, t).
    Expr(Expr, Unit),
}

impl Val {
    /// Its unit.
    pub fn unit(&self) -> Unit {
        match self {
            Val::Const(_, u) | Val::Expr(_, u) => *u,
        }
    }

    /// Its value at (x, t).
    pub fn at(&self, x: &[f64], t: f64) -> f64 {
        match self {
            Val::Const(v, _) => *v,
            Val::Expr(e, _) => e.eval(x, t),
        }
    }

    /// True when it changes with t.
    pub fn depends_on_t(&self) -> bool {
        matches!(self, Val::Expr(e, _) if e.depends_on_t())
    }

    /// Its `k`-th time derivative.
    pub fn dt(&self, k: u8) -> Val {
        let mut v = self.clone();
        for _ in 0..k {
            v = match v {
                Val::Const(_, u) => Val::Const(0.0, u),
                Val::Expr(e, u) => Val::Expr(e.dt(), u),
            };
        }
        v
    }
}

impl Val {
    /// Its derivative along `x_i`.
    pub fn dx(&self, i: usize) -> Val {
        match self {
            Val::Const(_, u) => Val::Const(0.0, *u),
            Val::Expr(e, u) => Val::Expr(e.dx(i), *u),
        }
    }
}

/// The units context of one problem: alias table, system, time scale.
#[derive(Debug)]
pub struct UnitCtx {
    /// Built-in units plus the problem's aliases.
    pub table: UnitTable,
    /// `[units] system = "nondimensional"`.
    pub nondimensional: bool,
    /// `[units] time_scale` as (number, unit), when set (D-037).
    pub time_scale: Option<(f64, Unit)>,
    /// `[units] check`.
    pub check: Check,
}

impl UnitCtx {
    /// From the `[units]` table.
    pub fn new(units: Option<&Units>) -> Result<UnitCtx, String> {
        let mut aliases: Vec<(String, String)> = units
            .map(|u| {
                u.aliases
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            })
            .unwrap_or_default();
        aliases.sort();
        let table = UnitTable::builtin()
            .with_aliases(&aliases)
            .map_err(|e| format!("[units] aliases: {e}"))?;
        let check = match units.and_then(|u| u.check) {
            Some(fem_schema::generated::problem::UnitsCheck::Warn) => Check::Warn,
            Some(fem_schema::generated::problem::UnitsCheck::Off) => Check::Off,
            _ => Check::Error,
        };
        let mut cx = UnitCtx {
            table,
            nondimensional: units.and_then(|u| u.system) == Some(UnitsSystem::Nondimensional),
            time_scale: None,
            check,
        };
        if let Some(ts) = units.and_then(|u| u.time_scale.as_ref()) {
            let (v, u) = cx.quantity(ts)?;
            let s = Unit::parse("s").expect("s");
            if u.dim != s.dim {
                return Err(format!(
                    "[units] time_scale must be a time, not {}",
                    u.canonical()
                ));
            }
            cx.time_scale = Some((v, u));
        }
        Ok(cx)
    }

    /// A unit expression.
    pub fn unit(&self, text: &str) -> Result<Unit, String> {
        self.table
            .parse(text)
            .map_err(|e| format!("unit '{text}': {e}"))
    }

    /// The length unit of the run: metres, or 1 for nondimensional
    /// problems. The mesh is checked against it after meshing.
    pub fn length_unit(&self) -> Unit {
        if self.nondimensional {
            Unit::ONE
        } else {
            Unit::parse("m").expect("m")
        }
    }

    /// A quantity: `"600 s"`, `{ value, units }` or a bare number
    /// (dimensionless).
    pub fn quantity(&self, q: &Quantity) -> Result<(f64, Unit), String> {
        match q {
            Quantity::Number(v) => Ok((*v, Unit::ONE)),
            Quantity::Object { units, value } => Ok((*value, self.unit(units)?)),
            Quantity::String(s) => self.quantity_text(s),
        }
    }

    /// `"<number> <unit>"` (one space, D-104) or a number.
    pub fn quantity_text(&self, s: &str) -> Result<(f64, Unit), String> {
        let s = s.trim();
        let (num, unit) = match s.split_once(' ') {
            Some((n, u)) => (n, Some(u.trim())),
            None => (s, None),
        };
        let v: f64 = num.parse().map_err(|_| {
            format!(
                "'{s}' is not a quantity: write a number, a space and a unit, e.g. \"7800 kg*m^-3\""
            )
        })?;
        let u = match unit {
            Some(u) if !u.is_empty() => self.unit(u)?,
            _ => Unit::ONE,
        };
        Ok((v, u))
    }

    /// A value: number, quantity, expression (files are M4).
    pub fn value(&self, v: &Value) -> Result<Val, String> {
        match v {
            Value::Variant0(x) => Ok(Val::Const(*x, Unit::ONE)),
            Value::Variant1(s) => {
                let (x, u) = self.quantity_text(s)?;
                Ok(Val::Const(x, u))
            }
            Value::Variant2 { units, value } => Ok(Val::Const(*value, self.unit(units)?)),
            Value::Variant3 {
                expr: ExprText::String(expr),
                units,
            } => {
                let u = units.as_ref().map_or(Ok(Unit::ONE), |u| self.unit(u))?;
                self.expression(expr, u)
            }
            Value::Variant3 {
                expr: ExprText::Array(_),
                ..
            } => Err("a list of expressions is a vector; one value is needed here".into()),
            Value::Variant4 { file, .. } => Err(format!(
                "values from files ({file}) are read by the reference modules of M4; not supported yet"
            )),
        }
    }

    fn expression(&self, text: &str, unit: Unit) -> Result<Val, String> {
        Expr::parse(text)
            .map(|e| Val::Expr(e, unit))
            .map_err(|e| format!("expr \"{text}\": {e}"))
    }

    /// How many components a value has: the length of a list of
    /// expressions, else 1.
    pub fn components(v: &Value) -> usize {
        match v {
            Value::Variant3 {
                expr: ExprText::Array(a),
                ..
            } => a.len(),
            _ => 1,
        }
    }

    /// A value for each of `n` components: a list of expressions gives one
    /// each, anything else is the same value for all.
    pub fn values(&self, v: &Value, n: usize) -> Result<Vec<Val>, String> {
        let Value::Variant3 {
            expr: ExprText::Array(a),
            units,
        } = v
        else {
            return Ok(vec![self.value(v)?; n]);
        };
        if a.len() != n {
            return Err(format!("{} expressions for {n} component(s)", a.len()));
        }
        let u = units.as_ref().map_or(Ok(Unit::ONE), |u| self.unit(u))?;
        a.iter().map(|e| self.expression(e, u)).collect()
    }

    /// A time quantity as the number the run uses: divided by the time
    /// scale when there is one (then both must have the same unit, since
    /// the kernel converts nothing), else as given. Returns the number and
    /// the run's time unit.
    pub fn time(&self, q: &Quantity) -> Result<(f64, Unit), String> {
        let (v, u) = self.quantity(q)?;
        match self.time_scale {
            Some((ts, tu)) => {
                if u == Unit::ONE {
                    return Ok((v, Unit::ONE));
                }
                if u != tu {
                    return Err(format!(
                        "time {v} {} and time_scale {ts} {} must use the same unit (the kernel converts no values, D-015)",
                        u.canonical(),
                        tu.canonical()
                    ));
                }
                Ok((v / ts, Unit::ONE))
            }
            None => Ok((v, u)),
        }
    }
}

//! Quantities and values of the problem file (D-015, D-037, D-104).
//!
//! The kernel never converts a value between units (D-015): a quantity is
//! its number and its unit, and units are only compared.

use fem_form::Shape;
use fem_schema::generated::problem::{ExprText, Quantity, Units, UnitsSystem, Value};
use fem_units::{Unit, UnitTable};

use crate::expr::Expr;
use crate::files::{FileSource, FileValues};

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

/// One entry of a list.
enum Entry<'a> {
    Expr(&'a str),
    Const(&'a Quantity),
}

/// The entries of a list, as rows; a vector is one row. `None` when the
/// value is not a list.
fn entries(v: &Value) -> Option<Vec<Vec<Entry<'_>>>> {
    fn texts(r: &[String]) -> Vec<Entry<'_>> {
        r.iter().map(|e| Entry::Expr(e)).collect()
    }
    Some(match v {
        Value::Variant3 { expr, .. } => match expr {
            ExprText::Variant0(_) => return None,
            ExprText::Variant1(r) => vec![texts(r)],
            ExprText::Variant2(rows) => rows.iter().map(|r| texts(r)).collect(),
        },
        Value::Variant5(r) => vec![r.iter().map(Entry::Const).collect()],
        Value::Variant6(rows) => rows
            .iter()
            .map(|r| r.iter().map(Entry::Const).collect())
            .collect(),
        _ => return None,
    })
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
    /// Reads the files values come from.
    pub files: Option<FileSource>,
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
            files: None,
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

    /// The values of a file, when `v` names one.
    pub fn file(&self, v: &Value) -> Option<Result<FileValues, String>> {
        let Value::Variant4 {
            file,
            dataset,
            units,
        } = v
        else {
            return None;
        };
        let unit = units.as_ref().map(|u| self.unit(u)).transpose();
        let Some(from) = &self.files else {
            return Some(Err(format!("{file} cannot be read here")));
        };
        Some(unit.and_then(|u| from.read(file, dataset.as_deref(), u)))
    }

    /// A value: number, quantity, expression.
    pub fn value(&self, v: &Value) -> Result<Val, String> {
        match v {
            Value::Variant0(x) => Ok(Val::Const(*x, Unit::ONE)),
            Value::Variant1(s) => {
                let (x, u) = self.quantity_text(s)?;
                Ok(Val::Const(x, u))
            }
            Value::Variant2 { units, value } => Ok(Val::Const(*value, self.unit(units)?)),
            Value::Variant3 {
                expr: ExprText::Variant0(expr),
                units,
            } => {
                let u = units.as_ref().map_or(Ok(Unit::ONE), |u| self.unit(u))?;
                self.expression(expr, u)
            }
            Value::Variant3 { .. } | Value::Variant5(_) | Value::Variant6(_) => {
                Err("a list is a vector or a matrix; one value is needed here".into())
            }
            Value::Variant4 { file, .. } => Err(format!(
                "a file ({file}) can give a [coefficients] entry or an [initial] value, not this one"
            )),
        }
    }

    fn expression(&self, text: &str, unit: Unit) -> Result<Val, String> {
        Expr::parse(text)
            .map(|e| Val::Expr(e, unit))
            .map_err(|e| format!("expr \"{text}\": {e}"))
    }

    /// How many entries a value has: 1 unless it is a list or a list of
    /// rows.
    pub fn components(v: &Value) -> usize {
        entries(v).map_or(1, |rows| rows.iter().map(Vec::len).sum())
    }

    /// A value for each of `n` components: a list gives one each, anything
    /// else is the same value for all.
    pub fn values(&self, v: &Value, n: usize) -> Result<Vec<Val>, String> {
        if entries(v).is_none() {
            return Ok(vec![self.value(v)?; n]);
        }
        let (shape, vals) = self.shaped(v)?;
        match shape {
            Shape::Matrix(..) => Err("a list of rows is a matrix; a vector is needed here".into()),
            _ if vals.len() != n => Err(format!("{} values for {n} component(s)", vals.len())),
            _ => Ok(vals),
        }
    }

    /// A value with the shape it is written in: a list is a vector, a list
    /// of rows a matrix, row after row (D-124).
    pub fn shaped(&self, v: &Value) -> Result<(Shape, Vec<Val>), String> {
        let Some(rows) = entries(v) else {
            return Ok((Shape::Scalar, vec![self.value(v)?]));
        };
        let width = rows[0].len();
        if let Some(k) = rows.iter().position(|r| r.len() != width) {
            return Err(format!(
                "row {} has {} entries, row 1 has {width}; the rows of a matrix have the same length",
                k + 1,
                rows[k].len()
            ));
        }
        let side = |n: usize| {
            u8::try_from(n).map_err(|_| format!("{n} entries in one direction; at most 255"))
        };
        let shape = match v {
            Value::Variant6(_)
            | Value::Variant3 {
                expr: ExprText::Variant2(_),
                ..
            } => Shape::Matrix(side(rows.len())?, side(width)?),
            _ => {
                side(width)?;
                Shape::of_components(width)
            }
        };
        let common = match v {
            Value::Variant3 { units: Some(u), .. } => self.unit(u)?,
            _ => Unit::ONE,
        };
        let vals = rows
            .iter()
            .flatten()
            .map(|e| match e {
                Entry::Expr(e) => self.expression(e, common),
                Entry::Const(q) => self.quantity(q).map(|(x, u)| Val::Const(x, u)),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let unit = vals[0].unit();
        if let Some(k) = vals.iter().position(|v| v.unit() != unit) {
            let at = match shape {
                Shape::Matrix(..) => format!("row {}, column {}", k / width + 1, k % width + 1),
                _ => format!("entry {}", k + 1),
            };
            return Err(format!(
                "{at} is in {}, the first one in {}; all entries need the same unit",
                vals[k].unit().canonical(),
                unit.canonical()
            ));
        }
        Ok((shape, vals))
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

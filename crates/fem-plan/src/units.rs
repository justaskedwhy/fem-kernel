//! Quantities and values of the problem file (D-015, D-037, D-104).
//!
//! The kernel never converts a value between units (D-015): a quantity is
//! its number and its unit, and units are only compared. The one exception
//! are times: `end = "10 min"` in a problem in seconds is 600, by the exact
//! scale between the two units, here and nowhere else (D-137).

use fem_form::Shape;
use fem_ids::{ErrorCode, codes, warnings};
use fem_schema::generated::problem::{ExprText, Quantity, Units, UnitsSystem, Value};
use fem_units::{Unit, UnitTable};

use crate::diag::Diags;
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

/// Why the `[units]` table cannot be used.
#[derive(Clone, Debug, PartialEq)]
pub struct UnitsProblem {
    /// Catalog code.
    pub code: ErrorCode,
    /// Path in the problem file.
    pub path: &'static str,
    /// What is wrong.
    pub message: String,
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
    pub fn new(units: Option<&Units>) -> Result<UnitCtx, UnitsProblem> {
        let problem = |code, path, message| UnitsProblem {
            code,
            path,
            message,
        };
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
            .map_err(|e| problem(e.code(), "units.aliases", format!("[units] aliases: {e}")))?;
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
            let at = "units.time_scale";
            let (v, u) = cx
                .quantity(ts)
                .map_err(|e| problem(codes::UNITS_SYNTAX, at, e))?;
            // Only its dimension is asked for here: the scale is `v` times `u`.
            if let Err(e) = fem_units::nondimensionalize_time(Unit::ONE, u) {
                return Err(problem(e.code(), at, format!("[units] time_scale: {e}")));
            }
            cx.time_scale = Some((v, u));
        }
        Ok(cx)
    }

    /// Compares the unit of a value with the one wanted, as `[units] check`
    /// says (D-015): an error or a warning `units.mismatch` at `path`, or
    /// nothing. `what` starts the sentence: "the value", "the target". False
    /// when it was an error.
    pub fn same(&self, what: &str, have: Unit, want: Unit, path: &str, d: &mut Diags) -> bool {
        let Some(hint) = fem_units::check(want, have).hint() else {
            return true;
        };
        let m = format!(
            "{what} is in {}, but {} is needed here",
            have.canonical(),
            want.canonical()
        );
        match self.check {
            Check::Off => {}
            Check::Error => d.error(codes::UNITS_MISMATCH, path, m).help = Some(hint),
            Check::Warn => d.warn(warnings::UNITS_MISMATCH, path, m).help = Some(hint),
        }
        self.check != Check::Error
    }

    /// The unit of the `k`-th time derivative of something in `u`, with the
    /// run's time in `time`.
    pub fn rate(&self, u: Unit, time: Unit, k: usize) -> Unit {
        (0..k).try_fold(u, |u, _| u.div(time)).unwrap_or(Unit::ONE)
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

    /// The run's unit of time: seconds, or 1 with a time scale or in a
    /// nondimensional problem (D-037).
    pub fn time_unit(&self) -> Unit {
        if self.nondimensional || self.time_scale.is_some() {
            Unit::ONE
        } else {
            Unit::parse("s").expect("s")
        }
    }

    /// A time quantity at `path` as the number the run uses: in the unit of
    /// the time scale and divided by it when there is one, else as given.
    /// Returns the number and its unit; `None` after an error.
    pub fn time(&self, q: &Quantity, path: &str, d: &mut Diags) -> Option<(f64, Unit)> {
        let (v, u) = match self.quantity(q) {
            Ok(q) => q,
            Err(e) => {
                d.error(codes::PLAN_BAD_VALUE, path, e);
                return None;
            }
        };
        match self.time_scale {
            Some((ts, tu)) if u != Unit::ONE => {
                let v = self.time_in(v, u, tu, path, d)?;
                Some((v / ts, Unit::ONE))
            }
            _ => Some((v, u)),
        }
    }

    /// The time `v` in `have` as a number in `want`: by their exact scale
    /// when both are units of time (D-137). Any other pair is compared as
    /// everything else is. `None` after an error.
    pub fn time_in(
        &self,
        v: f64,
        have: Unit,
        want: Unit,
        path: &str,
        d: &mut Diags,
    ) -> Option<f64> {
        let time = |u: Unit| fem_units::nondimensionalize_time(Unit::ONE, u).is_ok();
        if have == want || !time(have) || !time(want) {
            return self.same("the time", have, want, path, d).then_some(v);
        }
        match have.scale.div(want.scale) {
            Ok(s) => Some(s.apply(v)),
            Err(_) => {
                let m = format!(
                    "the time is in {}, the run in {}, and no exact factor between them fits",
                    have.canonical(),
                    want.canonical()
                );
                d.error(codes::PROBLEM_SCALE_UNRELATED, path, m).help =
                    Some("write both times in the same unit".into());
                None
            }
        }
    }
}

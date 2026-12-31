//! Quantities and values of the problem file (D-015, D-037, D-104).
//!
//! Every value is brought into the problem's unit system once, here, when
//! the file is loaded (D-160): `"210 GPa"` is 2.1e11 in SI. From then on the
//! kernel only compares units and converts nothing (D-015).

use fem_form::Shape;
use fem_ids::{ErrorCode, codes, warnings};
use fem_schema::generated::problem::{
    ExprText, ProblemFile, Quantity, UnitChoice, Units, UnitsSystem, UnitsSystemName, Value,
};
use fem_units::{Dim, Scale, Unit, UnitTable, UnitsError};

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

/// A consistent set of units: one scale for each base dimension, in the
/// order of [`Dim`]. The unit of everything else follows from these.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct System([Scale; 7]);

/// Places in [`Dim`].
const LENGTH: usize = 0;
const MASS: usize = 1;
const TIME: usize = 2;

impl System {
    /// m, kg, s, A, K, mol, cd.
    pub const SI: System = System([Scale::ONE; 7]);

    /// The unit that this system has for a dimension.
    pub fn unit(&self, dim: Dim) -> Result<Unit, UnitsError> {
        let mut scale = Scale::ONE;
        for (s, n) in self.0.iter().zip(dim.0) {
            scale = scale.mul(s.powi(n)?)?;
        }
        Ok(Unit { dim, scale })
    }

    /// From the table `[units] system`: units of base dimensions, or of
    /// force or stress, which say what the unit of mass is.
    fn read(given: &UnitChoice, table: &UnitTable) -> Result<System, UnitsProblem> {
        let bad = |key: &str, message: String| UnitsProblem {
            code: codes::PLAN_BAD_VALUE,
            path: "units.system",
            message: format!("[units] system: {key}: {message}"),
        };
        let unit = |key: &str, text: &Option<String>, like: &str| {
            let Some(text) = text else { return Ok(None) };
            let u = table
                .parse(text)
                .map_err(|e| bad(key, format!("unit '{text}': {e}")))?;
            let want = Unit::parse(like).expect("a unit");
            match u.dim == want.dim {
                true => Ok(Some(u.scale)),
                false => Err(bad(
                    key,
                    format!("'{text}' is not a unit of {key}, such as {like}"),
                )),
            }
        };
        let mut s = [Scale::ONE; 7];
        let base = [
            ("length", &given.length, "m"),
            ("mass", &given.mass, "kg"),
            ("time", &given.time, "s"),
            ("current", &given.current, "A"),
            ("temperature", &given.temperature, "K"),
            ("amount", &given.amount, "mol"),
            ("luminosity", &given.luminosity, "cd"),
        ];
        for (s, (key, text, like)) in s.iter_mut().zip(base) {
            *s = unit(key, text, like)?.unwrap_or(Scale::ONE);
        }
        let mut by = given.mass.as_ref().map(|_| ("mass", s[MASS]));
        // Mass from a force M L T^-2 or a stress M L^-1 T^-2.
        let derived = [
            ("force", &given.force, "N", 1),
            ("stress", &given.stress, "Pa", -1),
        ];
        for (key, text, like, l) in derived {
            let Some(u) = unit(key, text, like)? else {
                continue;
            };
            let mass = || u.mul(s[TIME].powi(2)?)?.div(s[LENGTH].powi(l)?);
            let mass = mass().map_err(|e| bad(key, e.to_string()))?;
            match by {
                Some((other, m)) if m != mass => {
                    return Err(bad(
                        key,
                        format!(
                            "this unit does not go with the one of {other}: each of the two says what the unit of mass is; leave one out"
                        ),
                    ));
                }
                _ => by = Some((key, mass)),
            }
            s[MASS] = mass;
        }
        Ok(System(s))
    }
}

/// The units context of one problem: alias table, system, time scale.
#[derive(Debug)]
pub struct UnitCtx {
    /// Built-in units plus the problem's aliases.
    pub table: UnitTable,
    /// `[units] system = "nondimensional"`.
    pub nondimensional: bool,
    /// The units everything is in; SI in a nondimensional problem, where
    /// it is only for messages.
    pub system: System,
    /// `[units] time_scale` as (number, unit), when set (D-037).
    pub time_scale: Option<(f64, Unit)>,
    /// `[units] check`.
    pub check: Check,
    /// Reads the files values come from.
    pub files: Option<FileSource>,
}

/// How the message about a unit without an exact factor begins.
const NO_FACTOR: &str = "there is no exact factor";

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
        let system = units.and_then(|u| u.system.as_ref());
        let nondimensional = matches!(
            system,
            Some(UnitsSystem::UnitsSystemName(
                UnitsSystemName::Nondimensional
            ))
        );
        let system = match system {
            Some(UnitsSystem::UnitChoice(c)) => System::read(c, &table)?,
            _ => System::SI,
        };
        let mut cx = UnitCtx {
            table,
            nondimensional,
            system,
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
        let need = want.canonical();
        let (m, hint) = if have == Unit::ONE {
            let m = format!("{what} has no unit, but {need} is needed here");
            let h = format!(
                "write it with its unit, such as \"5 {need}\"; 0 needs one too: \"0 {need}\""
            );
            (m, h)
        } else if want == Unit::ONE && self.nondimensional {
            let m = format!(
                "{what} is in {}, but this problem has no units",
                have.canonical()
            );
            let h = "write a plain number, or take system = \"nondimensional\" out of [units] and give every value its unit";
            (m, h.into())
        } else {
            (
                format!(
                    "{what} is in {}, but {need} is needed here",
                    have.canonical()
                ),
                hint,
            )
        };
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

    /// The number of a value and its unit, in the problem's system. The
    /// factor between two units is exact, and 1 changes nothing.
    pub fn scaled(&self, v: f64, u: Unit) -> Result<(f64, Unit), String> {
        let (by, to) = self.factor(u)?;
        Ok((if by == Scale::ONE { v } else { by.apply(v) }, to))
    }

    /// What takes numbers in `u` to the unit of the problem's system, and
    /// that unit.
    pub fn factor(&self, u: Unit) -> Result<(Scale, Unit), String> {
        let to = self
            .system
            .unit(u.dim)
            .and_then(|to| Ok((to, u.scale.div(to.scale)?)));
        to.map(|(to, by)| (by, to)).map_err(|_| {
            format!(
                "{NO_FACTOR} between {} and the units of the problem; write the value in another unit",
                u.canonical()
            )
        })
    }

    /// The problem's unit for what `text` is a unit of.
    pub fn own_unit(&self, text: &str) -> Result<Unit, String> {
        Ok(self.factor(self.unit(text)?)?.1)
    }

    /// The texts and tables in `v` that are quantities with a unit, in the
    /// problem's system: the params of modules and `[geometry]`. All else
    /// stays as it is, and so does a quantity whose unit is the system's.
    pub fn rewrite(&self, v: &mut serde_json::Value) {
        use serde_json::Value as Json;
        if self.nondimensional {
            return;
        }
        match v {
            Json::String(s) => {
                let Some((_, name)) = s.trim().split_once(' ') else {
                    return;
                };
                let Ok((x, u)) = self.quantity_text(s) else {
                    return;
                };
                if self.unit(name).is_ok_and(|given| given != u) {
                    *s = format!("{x} {}", u.canonical());
                }
            }
            Json::Object(m) => {
                let q = (m.len() == 2)
                    .then(|| m.get("value")?.as_f64().zip(m.get("units")?.as_str()))
                    .flatten()
                    .and_then(|(x, u)| Some((x, self.unit(u).ok()?)));
                match q {
                    Some((x, given)) => {
                        if let Ok((x, u)) = self.scaled(x, given) {
                            if u != given {
                                m.insert("value".into(), x.into());
                                m.insert("units".into(), u.canonical().into());
                            }
                        }
                    }
                    None => m.values_mut().for_each(|v| self.rewrite(v)),
                }
            }
            Json::Array(l) => l.iter_mut().for_each(|v| self.rewrite(v)),
            _ => {}
        }
    }

    /// The problem with every quantity in `[geometry]` and in the params of
    /// modules in its own system (D-160), when that changes any. The rest of
    /// the file is read through the other functions here.
    pub fn params_of(&self, doc: &ProblemFile) -> Option<ProblemFile> {
        fn walk(cx: &UnitCtx, v: &mut serde_json::Value) {
            match v {
                serde_json::Value::Object(m) => {
                    for (k, v) in m {
                        match k == "params" {
                            true => cx.rewrite(v),
                            false => walk(cx, v),
                        }
                    }
                }
                serde_json::Value::Array(l) => l.iter_mut().for_each(|v| walk(cx, v)),
                _ => {}
            }
        }
        let old = serde_json::to_value(doc).ok()?;
        let mut new = old.clone();
        walk(self, &mut new);
        if let Some(g) = new.get_mut("geometry") {
            self.rewrite(g);
        }
        (new != old).then(|| serde_json::from_value(new).ok())?
    }

    /// A unit expression, as it is written.
    pub fn unit(&self, text: &str) -> Result<Unit, String> {
        self.table.parse(text).map_err(|e| self.bad_unit(text, &e))
    }

    /// Why `text` is not a unit, and what is close to it.
    fn bad_unit(&self, text: &str, e: &UnitsError) -> String {
        let hint = match e {
            UnitsError::UnknownSymbol { symbol, .. } => {
                let small = symbol.trim_start_matches('°').to_lowercase();
                match small.as_str() {
                    "degc" | "celsius" | "degf" | "fahrenheit" => {
                        "; temperatures are in kelvin here: 20 degC is \"293.15 K\", and a difference of 1 degC is \"1 K\"".into()
                    }
                    _ => match self.table.meant(symbol) {
                        Some(m) => format!("; did you mean {m}?"),
                        None => "; a unit is made of SI units such as m, kg, s, K, N, Pa, W with * / ^, or a name from [units] aliases".to_string(),
                    },
                }
            }
            _ => String::new(),
        };
        format!("unit '{text}': {e}{hint}")
    }

    /// The length unit of the run: that of the system, or 1 for
    /// nondimensional problems. A mesh in another unit of length is scaled
    /// to it once (D-159).
    pub fn length_unit(&self) -> Unit {
        if self.nondimensional {
            return Unit::ONE;
        }
        let m = Unit::parse("m").expect("m");
        Unit {
            scale: self.system.0[LENGTH],
            ..m
        }
    }

    /// A quantity: `"600 s"`, `{ value, units }` or a bare number
    /// (dimensionless), in the problem's system.
    pub fn quantity(&self, q: &Quantity) -> Result<(f64, Unit), String> {
        match q {
            Quantity::Number(v) => Ok((*v, Unit::ONE)),
            Quantity::Object { units, value } => self.scaled(*value, self.unit(units)?),
            Quantity::String(s) => self.quantity_text(s),
        }
    }

    /// `"<number> <unit>"` (one space, D-104) or a number, in the problem's
    /// system.
    pub fn quantity_text(&self, s: &str) -> Result<(f64, Unit), String> {
        let s = s.trim();
        let (num, unit) = match s.split_once(' ') {
            Some((n, u)) => (n, Some(u.trim())),
            None => (s, None),
        };
        let v: f64 = num.parse().map_err(|_| {
            let e = format!("'{s}' is not a number with a unit");
            match self.meant_as(s) {
                Some(m) => format!("{e}; {m}"),
                None => {
                    format!("{e}; write a number, a space and a unit, such as \"7800 kg*m^-3\"")
                }
            }
        })?;
        let u = match unit {
            Some(u) if !u.is_empty() => self.unit(u)?,
            _ => Unit::ONE,
        };
        self.scaled(v, u)
    }

    /// What a text that is no quantity seems to be: an expression in x and
    /// t, or a number with its unit right after it.
    fn meant_as(&self, s: &str) -> Option<String> {
        let sign = |c: char| c.is_ascii_digit() || matches!(c, '.' | '-' | '+');
        let ends: Vec<usize> = s
            .char_indices()
            .map(|(i, _)| i)
            .chain([s.len()])
            .filter(|i| *i > 0 && s[..*i].starts_with(sign))
            .collect();
        for i in ends.into_iter().rev() {
            let (n, u) = s.split_at(i);
            if n.trim().parse::<f64>().is_ok() && !u.is_empty() && self.unit(u.trim()).is_ok() {
                return Some(format!(
                    "put one space between the number and the unit: \"{} {}\"",
                    n.trim(),
                    u.trim()
                ));
            }
        }
        // An expression with its unit behind it, as in "900*x W/m^3".
        if let Some((e, u)) = s.rsplit_once(' ') {
            if Expr::parse(e).is_ok() && self.unit(u).is_ok() {
                return Some(format!(
                    "an expression is written {{ expr = \"{}\", units = \"{u}\" }}",
                    e.trim()
                ));
            }
        }
        if Expr::parse(s).is_ok() {
            return Some(format!(
                "an expression in x and t is written {{ expr = \"{s}\", units = \"...\" }}, without units when it has none"
            ));
        }
        None
    }

    /// The values of a file, when `v` names one.
    pub fn file(&self, v: &Value) -> Option<Result<FileValues, String>> {
        let Value::Variant4 {
            file,
            dataset,
            units,
            location,
        } = v
        else {
            return None;
        };
        let unit = units.as_ref().map(|u| self.unit(u)).transpose();
        let Some(from) = &self.files else {
            return Some(Err(format!("{file} cannot be read here")));
        };
        let read = |u| {
            let mut f = from.read(file, dataset.as_deref(), u, location.map(|l| l.to_string()))?;
            (f.scale, f.unit) = self.factor(f.unit)?;
            Ok(f)
        };
        Some(unit.and_then(read))
    }

    /// A value: number, quantity, expression.
    pub fn value(&self, v: &Value) -> Result<Val, String> {
        match v {
            Value::Variant0(x) => Ok(Val::Const(*x, Unit::ONE)),
            Value::Variant1(s) => {
                let (x, u) = self.quantity_text(s)?;
                Ok(Val::Const(x, u))
            }
            Value::Variant2 { units, value } => {
                let (x, u) = self.scaled(*value, self.unit(units)?)?;
                Ok(Val::Const(x, u))
            }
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

    /// What the expression gives is in `unit`; `x` and `t` in it count in the
    /// problem's units.
    fn expression(&self, text: &str, unit: Unit) -> Result<Val, String> {
        let e = Expr::parse(text).map_err(|e| format!("expr \"{text}\": {e}"))?;
        let (by, unit) = self.factor(unit)?;
        Ok(Val::Expr(e.scaled(by), unit))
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
            u32::try_from(n)
                .map_err(|_| format!("{n} entries in one direction; at most {}", u32::MAX))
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

    /// The run's unit of time: that of the system, or 1 with a time scale or
    /// in a nondimensional problem (D-037).
    pub fn time_unit(&self) -> Unit {
        if self.nondimensional || self.time_scale.is_some() {
            Unit::ONE
        } else {
            self.system_time()
        }
    }

    /// The unit of time of the system: seconds in SI.
    pub fn system_time(&self) -> Unit {
        let s = Unit::parse("s").expect("s");
        Unit {
            scale: self.system.0[TIME],
            ..s
        }
    }

    /// A time quantity at `path` as the number the run uses: in the unit of
    /// the time scale and divided by it when there is one, else as given.
    /// Returns the number and its unit; `None` after an error.
    pub fn time(&self, q: &Quantity, path: &str, d: &mut Diags) -> Option<(f64, Unit)> {
        let (v, u) = match self.quantity(q) {
            Ok(q) => q,
            Err(e) if e.starts_with(NO_FACTOR) => {
                d.error(codes::PROBLEM_SCALE_UNRELATED, path, e);
                return None;
            }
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

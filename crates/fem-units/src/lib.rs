//! `fem-units` (layer L0): parse, combine and compare physical units
//! symbolically.
//!
//! The kernel never converts values between units (D-015). A unit here is a
//! *label* that must match exactly, not a conversion factor. It is stored as
//! a [`Dim`] (the powers of the 7 SI base dimensions) plus an exact [`Scale`]
//! (D-067), so the kernel can tell that `cm` and `in` measure the same thing
//! and by exactly how much they differ, and say so in an error message.
//!
//! ```
//! use fem_units::{Unit, UnitCheck, check};
//!
//! let pa = Unit::parse("Pa").unwrap();
//! let n_per_m2 = Unit::parse("N/m^2").unwrap();
//! assert_eq!(pa, n_per_m2);                       // same dimension, same scale
//! assert_eq!(pa.canonical(), "kg*m^-1*s^-2");
//!
//! let kpa = Unit::parse("kPa").unwrap();
//! assert!(matches!(check(pa, kpa), UnitCheck::ScaleMismatch { .. }));
//! ```
//!
//! Grammar (integer exponents only, D-037):
//!
//! ```text
//! unit     := product
//! product  := factor (("*" | "/" | " ") factor)*
//! factor   := atom ("^" int)?
//! atom     := symbol | uint | "(" product ")"
//! symbol   := prefix? name          # longest match: "min" is minute, not milli-inch
//! int      := ("-" | "+")? digit+
//! ```
//!
//! A positive integer (`1`, `60`, `10^-3`) and the symbol `pi` are allowed as
//! factors, so that every unit's [`Unit::canonical`] text parses back to the
//! same unit.
//!
//! The crate has no I/O and no global mutable state.

#![forbid(unsafe_code)]

use std::fmt;

use fem_ids::{ErrorCode, codes};

mod parse;
mod scale;
mod table;

pub use scale::Scale;

/// Exponents of the 7 SI base dimensions, in the order
/// length L, mass M, time T, current I, temperature Θ, amount N, luminosity J.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub struct Dim(pub [i8; 7]);

impl Dim {
    /// No dimension at all.
    pub const NONE: Dim = Dim([0; 7]);
    /// Index of the time exponent.
    pub const T: usize = 2;

    fn combine(self, rhs: Dim, f: impl Fn(i8, i8) -> Option<i8>) -> Result<Dim, UnitsError> {
        let mut out = [0i8; 7];
        for (i, o) in out.iter_mut().enumerate() {
            *o = f(self.0[i], rhs.0[i]).ok_or(UnitsError::Overflow)?;
        }
        Ok(Dim(out))
    }
}

/// A unit: dimension plus exact scale. `Copy`, 32 bytes, no heap.
///
/// Two units are equal exactly when their dimensions and scales are equal:
/// `"N/m^2"` equals `"Pa"`, `"kPa"` does not.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct Unit {
    /// Powers of the base dimensions.
    pub dim: Dim,
    /// Exact scale relative to the coherent SI unit.
    pub scale: Scale,
}

// `mul` and `div` return a Result (exact scales can overflow), so they are
// plain methods rather than the `*` and `/` operators.
#[allow(clippy::should_implement_trait)]
impl Unit {
    /// The dimensionless unit `"1"` (D-015).
    pub const ONE: Unit = Unit {
        dim: Dim::NONE,
        scale: Scale::ONE,
    };

    /// Parses a unit expression with the built-in table. For problem-file or
    /// manifest aliases use [`UnitTable::parse`].
    pub fn parse(text: &str) -> Result<Unit, UnitsError> {
        parse::parse(text, &|s| table::lookup(s))
    }

    /// `self × rhs`. Fails only if an exponent leaves `i8` or the exact
    /// scale leaves its range (`units.overflow`).
    pub fn mul(self, rhs: Unit) -> Result<Unit, UnitsError> {
        Ok(Unit {
            dim: self.dim.combine(rhs.dim, i8::checked_add)?,
            scale: self.scale.mul(rhs.scale)?,
        })
    }

    /// `self / rhs`.
    pub fn div(self, rhs: Unit) -> Result<Unit, UnitsError> {
        Ok(Unit {
            dim: self.dim.combine(rhs.dim, i8::checked_sub)?,
            scale: self.scale.div(rhs.scale)?,
        })
    }

    /// `self^n`, integer exponents only (D-037).
    pub fn powi(self, n: i8) -> Result<Unit, UnitsError> {
        Ok(Unit {
            dim: self.dim.combine(Dim::NONE, |a, _| a.checked_mul(n))?,
            scale: self.scale.powi(n)?,
        })
    }

    /// True when all dimension exponents are zero and the scale is 1.
    pub fn is_dimensionless(self) -> bool {
        self == Unit::ONE
    }

    /// The canonical text of this unit, e.g. `"kg*m^-1*s^-2"` for Pa or
    /// `"10^3*kg*m^-1*s^-2"` for kPa. Always parses back to `self`.
    pub fn canonical(self) -> String {
        parse::canonical(self)
    }

    /// The text of this unit for people: `Pa`, `MPa` or `N/m^3` where a unit
    /// with a name says it, else [`canonical`](Unit::canonical). It parses
    /// back to `self` too; files and messages between programs have the
    /// canonical text.
    pub fn readable(self) -> String {
        table::readable(self).unwrap_or_else(|| self.canonical())
    }
}

impl fmt::Display for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical())
    }
}

impl std::str::FromStr for Unit {
    type Err = UnitsError;
    fn from_str(s: &str) -> Result<Unit, UnitsError> {
        Unit::parse(s)
    }
}

/// Result of comparing what a port or term expects with what arrived.
///
/// A mismatch is not an error here: fem-plan turns it into an error or a
/// warning according to the `[units] check` setting (D-015).
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum UnitCheck {
    /// Same dimension and same scale.
    Match,
    /// Same dimension, different scale, e.g. Pa vs kPa.
    ScaleMismatch {
        /// What was expected.
        expected: Unit,
        /// What arrived.
        found: Unit,
    },
    /// Different dimension, e.g. Pa vs m.
    DimMismatch {
        /// What was expected.
        expected: Unit,
        /// What arrived.
        found: Unit,
    },
}

impl UnitCheck {
    /// True for [`UnitCheck::Match`].
    pub fn is_match(&self) -> bool {
        matches!(self, UnitCheck::Match)
    }

    /// The error code a caller reports for a mismatch (`units.mismatch`).
    pub fn code(&self) -> Option<ErrorCode> {
        (!self.is_match()).then_some(codes::UNITS_MISMATCH)
    }

    /// A hint for people: for a scale mismatch, the exact factor between
    /// the two units ("expected cm, found in: values differ by a factor of
    /// 2.54"). The kernel never rescales the data itself.
    pub fn hint(&self) -> Option<String> {
        match self {
            UnitCheck::Match => None,
            UnitCheck::ScaleMismatch { expected, found } => {
                let factor = found.scale.div(expected.scale).ok()?.to_f64();
                Some(format!(
                    "expected {}, found {}: values differ by a factor of {}",
                    expected.readable(),
                    found.readable(),
                    format_factor(factor)
                ))
            }
            UnitCheck::DimMismatch { expected, found } => Some(format!(
                "expected {}, found {}: different dimensions",
                expected.readable(),
                found.readable()
            )),
        }
    }
}

fn format_factor(x: f64) -> String {
    let s = format!("{x:.12}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "0" {
        format!("{x:e}")
    } else {
        s.to_string()
    }
}

/// Compares an expected unit with the one that arrived.
pub fn check(expected: Unit, found: Unit) -> UnitCheck {
    if expected == found {
        UnitCheck::Match
    } else if expected.dim == found.dim {
        UnitCheck::ScaleMismatch { expected, found }
    } else {
        UnitCheck::DimMismatch { expected, found }
    }
}

/// The unit of a quantity after time is divided by `time_scale`
/// (D-037): removes the time exponent using the given time unit.
///
/// For a velocity in `m/s` and `time_scale = "1 min"`, the result is
/// `m × 60` (metres per minute, written without time). Errors if
/// `time_scale` is not a pure time (`units.time_scale_not_time`).
pub fn nondimensionalize_time(u: Unit, time_scale: Unit) -> Result<Unit, UnitsError> {
    let mut pure_time = Dim::NONE;
    pure_time.0[Dim::T] = 1;
    if time_scale.dim != pure_time {
        return Err(UnitsError::NotTime {
            found: time_scale.canonical(),
        });
    }
    u.div(time_scale.powi(u.dim.0[Dim::T])?)
}

/// A named unit defined by an expression over known units (D-067). It
/// matches like its definition but keeps its own name for display.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alias {
    /// The alias name, e.g. `"psi"`.
    pub name: std::sync::Arc<str>,
    /// The resolved definition.
    pub unit: Unit,
}

/// The built-in units plus any aliases from a problem file or manifest.
#[derive(Clone, Debug, Default)]
pub struct UnitTable {
    aliases: Vec<Alias>,
}

static BUILTIN: UnitTable = UnitTable {
    aliases: Vec::new(),
};

impl UnitTable {
    /// The built-in table, without aliases.
    pub fn builtin() -> &'static UnitTable {
        &BUILTIN
    }

    /// A new table with these aliases added, checked in order. An alias may
    /// use built-ins and earlier aliases; it may not shadow a built-in symbol
    /// or prefixed symbol, repeat a name, or refer to itself.
    pub fn with_aliases(&self, defs: &[(String, String)]) -> Result<UnitTable, UnitsError> {
        let mut out = self.clone();
        for (name, expr) in defs {
            let bad = |reason: &str| UnitsError::AliasInvalid {
                name: name.clone(),
                reason: reason.into(),
            };
            if name.is_empty() || !name.chars().all(|c| c.is_alphabetic() || c == '_') {
                return Err(bad("an alias name uses only letters and _"));
            }
            if table::lookup(name).is_some() {
                return Err(bad("shadows a built-in unit"));
            }
            if out.alias(name).is_some() {
                return Err(bad("defined twice"));
            }
            // The alias is not yet in `out`, so a self-reference fails here.
            let unit = out.parse(expr).map_err(|e| match e {
                UnitsError::UnknownSymbol { symbol, .. } if symbol == *name => {
                    bad("refers to itself")
                }
                other => UnitsError::AliasInvalid {
                    name: name.clone(),
                    reason: other.to_string(),
                },
            })?;
            out.aliases.push(Alias {
                name: name.as_str().into(),
                unit,
            });
        }
        Ok(out)
    }

    /// Parses a unit expression, with aliases.
    pub fn parse(&self, text: &str) -> Result<Unit, UnitsError> {
        parse::parse(text, &|s| {
            self.alias(s).map(|a| a.unit).or_else(|| table::lookup(s))
        })
    }

    /// The alias with this name, if any.
    pub fn alias(&self, name: &str) -> Option<&Alias> {
        self.aliases.iter().find(|a| &*a.name == name)
    }

    /// A message with the names of the units in it: `kg*m^-1*s^-2` becomes
    /// `Pa`, and `load (Pa)` where `load` is an alias of it. The first alias
    /// of a unit is the one named.
    pub fn name_in(&self, message: &str) -> String {
        let part = |c: char| c.is_alphanumeric() || "*^-/_".contains(c);
        let named = |word: &str| {
            let mut known = self.aliases.iter().filter(|a| a.unit != Unit::ONE);
            let alias = known.find(|a| a.unit.canonical() == word);
            let known = || Unit::parse(word).ok().filter(|u| u.canonical() == word);
            let name = known().map_or_else(|| word.to_string(), Unit::readable);
            match alias {
                Some(a) => Some(format!("{} ({name})", a.name)),
                None => (name != word).then_some(name),
            }
        };
        let mut out = String::with_capacity(message.len());
        let mut rest = message;
        while let Some(at) = rest.find(part) {
            let (before, from) = rest.split_at(at);
            let end = from.find(|c| !part(c)).unwrap_or(from.len());
            out += before;
            let word = &from[..end];
            out += &named(word).unwrap_or_else(|| word.into());
            rest = &from[end..];
        }
        out + rest
    }

    /// A known unit that `name` may be meant to be, for a message about an
    /// unknown one: `Wat` is `W`, `Nm` is a product.
    pub fn meant(&self, name: &str) -> Option<String> {
        let lower = name.to_lowercase();
        if let Some((_, to)) = table::OTHER.iter().find(|(n, _)| *n == lower) {
            return Some((*to).into());
        }
        // "pa", "mpa", "KG": another case.
        let known = table::SYMBOLS.keys().copied();
        let mut same = known.clone().filter(|k| k.to_lowercase() == lower);
        if let (Some(k), None) = (same.next(), same.next()) {
            return Some(format!("`{k}`"));
        }
        // "Gpascal", "megapascal", "KPa": a prefix before a name, or in
        // another case.
        let long = table::PREFIX_NAMES
            .iter()
            .filter_map(|(n, p)| Some((*p, lower.strip_prefix(n)?)));
        let short = table::PREFIXES
            .iter()
            .filter_map(|(p, _)| Some((*p, name.strip_prefix(p)?)));
        for (prefix, rest) in long.chain(short) {
            let rest = rest.to_lowercase();
            let symbol = table::OTHER.iter().find(|(n, _)| *n == rest);
            let symbol = symbol.map(|(_, to)| to.trim_matches('`'));
            let whole = symbol.map(|s| format!("{prefix}{s}"));
            if let Some(w) = whole.filter(|w| table::lookup(w).is_some()) {
                return Some(format!("`{w}`"));
            }
        }
        if let Some(rest) = name.strip_prefix('K') {
            let w = format!("k{rest}");
            if table::lookup(&w).is_some() {
                return Some(format!("`{w}`"));
            }
        }
        // Two units without a sign between them.
        name.char_indices().skip(1).find_map(|(i, _)| {
            let (a, b) = name.split_at(i);
            let both = table::lookup(a).is_some() && table::lookup(b).is_some();
            both.then(|| format!("`{a}*{b}`"))
        })
    }

    /// The aliases in definition order.
    pub fn aliases(&self) -> &[Alias] {
        &self.aliases
    }
}

/// A place in the text of a unit, counted as people count.
fn place(pos: usize) -> String {
    match pos {
        0 => "the start".into(),
        n => format!("character {}", n + 1),
    }
}

/// Errors from parsing and combining units.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum UnitsError {
    /// An unknown unit or alias, e.g. `"Pas"`.
    #[error("unknown unit `{symbol}`")]
    UnknownSymbol {
        /// The symbol as written.
        symbol: String,
        /// Byte offset in the text.
        pos: usize,
    },
    /// A real exponent such as `"s^0.5"`; only integers are allowed (D-037:
    /// use `time_scale` for fractional problems).
    #[error("non-integer exponent; only integer exponents are allowed")]
    NonIntegerExponent {
        /// Byte offset in the text.
        pos: usize,
    },
    /// The text does not follow the grammar, e.g. `"m*/s"`.
    #[error("expected {expected} at {}", place(*pos))]
    Syntax {
        /// Byte offset in the text.
        pos: usize,
        /// What the parser expected there.
        expected: &'static str,
    },
    /// A dimension exponent outside `i8`, or an exact scale out of range.
    #[error("unit exponent or exact scale out of range")]
    Overflow,
    /// `time_scale` is not a time.
    #[error("time_scale must be a time, found {found}")]
    NotTime {
        /// The unit that was given.
        found: String,
    },
    /// A unit alias is not valid.
    #[error("unit alias `{name}`: {reason}")]
    AliasInvalid {
        /// The alias name.
        name: String,
        /// Why it was refused.
        reason: String,
    },
}

impl UnitsError {
    /// The catalog code of this error.
    pub fn code(&self) -> ErrorCode {
        match self {
            UnitsError::UnknownSymbol { .. } => codes::UNITS_UNKNOWN_SYMBOL,
            UnitsError::NonIntegerExponent { .. } => codes::UNITS_NON_INTEGER_EXPONENT,
            UnitsError::Syntax { .. } => codes::UNITS_SYNTAX,
            UnitsError::Overflow => codes::UNITS_OVERFLOW,
            UnitsError::NotTime { .. } => codes::UNITS_TIME_SCALE_NOT_TIME,
            UnitsError::AliasInvalid { .. } => codes::UNITS_ALIAS_INVALID,
        }
    }

    /// The category of this error, from the catalog.
    pub fn category(&self) -> fem_ids::Category {
        self.code()
            .category()
            .expect("every units code has a category")
    }
}

#[cfg(test)]
mod tests;

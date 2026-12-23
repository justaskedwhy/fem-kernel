//! C interface to fem-units (D-109): one implementation of the unit rules
//! for every SDK. The C++ SDK links the static library; Julia will load the
//! shared one. `include/fem_units.h` is generated from this file by
//! `cargo xtask gen`.
//!
//! Units are passed by value as [`fem_unit`]. Nothing is allocated for the
//! caller except an alias table, which has its own free function.

#![allow(unsafe_code)]
#![allow(non_camel_case_types)]

use std::ffi::c_char;

use fem_units::{Dim, Scale, Unit, UnitCheck, UnitTable, UnitsError};

/// The call worked.
pub const FEM_UNITS_OK: i32 = 0;
/// The call failed; `fem_units_error` says why.
pub const FEM_UNITS_FAILED: i32 = 1;
/// A null or invalid argument.
pub const FEM_UNITS_BAD_ARGUMENT: i32 = 2;

/// The two units are the same.
pub const FEM_UNITS_MATCH: i32 = 0;
/// Same dimension, different scale (Pa and kPa).
pub const FEM_UNITS_SCALE_MISMATCH: i32 = 1;
/// Different dimensions (Pa and m).
pub const FEM_UNITS_DIM_MISMATCH: i32 = 2;

/// A unit: exponents of the seven base dimensions (length, mass, time,
/// current, temperature, amount, luminosity) and the exact scale
/// 10^pow10 * pi^pi_pow * num / den. Two units are equal when every member is.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct fem_unit {
    /// Exponents of the base dimensions.
    pub dim: [i8; 7],
    /// Power of pi in the scale.
    pub pi_pow: i8,
    /// Power of ten in the scale.
    pub pow10: i16,
    /// Numerator, at least 1.
    pub num: u64,
    /// Denominator, at least 1.
    pub den: u64,
}

/// Why a call failed: a code of the error catalog and a message, both cut to
/// fit and ending in a zero byte.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct fem_units_error {
    /// For example `units.unknown_symbol`.
    pub code: [c_char; 64],
    /// For people.
    pub message: [c_char; 448],
}

/// The built-in units plus aliases from a problem file or manifest.
#[derive(Debug)]
pub struct fem_unit_table(UnitTable);

impl From<Unit> for fem_unit {
    fn from(u: Unit) -> fem_unit {
        fem_unit {
            dim: u.dim.0,
            pi_pow: u.scale.pi_pow,
            pow10: u.scale.pow10,
            num: u.scale.num,
            den: u.scale.den,
        }
    }
}

fn unit(u: fem_unit) -> Result<Unit, UnitsError> {
    Ok(Unit {
        dim: Dim(u.dim),
        scale: Scale::new(u.pow10, u.pi_pow, u.num, u.den)?,
    })
}

/// Copies as much of `text` as fits, on a character boundary, plus a zero.
fn put(text: &str, out: &mut [c_char]) {
    let mut n = text.len().min(out.len() - 1);
    while !text.is_char_boundary(n) {
        n -= 1;
    }
    for (o, b) in out.iter_mut().zip(text.as_bytes()[..n].iter().chain([&0])) {
        *o = *b as c_char;
    }
}

/// Writes the outcome to the caller's pointers.
///
/// # Safety
/// `out` is null or valid for a write, and so is `err`.
unsafe fn finish<T: Into<fem_unit>>(
    r: Result<T, UnitsError>,
    out: *mut fem_unit,
    err: *mut fem_units_error,
) -> i32 {
    match r {
        Ok(u) => {
            if out.is_null() {
                return FEM_UNITS_BAD_ARGUMENT;
            }
            // SAFETY: not null, and valid by the caller's promise.
            unsafe { out.write(u.into()) };
            FEM_UNITS_OK
        }
        Err(e) => {
            // SAFETY: as `finish` requires.
            unsafe { fail(&e, err) };
            FEM_UNITS_FAILED
        }
    }
}

/// # Safety
/// `err` is null or valid for a write.
unsafe fn fail(e: &UnitsError, err: *mut fem_units_error) {
    if err.is_null() {
        return;
    }
    let mut v = fem_units_error {
        code: [0; 64],
        message: [0; 448],
    };
    put(e.code().as_str(), &mut v.code);
    put(&e.to_string(), &mut v.message);
    // SAFETY: not null, and valid by the caller's promise.
    unsafe { err.write(v) };
}

/// # Safety
/// `p` is null or points to `len` readable bytes that stay unchanged while
/// the result is used.
unsafe fn text<'a>(p: *const c_char, len: usize) -> Option<&'a str> {
    if p.is_null() {
        return (len == 0).then_some("");
    }
    // SAFETY: not null; length and lifetime by the caller's promise.
    let b = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) };
    std::str::from_utf8(b).ok()
}

/// The dimensionless unit `1`.
#[unsafe(no_mangle)]
pub extern "C" fn fem_unit_one() -> fem_unit {
    Unit::ONE.into()
}

/// Reads a unit such as `kg*m^-1*s^-2`. `table` may be null: then only the
/// built-in units are known.
///
/// # Safety
/// `text` points to `len` bytes; `out` and `err` are valid for a write or
/// null; `table` is null or came from `fem_unit_table_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fem_unit_parse(
    table: *const fem_unit_table,
    text: *const c_char,
    len: usize,
    out: *mut fem_unit,
    err: *mut fem_units_error,
) -> i32 {
    // SAFETY: as this function requires.
    let Some(s) = (unsafe { self::text(text, len) }) else {
        return FEM_UNITS_BAD_ARGUMENT;
    };
    // SAFETY: null or a live table by the caller's promise.
    let table = unsafe { table.as_ref() }.map_or(UnitTable::builtin(), |t| &t.0);
    // SAFETY: as this function requires.
    unsafe { finish(table.parse(s), out, err) }
}

/// `a * b`.
///
/// # Safety
/// `out` and `err` are valid for a write or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fem_unit_mul(
    a: fem_unit,
    b: fem_unit,
    out: *mut fem_unit,
    err: *mut fem_units_error,
) -> i32 {
    let r = unit(a).and_then(|a| a.mul(unit(b)?));
    // SAFETY: as this function requires.
    unsafe { finish(r, out, err) }
}

/// `a / b`.
///
/// # Safety
/// `out` and `err` are valid for a write or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fem_unit_div(
    a: fem_unit,
    b: fem_unit,
    out: *mut fem_unit,
    err: *mut fem_units_error,
) -> i32 {
    let r = unit(a).and_then(|a| a.div(unit(b)?));
    // SAFETY: as this function requires.
    unsafe { finish(r, out, err) }
}

/// `a^n`; exponents are integers only (D-037).
///
/// # Safety
/// `out` and `err` are valid for a write or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fem_unit_pow(
    a: fem_unit,
    n: i8,
    out: *mut fem_unit,
    err: *mut fem_units_error,
) -> i32 {
    let r = unit(a).and_then(|a| a.powi(n));
    // SAFETY: as this function requires.
    unsafe { finish(r, out, err) }
}

/// Compares an expected unit with the one that arrived: `FEM_UNITS_MATCH`,
/// `FEM_UNITS_SCALE_MISMATCH` or `FEM_UNITS_DIM_MISMATCH`.
#[unsafe(no_mangle)]
pub extern "C" fn fem_unit_check(expected: fem_unit, found: fem_unit) -> i32 {
    match (unit(expected), unit(found)) {
        (Ok(e), Ok(f)) => match fem_units::check(e, f) {
            UnitCheck::Match => FEM_UNITS_MATCH,
            UnitCheck::ScaleMismatch { .. } => FEM_UNITS_SCALE_MISMATCH,
            UnitCheck::DimMismatch { .. } => FEM_UNITS_DIM_MISMATCH,
        },
        _ => FEM_UNITS_DIM_MISMATCH,
    }
}

/// # Safety
/// `buf` is valid for `cap` bytes, or null with `cap` 0.
unsafe fn give(s: &str, buf: *mut c_char, cap: usize) -> usize {
    if !buf.is_null() && cap > 0 {
        // SAFETY: not null and `cap` long by the caller's promise.
        put(s, unsafe { std::slice::from_raw_parts_mut(buf, cap) });
    }
    s.len()
}

/// Writes the unit's canonical text and a zero byte into `buf`, cut to
/// `cap` bytes, and returns the length of the whole text without the zero.
///
/// # Safety
/// `buf` is valid for `cap` bytes, or null with `cap` 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fem_unit_text(u: fem_unit, buf: *mut c_char, cap: usize) -> usize {
    let s = unit(u).map_or_else(|_| "?".to_string(), Unit::canonical);
    // SAFETY: as this function requires.
    unsafe { give(&s, buf, cap) }
}

/// What to tell people about a mismatch, with the exact factor between the
/// units when only the scale differs; empty for a match. Written like
/// `fem_unit_text`.
///
/// # Safety
/// `buf` is valid for `cap` bytes, or null with `cap` 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fem_unit_hint(
    expected: fem_unit,
    found: fem_unit,
    buf: *mut c_char,
    cap: usize,
) -> usize {
    let s = match (unit(expected), unit(found)) {
        (Ok(e), Ok(f)) => fem_units::check(e, f).hint().unwrap_or_default(),
        _ => "not a valid unit".into(),
    };
    // SAFETY: as this function requires.
    unsafe { give(&s, buf, cap) }
}

/// The built-in units plus `n` aliases, `names[i] = definitions[i]` (texts
/// ending in a zero byte), checked in order. Free it with
/// `fem_unit_table_free`.
///
/// # Safety
/// `names` and `definitions` point to `n` zero-terminated texts each; `out`
/// and `err` are valid for a write or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fem_unit_table_new(
    names: *const *const c_char,
    definitions: *const *const c_char,
    n: usize,
    out: *mut *mut fem_unit_table,
    err: *mut fem_units_error,
) -> i32 {
    if out.is_null() || (n > 0 && (names.is_null() || definitions.is_null())) {
        return FEM_UNITS_BAD_ARGUMENT;
    }
    let mut defs = Vec::with_capacity(n);
    for i in 0..n {
        // SAFETY: `i < n`, and both arrays hold `n` pointers.
        let (a, d) = unsafe { (*names.add(i), *definitions.add(i)) };
        if a.is_null() || d.is_null() {
            return FEM_UNITS_BAD_ARGUMENT;
        }
        // SAFETY: zero-terminated by the caller's promise.
        let (a, d) = unsafe { (std::ffi::CStr::from_ptr(a), std::ffi::CStr::from_ptr(d)) };
        let (Ok(a), Ok(d)) = (a.to_str(), d.to_str()) else {
            return FEM_UNITS_BAD_ARGUMENT;
        };
        defs.push((a.to_string(), d.to_string()));
    }
    match UnitTable::builtin().with_aliases(&defs) {
        Ok(t) => {
            // SAFETY: `out` is not null and valid for a write.
            unsafe { out.write(Box::into_raw(Box::new(fem_unit_table(t)))) };
            FEM_UNITS_OK
        }
        Err(e) => {
            // SAFETY: as this function requires.
            unsafe { fail(&e, err) };
            FEM_UNITS_FAILED
        }
    }
}

/// Frees a table; null is fine.
///
/// # Safety
/// `table` is null, or came from `fem_unit_table_new` and is not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fem_unit_table_free(table: *mut fem_unit_table) {
    if !table.is_null() {
        // SAFETY: made by Box::into_raw and freed once, by the promise.
        drop(unsafe { Box::from_raw(table) });
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::*;

    fn parse(t: *const fem_unit_table, s: &str) -> Result<fem_unit, (String, String)> {
        let mut u = fem_unit_one();
        let mut e = fem_units_error {
            code: [1; 64],
            message: [1; 448],
        };
        // SAFETY: every pointer comes from a live value of this function.
        match unsafe { fem_unit_parse(t, s.as_ptr().cast(), s.len(), &mut u, &mut e) } {
            FEM_UNITS_OK => Ok(u),
            // SAFETY: `fail` ends both texts with a zero.
            _ => Err(unsafe {
                (
                    CStr::from_ptr(e.code.as_ptr()).to_str().unwrap().into(),
                    CStr::from_ptr(e.message.as_ptr()).to_str().unwrap().into(),
                )
            }),
        }
    }

    fn text(u: fem_unit, cap: usize) -> (usize, String) {
        let mut b = vec![1 as c_char; cap];
        // SAFETY: `b` is `cap` long.
        let n = unsafe { fem_unit_text(u, b.as_mut_ptr(), cap) };
        // SAFETY: fem_unit_text ends the text with a zero.
        let s = unsafe { CStr::from_ptr(b.as_ptr()) };
        (n, s.to_str().unwrap().into())
    }

    #[test]
    fn units_go_through_c_and_back() {
        let null = std::ptr::null();
        let pa = parse(null, "Pa").unwrap();
        assert_eq!(pa, parse(null, "N/m^2").unwrap());
        assert_eq!(text(pa, 64), (12, "kg*m^-1*s^-2".into()));
        assert_eq!(text(pa, 5).1, "kg*m");
        let kpa = parse(null, "kPa").unwrap();
        assert_eq!(fem_unit_check(pa, pa), FEM_UNITS_MATCH);
        assert_eq!(fem_unit_check(pa, kpa), FEM_UNITS_SCALE_MISMATCH);
        assert_eq!(
            fem_unit_check(pa, parse(null, "m").unwrap()),
            FEM_UNITS_DIM_MISMATCH
        );
        let mut sq = fem_unit_one();
        // SAFETY: `sq` is live; a null error pointer is allowed.
        let st =
            unsafe { fem_unit_pow(parse(null, "m").unwrap(), 2, &mut sq, std::ptr::null_mut()) };
        assert_eq!((st, sq), (FEM_UNITS_OK, parse(null, "m^2").unwrap()));
    }

    #[test]
    fn errors_carry_the_catalog_code() {
        let (code, msg) = parse(std::ptr::null(), "Pas").unwrap_err();
        assert_eq!(code, "units.unknown_symbol");
        assert!(msg.contains("Pas"), "{msg}");
        let long = "x".repeat(1000);
        let (code, msg) = parse(std::ptr::null(), &long).unwrap_err();
        assert_eq!(code, "units.unknown_symbol");
        assert_eq!(msg.len(), 447);
    }

    #[test]
    fn aliases_live_in_a_table() {
        let (n, d) = (c"psi", c"lbf/in^2");
        let mut t = std::ptr::null_mut();
        // SAFETY: one name, one definition, all pointers live.
        let st = unsafe {
            fem_unit_table_new(&n.as_ptr(), &d.as_ptr(), 1, &mut t, std::ptr::null_mut())
        };
        assert_eq!(st, FEM_UNITS_OK);
        assert_eq!(parse(t, "psi"), parse(std::ptr::null(), "lbf/in^2"));
        assert!(parse(std::ptr::null(), "psi").is_err());
        // SAFETY: made above, freed once.
        unsafe { fem_unit_table_free(t) };
    }
}

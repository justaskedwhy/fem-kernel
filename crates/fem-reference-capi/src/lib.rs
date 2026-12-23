//! The reference evaluator behind a C interface (D-030): the tests of a
//! formulation module compare its element matrices with what the kernel
//! itself computes from the weak form. Only tests use it; it is no part of
//! a module.
//!
//! The request is JSON: the form and its symbols, all dimensionless, and one
//! batch as in [`fem_form::CellBatch`]. The reply is the list of values.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char};
use std::panic::catch_unwind;

use fem_form::{
    BasisView, CellBatch, CoefView, GeomView, LocalKernel, LocalOut, OutKind, RefKernel, Symbols,
    parse_form,
};
use fem_units::Unit;
use serde::Deserialize;

/// A coefficient at the quadrature points.
#[derive(Debug, Deserialize)]
struct Coefficient {
    name: String,
    components: usize,
    /// `[cell][qp][component]`
    values: Vec<f64>,
    /// `[cell][qp][component][gdim]`
    grads: Vec<f64>,
}

/// One form on one batch.
#[derive(Debug, Deserialize)]
struct Request {
    /// The weak form with trial function `u` and test function `v`.
    form: String,
    /// `matrix` or `vector`.
    out: String,
    dim: usize,
    gdim: usize,
    n_cells: usize,
    n_qp: usize,
    /// Basis functions, and components of `u`.
    ndofs: usize,
    block: usize,
    weights: Vec<f64>,
    /// `[qp][dof]`
    values: Vec<f64>,
    /// `[qp][dof][dim]`
    derivs: Vec<f64>,
    x: Vec<f64>,
    detj: Vec<f64>,
    jinv: Vec<f64>,
    #[serde(default)]
    coefficients: Vec<Coefficient>,
    #[serde(default)]
    time: f64,
}

fn small(n: usize, what: &str) -> Result<u8, String> {
    match n {
        1..=3 => Ok(n as u8),
        _ => Err(format!("{what} = {n} must be 1, 2 or 3")),
    }
}

fn eval(text: &str) -> Result<Vec<f64>, String> {
    let r: Request = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let points = r.n_cells * r.n_qp;
    for (name, found, want) in [
        ("weights", r.weights.len(), r.n_qp),
        ("values", r.values.len(), r.n_qp * r.ndofs),
        ("derivs", r.derivs.len(), r.n_qp * r.ndofs * r.dim),
        ("x", r.x.len(), points * r.gdim),
        ("detj", r.detj.len(), points),
        ("jinv", r.jinv.len(), points * r.dim * r.gdim),
    ] {
        if found != want {
            return Err(format!("{name} has {found} values, needs {want}"));
        }
    }
    let mut s = Symbols::new(small(r.dim, "dim")?, small(r.gdim, "gdim")?);
    s.length_unit = Unit::ONE;
    s.time_unit = Unit::ONE;
    s.trial("u", r.block, Unit::ONE).test("v", "u");
    for c in &r.coefficients {
        let n = points * c.components;
        if c.values.len() != n || c.grads.len() != n * r.gdim {
            return Err(format!("coefficient {} has the wrong size", c.name));
        }
        s.coefficient(&c.name, c.components, Unit::ONE);
    }
    let form = parse_form(&r.form, &s).map_err(|e| e.to_string())?;
    let out = match r.out.as_str() {
        "matrix" => OutKind::Matrix,
        "vector" => OutKind::Vector,
        other => return Err(format!("out = {other} must be matrix or vector")),
    };
    let terms: Vec<usize> = (0..form.terms.len()).collect();
    let k = RefKernel::new(&form, &terms, out).map_err(|e| e.to_string())?;

    let basis: Vec<BasisView<'_>> = k
        .needs()
        .fields
        .iter()
        .map(|_| BasisView {
            ndofs: r.ndofs,
            block: r.block,
            dim: r.dim,
            values: &r.values,
            derivs: &r.derivs,
        })
        .collect();
    let coeffs = k
        .needs()
        .coefficients
        .iter()
        .map(|need| {
            r.coefficients
                .iter()
                .find(|c| c.name == need.name)
                .map(|c| CoefView {
                    values: &c.values,
                    grads: &c.grads,
                })
                .ok_or_else(|| format!("the form needs values of {}", need.name))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let batch = CellBatch {
        n_cells: r.n_cells,
        n_qp: r.n_qp,
        qweights: &r.weights,
        basis: &basis,
        geom: GeomView {
            dim: r.dim,
            gdim: r.gdim,
            x: &r.x,
            detj: &r.detj,
            jinv: &r.jinv,
            normal: &[],
            h: &[],
        },
        coeffs: &coeffs,
        time: r.time,
        minus: None,
        qp_state: None,
    };
    let mut v = vec![0.0; k.needs().out_len(&batch).map_err(|e| e.to_string())?];
    let o = match out {
        OutKind::Matrix => LocalOut::Matrix(&mut v),
        _ => LocalOut::Vector(&mut v),
    };
    k.eval(&batch, o).map_err(|e| e.to_string())?;
    Ok(v)
}

/// Evaluates one request; see `include/fem_reference.h`.
///
/// # Safety
/// `request` is a zero-terminated text and `reply` a place for a pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fem_reference_eval(
    request: *const c_char,
    reply: *mut *mut c_char,
) -> i32 {
    if request.is_null() || reply.is_null() {
        return 2;
    }
    // SAFETY: see the function's contract.
    let text = unsafe { CStr::from_ptr(request) }.to_string_lossy();
    let result = catch_unwind(|| eval(&text))
        .unwrap_or_else(|_| Err("the reference evaluator panicked".into()));
    let (rc, out) = match result {
        Ok(v) => (0, serde_json::to_string(&v).unwrap_or_default()),
        Err(e) => (1, e.replace('\0', "")),
    };
    let out = CString::new(out).unwrap_or_default().into_raw();
    // SAFETY: see the function's contract.
    unsafe { reply.write(out) };
    rc
}

/// Frees a reply.
///
/// # Safety
/// `reply` came from [`fem_reference_eval`] and is freed once, or is null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fem_reference_free(reply: *mut c_char) {
    if !reply.is_null() {
        // SAFETY: see the function's contract.
        drop(unsafe { CString::from_raw(reply) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRIANGLE: &str = r#"{"form": "k*inner(grad(u), grad(v))*dx", "out": "matrix",
        "dim": 2, "gdim": 2, "n_cells": 1, "n_qp": 1, "ndofs": 3, "block": 1,
        "weights": [0.5], "values": [0.333, 0.333, 0.334],
        "derivs": [-1.0, -1.0, 1.0, 0.0, 0.0, 1.0],
        "x": [0.333, 0.333], "detj": [1.0], "jinv": [1.0, 0.0, 0.0, 1.0],
        "coefficients": [{"name": "k", "components": 1, "values": [2.0], "grads": [0.0, 0.0]}]}"#;

    #[test]
    fn stiffness_of_the_reference_triangle() {
        let want = [2.0, -1.0, -1.0, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0];
        assert_eq!(eval(TRIANGLE).unwrap(), want);
    }

    #[test]
    fn mistakes_come_back_as_text() {
        assert!(eval("{}").unwrap_err().contains("form"));
        let short = TRIANGLE.replace("\"detj\": [1.0]", "\"detj\": []");
        assert_eq!(eval(&short).unwrap_err(), "detj has 0 values, needs 1");
        assert!(
            eval(&TRIANGLE.replace("k*", "q*"))
                .unwrap_err()
                .contains('q')
        );
    }

    #[test]
    fn through_the_c_interface() {
        let request = CString::new(TRIANGLE).unwrap();
        let mut reply = std::ptr::null_mut();
        // SAFETY: both pointers are valid, and the reply is freed once.
        unsafe {
            assert_eq!(fem_reference_eval(request.as_ptr(), &mut reply), 0);
            let text = CStr::from_ptr(reply).to_str().unwrap().to_string();
            fem_reference_free(reply);
            assert!(text.starts_with("[2.0,-1.0"));
            assert_eq!(fem_reference_eval(std::ptr::null(), &mut reply), 2);
        }
    }
}

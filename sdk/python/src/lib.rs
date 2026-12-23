//! `fem_sdk._units`: the kernel's own unit rules for Python (D-109). The
//! public side is `fem_sdk.units`.

use std::hash::{DefaultHasher, Hash, Hasher};

use fem_units::{Unit, UnitTable, UnitsError};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pyo3::create_exception!(_units, UnitsFailure, PyValueError, "(code, message)");

fn fail(e: UnitsError) -> PyErr {
    UnitsFailure::new_err((e.code().as_str().to_string(), e.to_string()))
}

/// A unit: dimension and exact scale. Equal units compare equal however
/// they are written.
#[pyclass(name = "Unit", module = "fem_sdk._units", frozen)]
#[derive(Clone, Copy, Debug)]
struct PyUnit(Unit);

#[pymethods]
impl PyUnit {
    #[new]
    fn new(text: &str) -> PyResult<PyUnit> {
        Unit::parse(text).map(PyUnit).map_err(fail)
    }

    /// Exponents of length, mass, time, current, temperature, amount and
    /// luminosity.
    #[getter]
    fn dim(&self) -> Vec<i64> {
        self.0.dim.0.iter().map(|d| i64::from(*d)).collect()
    }

    /// The scale against the SI unit, rounded to a float.
    #[getter]
    fn scale(&self) -> f64 {
        self.0.scale.to_f64()
    }

    #[getter]
    fn dimensionless(&self) -> bool {
        self.0.is_dimensionless()
    }

    fn __mul__(&self, rhs: &PyUnit) -> PyResult<PyUnit> {
        self.0.mul(rhs.0).map(PyUnit).map_err(fail)
    }

    fn __truediv__(&self, rhs: &PyUnit) -> PyResult<PyUnit> {
        self.0.div(rhs.0).map(PyUnit).map_err(fail)
    }

    fn __pow__(&self, n: i8, _modulo: Option<i64>) -> PyResult<PyUnit> {
        self.0.powi(n).map(PyUnit).map_err(fail)
    }

    fn __eq__(&self, rhs: &PyUnit) -> bool {
        self.0 == rhs.0
    }

    fn __hash__(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.0.hash(&mut h);
        h.finish()
    }

    fn __str__(&self) -> String {
        self.0.canonical()
    }

    fn __repr__(&self) -> String {
        format!("Unit({:?})", self.0.canonical())
    }
}

/// The built-in units plus aliases, checked in order.
#[pyclass(name = "UnitTable", module = "fem_sdk._units", frozen)]
#[derive(Debug)]
struct PyUnitTable(UnitTable);

#[pymethods]
impl PyUnitTable {
    #[new]
    #[pyo3(signature = (aliases = vec![]))]
    fn new(aliases: Vec<(String, String)>) -> PyResult<PyUnitTable> {
        UnitTable::builtin()
            .with_aliases(&aliases)
            .map(PyUnitTable)
            .map_err(fail)
    }

    fn parse(&self, text: &str) -> PyResult<PyUnit> {
        self.0.parse(text).map(PyUnit).map_err(fail)
    }
}

/// Why two units do not match, or None when they do.
#[pyfunction]
fn mismatch(expected: &PyUnit, found: &PyUnit) -> Option<String> {
    fem_units::check(expected.0, found.0).hint()
}

#[pymodule]
fn _units(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyUnit>()?;
    m.add_class::<PyUnitTable>()?;
    m.add("UnitsFailure", m.py().get_type::<UnitsFailure>())?;
    m.add_function(wrap_pyfunction!(mismatch, m)?)?;
    Ok(())
}

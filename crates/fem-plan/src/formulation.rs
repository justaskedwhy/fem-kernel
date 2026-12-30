//! A formulation module in the place of the weak form (D-134). The module
//! computes the element matrices and vectors; the kernel assembles them,
//! applies the constraints, and runs Newton and the time steps.
//!
//! What the kernel derives from a weak form (which fields and coefficients
//! an integral reads, what is linear, which time derivatives there are) it
//! derives here from a form with the same structure and no other meaning.
//! That form is never evaluated.

use fem_form::{FormError, Shape, Symbols, WeakForm, parse_form};
use fem_host::ModuleRecord;
use fem_schema::generated::manifest::{DriverTier, StorageKind};
use fem_units::Unit;
use serde_json::Value as Json;

use crate::lower::{Coeffs, Fields, Tables};

/// What the module gives, from its manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct ModuleForm {
    /// Id and version.
    pub label: String,
    /// The terms of the equation it has, see [`TERMS`].
    pub terms: Vec<String>,
    /// It integrates over boundary facets.
    pub facets: bool,
    /// And over the facets between cells.
    pub interior: bool,
    /// It applies its matrices itself (operation `action`).
    pub action: bool,
    /// It assembles the global matrices and vectors itself (operation
    /// `assemble`), in place of the integrals over blocks of cells.
    pub whole: bool,
    /// Its matrices are symmetric.
    pub symmetric: bool,
    /// Cells in one call.
    pub block: usize,
    /// The qp_state fields of its `[[storage]]`, which it writes (D-041).
    pub writes: Vec<String>,
}

/// The names in the capability `terms`: the matrices of the second and first
/// time derivative, the matrix of what is linear in the unknowns, and the
/// rest, as residual and tangent. Their sum is 0.
pub const TERMS: [&str; 4] = ["dt2", "dt", "linear", "rest"];

/// Cells in one call when the module does not say (O-1). A call of a process
/// has a cost of its own, so it gets many; the calls of a library run side
/// by side (D-111), and that takes many blocks.
const BLOCK: u64 = 65_536;
/// The same for a library.
const LIBRARY_BLOCK: u64 = 256;

/// Names no problem file uses, for constants that only fill the form.
const VALUE: &str = "_fem_value_";
const GRAD: &str = "_fem_grad_";

impl ModuleForm {
    /// Reads the capabilities.
    pub fn new(m: &ModuleRecord) -> Result<ModuleForm, String> {
        let list = |k: &str| -> Vec<String> {
            let l = m.capability(k).and_then(Json::as_array);
            let l = l.into_iter().flatten().filter_map(Json::as_str);
            l.map(str::to_string).collect()
        };
        let on = |k: &str| m.capability(k).and_then(Json::as_bool);
        let mut terms = list("terms");
        if terms.is_empty() {
            terms.push("rest".into());
        }
        if let Some(t) = terms.iter().find(|t| !TERMS.contains(&t.as_str())) {
            let known = TERMS.join(", ");
            return Err(format!("{t} is not a term of an equation; use {known}"));
        }
        let timed = terms.iter().any(|t| t.starts_with("dt"));
        if !timed && terms.iter().any(|t| t == "linear") {
            return Err("the term linear is for equations with dt or dt2; without them everything is in rest".into());
        }
        let cells = m.capability("max_cells").and_then(Json::as_u64);
        let cells = cells.filter(|n| *n > 0).unwrap_or_else(|| {
            let library = m.drivers().iter().any(|d| d.tier == DriverTier::T2);
            if library { LIBRARY_BLOCK } else { BLOCK }
        });
        let facets = on("facets") == Some(true);
        let whole = on("assembles_global") == Some(true);
        if whole && !m.manifest.storage.is_empty() {
            return Err("a module that assembles the global system itself (capability assembles_global) keeps its own state; [[storage]] is for values the kernel hands to `local`".into());
        }
        Ok(ModuleForm {
            label: m.label(),
            terms,
            facets,
            interior: facets && list("needs").iter().any(|n| n == "interior_facets"),
            action: on("action") == Some(true),
            whole,
            symmetric: on("symmetric") == Some(true),
            block: match on("multi_block") {
                Some(false) => cells.min(256),
                _ => cells,
            } as usize,
            writes: {
                let own = m.manifest.storage.iter();
                let own = own.filter(|s| s.kind == StorageKind::QpState);
                own.map(|s| s.name.clone()).collect()
            },
        })
    }

    /// Whether the kernel can ask it for new values at the quadrature
    /// points: they come with the term that gets the solution. Without a
    /// time derivative that is all of the equation.
    pub fn is_asked(&self) -> bool {
        self.terms.iter().any(|t| t == "rest")
    }

    /// The form with the structure of the module's equation.
    pub(crate) fn form(
        &self,
        fields: &Fields,
        coeffs: &Coeffs,
        tables: &Tables,
        (dim, gdim): (u8, u8),
    ) -> Result<WeakForm, FormError> {
        let mut sym = Symbols::new(dim, gdim);
        sym.length_unit = Unit::ONE;
        sym.dimensionless_time();
        let square = |n: &str| format!("inner({n}, {n})");
        // What every term reads, and what it may only read besides time
        // derivatives: v1 has coefficients constant in time there (D-031).
        let (mut all, mut fixed) = (vec!["1".to_string()], vec!["1".to_string()]);
        for (n, (shape, v)) in coeffs {
            sym.coefficient_shape(n, *shape, Unit::ONE);
            all.push(square(n));
            if !v.iter().any(|v| v.depends_on_t()) {
                fixed.push(square(n));
            }
        }
        for (n, f) in tables {
            sym.coefficient_shape(n, fields.table_shape(f), Unit::ONE);
            all.push(square(n));
            fixed.push(square(n));
        }
        let mut state = Vec::new();
        let (mut value, mut whole) = (Vec::new(), Vec::new());
        for f in &fields.unknowns {
            let n = &f.name;
            sym.trial(n, f.ncomp, Unit::ONE);
            let v = format!("v_{n}");
            sym.test(&v, n);
            sym.coefficient(&format!("{VALUE}{n}"), f.ncomp, Unit::ONE);
            let grad = match f.ncomp {
                1 => Shape::Vector(gdim.into()),
                c => Shape::Matrix(c as u32, gdim.into()),
            };
            sym.coefficient_shape(&format!("{GRAD}{n}"), grad, Unit::ONE);
            state.push(square(n));
            state.push(square(&format!("grad({n})")));
            let with = |x: &str| format!("inner({x}, {VALUE}{n})");
            let grad = |x: &str| format!("inner(grad({x}), {GRAD}{n})");
            value.push((with("#"), n.clone()));
            whole.push((format!("{} + {}", with("#"), grad("#")), n.clone()));
        }
        // On facets there are no values at quadrature points of cells.
        let facet = all.join(" + ");
        for p in &fields.points {
            sym.known(&p.name, Shape::of_components(p.ncomp), Unit::ONE);
            all.push(square(&p.name));
        }
        let (all, fixed, state) = (all.join(" + "), fixed.join(" + "), state.join(" + "));
        let sum = |of: &[(String, String)], wrap: &dyn Fn(&str) -> String| -> String {
            let l = of.iter().map(|(t, n)| t.replace('#', &wrap(n)));
            l.collect::<Vec<_>>().join(" + ")
        };
        let trial = sum(&whole, &|n| n.to_string());
        let mut out = Vec::new();
        for (test, n) in &whole {
            let test = test.replace('#', &format!("v_{n}"));
            for t in &self.terms {
                let on = |c: &str, m: &str| match t.as_str() {
                    // Squared, so that the tangent reads all of it too.
                    "rest" => format!("({c} + {state})^2*({test})*{m}"),
                    _ => format!("({fixed})*({trial})*({test})*{m}"),
                };
                if let "dt" | "dt2" = t.as_str() {
                    let rate = sum(&value, &|n| format!("{t}({n})"));
                    out.push(format!("({fixed})*({rate})*({test})*dx"));
                    continue;
                }
                out.push(on(&all, "dx"));
                if self.facets {
                    out.push(on(&facet, "ds"));
                }
                if self.interior {
                    let c = on(&facet, "dS");
                    out.push(format!("avg({})*dS", c.trim_end_matches("*dS")));
                }
            }
        }
        parse_form(&out.join(" + "), &sym)
    }

    /// Values for the constants of [`ModuleForm::form`], which the module
    /// does not get.
    pub fn fillers(fields: &[crate::lower::FieldDef], gdim: usize) -> Vec<(String, Vec<f64>)> {
        let of = |f: &crate::lower::FieldDef| {
            [
                (format!("{VALUE}{}", f.name), vec![1.0; f.ncomp]),
                (format!("{GRAD}{}", f.name), vec![1.0; f.ncomp * gdim]),
            ]
        };
        fields.iter().flat_map(of).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The threads call copies of a library side by side, one block each: all
    /// cells in one block would leave nothing to share.
    #[test]
    fn a_library_gets_small_blocks_and_a_process_large_ones() {
        let block = |entry: &str, capabilities: &str| {
            let dir = tempfile::tempdir().unwrap();
            let text = format!(
                r#"manifest_version = 1
[module]
id = "test.form"
version = "0.1.0"
type = "formulation"
license = "Apache-2.0"
language = "cpp"
[interface]
implements = ["formulation/1"]
[[entry.driver]]
{entry}
[capabilities]
{capabilities}
"#
            );
            std::fs::write(dir.path().join("fem-module.toml"), text).unwrap();
            let rec =
                fem_host::registry::load_module(dir.path(), fem_host::registry::Origin::Project);
            ModuleForm::new(&rec.unwrap()).unwrap().block
        };
        let library = "tier = \"T2\"\nlibrary = \"libform.so\"";
        let process = "tier = \"T1\"\ncommand = [\"./form\"]";
        assert_eq!(block(library, ""), 256);
        assert_eq!(block(process, ""), 65_536);
        for entry in [library, process] {
            assert_eq!(block(entry, "max_cells = 1000"), 1000);
        }
    }
}

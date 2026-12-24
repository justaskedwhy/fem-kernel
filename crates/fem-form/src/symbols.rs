//! What names mean in a weak form: fields, test functions, coefficients,
//! known values, defines, macros and module operators. fem-plan fills this
//! from the problem file and the module manifests.

use std::collections::BTreeMap;

use fem_units::Unit;

use crate::error::{FormError, Result, Span};
use crate::parse::{Ast, AstKind, parse_expr};
use crate::shape::Shape;

/// Shape and unit of a named value.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldInfo {
    /// Shape at one point.
    pub shape: Shape,
    /// Unit (D-015).
    pub unit: Unit,
}

/// A macro: `laplace(u) := div(grad(u))` (D-032). Expanded before any check.
#[derive(Clone, Debug, PartialEq)]
pub struct Macro {
    /// Its name.
    pub name: String,
    /// Parameter names.
    pub params: Vec<String>,
    /// The body.
    pub body: Ast,
    /// The body text (for messages).
    pub text: String,
}

/// The signature of an opaque module operator `ext.<module>.<op>` (D-032).
#[derive(Clone, Debug, PartialEq)]
pub struct OpSig {
    /// Full name, `ext.<module id>.<op>`.
    pub name: String,
    /// Shape and unit of each argument.
    pub args: Vec<FieldInfo>,
    /// Shape and unit of the result.
    pub result: FieldInfo,
    /// True when the operator is linear in its arguments (all of them jointly).
    pub linear: bool,
    /// The derivative operator, if the module offers one: called as
    /// `deriv(args..., d_arg)` for the one argument that depends on the
    /// unknown (D-086).
    pub derivative: Option<String>,
    /// The manifest allows a finite-difference derivative when no
    /// `derivative` is given (D-086, L-37). Without either, a Jacobian
    /// that needs one fails with form.no_derivative.
    pub allow_fd: bool,
    /// Who it is: `<module id>:<op>` (D-139).
    pub id: String,
    /// `space` or `time`, then labels for people: `time.memory.tempered`
    /// (D-139). The kernel reads the first part only.
    pub class: String,
}

impl OpSig {
    /// The name without its module: what a weak form may write.
    pub fn short(&self) -> &str {
        self.id.rsplit(':').next().unwrap_or(&self.id)
    }

    /// True for an operator on the history of a field, not on its values at
    /// a point.
    pub fn in_time(&self) -> bool {
        self.class.split('.').next() == Some("time")
    }
}

/// An argument of a time operator after the field.
#[derive(Clone, Debug, PartialEq)]
pub enum TimeArg {
    /// A number.
    Number(f64),
    /// A constant scalar coefficient.
    Coefficient(String),
}

/// One use of a time operator (class `time`, D-139). Its value at time t is
/// `memory + weight * u(t)`: the memory comes from the states before t, the
/// weight from the time steps. Both are known values of the form.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeUse {
    /// The operator, `ext.<module id>.<op>`.
    pub op: String,
    /// The unknown it acts on.
    pub field: String,
    /// The arguments after the field.
    pub args: Vec<TimeArg>,
    /// Name of the known field with the memory.
    pub memory: String,
    /// Name of the known number with the weight.
    pub weight: String,
    /// Shape and unit of the memory.
    pub value: FieldInfo,
    /// Unit of the weight.
    pub weight_unit: Unit,
}

/// Every name a weak form may use.
#[derive(Clone, Debug)]
pub struct Symbols {
    /// Reference (cell) dimension.
    pub dim: u8,
    /// Space dimension.
    pub gdim: u8,
    /// Unit of length (`m`, or `1` for nondimensional problems).
    pub length_unit: Unit,
    /// Unit of time (`s`, or `1` when a `time_scale` is set, D-037).
    pub time_unit: Unit,
    /// Trial fields (unknowns), in order.
    pub trial: Vec<(String, FieldInfo)>,
    /// Test functions and the field each belongs to, in order.
    pub tests: Vec<(String, String)>,
    /// Coefficients.
    pub coefficients: BTreeMap<String, FieldInfo>,
    /// Known values: previous steps, aux fields, qp_state (D-041).
    pub knowns: BTreeMap<String, FieldInfo>,
    /// `name = expression`, evaluated in order (D-031).
    pub defines: Vec<String>,
    /// Macros by name.
    pub macros: BTreeMap<String, Macro>,
    /// Module operators by full name.
    pub ops: BTreeMap<String, OpSig>,
    /// `[operators]`: other names for operators (D-137, D-139). The value is
    /// the full name of a module operator or the name of a built-in one.
    pub aliases: BTreeMap<String, String>,
}

impl Symbols {
    /// Empty symbols for cells of dimension `dim` in space of dimension `gdim`,
    /// with SI length (m) and time (s).
    pub fn new(dim: u8, gdim: u8) -> Symbols {
        Symbols {
            dim,
            gdim,
            length_unit: Unit::parse("m").expect("m is a unit"),
            time_unit: Unit::parse("s").expect("s is a unit"),
            trial: Vec::new(),
            tests: Vec::new(),
            coefficients: BTreeMap::new(),
            knowns: BTreeMap::new(),
            defines: Vec::new(),
            macros: BTreeMap::new(),
            ops: BTreeMap::new(),
            aliases: BTreeMap::new(),
        }
    }

    /// Time is dimensionless (a `time_scale` is set, D-037).
    pub fn dimensionless_time(&mut self) -> &mut Self {
        self.time_unit = Unit::ONE;
        self
    }

    /// The same symbols, all of them dimensionless: a form with them passes
    /// every unit check. For `[units] check = "warn"` and `"off"` (D-015).
    pub fn without_units(&self) -> Symbols {
        let mut s = self.clone();
        (s.length_unit, s.time_unit) = (Unit::ONE, Unit::ONE);
        let fields = s.trial.iter_mut().map(|(_, f)| f);
        let ops = s.ops.values_mut();
        let ops = ops.flat_map(|o| o.args.iter_mut().chain([&mut o.result]));
        for f in fields
            .chain(s.coefficients.values_mut())
            .chain(s.knowns.values_mut())
            .chain(ops)
        {
            f.unit = Unit::ONE;
        }
        s
    }

    /// Adds a trial field with `ncomp` components (1 = scalar).
    pub fn trial(&mut self, name: &str, ncomp: usize, unit: Unit) -> &mut Self {
        self.trial.push((
            name.into(),
            FieldInfo {
                shape: Shape::of_components(ncomp),
                unit,
            },
        ));
        self
    }

    /// Adds a test function for `field`.
    pub fn test(&mut self, name: &str, field: &str) -> &mut Self {
        self.tests.push((name.into(), field.into()));
        self
    }

    /// Adds a coefficient with `ncomp` components.
    pub fn coefficient(&mut self, name: &str, ncomp: usize, unit: Unit) -> &mut Self {
        self.coefficient_shape(name, Shape::of_components(ncomp), unit)
    }

    /// Adds a coefficient of any shape (e.g. a matrix).
    pub fn coefficient_shape(&mut self, name: &str, shape: Shape, unit: Unit) -> &mut Self {
        self.coefficients
            .insert(name.into(), FieldInfo { shape, unit });
        self
    }

    /// Adds a known value (previous step, aux field, qp_state).
    pub fn known(&mut self, name: &str, shape: Shape, unit: Unit) -> &mut Self {
        self.knowns.insert(name.into(), FieldInfo { shape, unit });
        self
    }

    /// Adds `name = expression`.
    pub fn define(&mut self, text: &str) -> &mut Self {
        self.defines.push(text.into());
        self
    }

    /// Adds a macro `name(a, b) := body`.
    pub fn macro_def(&mut self, text: &str) -> Result<&mut Self> {
        let bad = || {
            FormError::Parse(
                Span::new(0, text.len()).render(text, "a macro must read 'name(params) := body'"),
            )
        };
        let at = text.find(":=").ok_or_else(bad)?;
        let head = parse_expr(&text[..at])?;
        let AstKind::Call { name, args, .. } = head.kind else {
            return Err(bad());
        };
        let mut params = Vec::new();
        for a in args {
            match a.kind {
                AstKind::Name(n) => params.push(n),
                _ => return Err(bad()),
            }
        }
        let body_text = text[at + 2..].to_string();
        let body = parse_expr(&body_text)?;
        self.macros.insert(
            name.clone(),
            Macro {
                name,
                params,
                body,
                text: body_text,
            },
        );
        Ok(self)
    }

    /// Adds a module operator signature.
    pub fn op(&mut self, sig: OpSig) -> &mut Self {
        self.ops.insert(sig.name.clone(), sig);
        self
    }

    /// Lets a form write `name` for the operator `to`.
    pub fn alias(&mut self, name: &str, to: &str) -> &mut Self {
        self.aliases.insert(name.into(), to.into());
        self
    }

    /// Lets a form read what the time operators of another one stand for.
    pub fn time_uses(&mut self, uses: &[TimeUse]) -> &mut Self {
        for u in uses {
            self.known(&u.memory, u.value.shape, u.value.unit);
            self.known(&u.weight, Shape::Scalar, u.weight_unit);
        }
        self
    }

    /// The module operators whose short name is `name`.
    pub fn ops_called(&self, name: &str) -> Vec<&OpSig> {
        self.ops.values().filter(|o| o.short() == name).collect()
    }

    /// The field a test function belongs to.
    pub fn test_field(&self, test: &str) -> Option<&str> {
        self.tests
            .iter()
            .find(|(t, _)| t == test)
            .map(|(_, f)| f.as_str())
    }

    /// Shape and unit of a trial field.
    pub fn trial_info(&self, field: &str) -> Option<&FieldInfo> {
        self.trial.iter().find(|(n, _)| n == field).map(|(_, i)| i)
    }
}

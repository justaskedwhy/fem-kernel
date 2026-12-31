//! `fem-form` (layer L2): the equations.
//!
//! The user writes a weak form as text (D-028). This crate turns it into a
//! checked, typed expression graph and produces what assembly needs:
//!
//! * [`parse`]: text -> [`Ast`], with compiler-style messages (D-070);
//! * [`lower`]: expands `define`s and macros (D-032), infers the shape and
//!   unit of every node (D-031, D-015) and builds the [`Graph`];
//! * [`split_time`]: time terms -> [`TimeSystem`] atoms and densities (D-033);
//! * [`derivative`]: the symbolic Jacobian in one trial field (D-030, D-085);
//!   [`is_linear`] says whether it is the same everywhere (D-152);
//! * [`RefKernel`]: the reference evaluator, one implementation of the
//!   [`LocalKernel`] plug (D-063, D-086);
//! * [`to_json`] / [`from_json`]: the `WeakForm/1.0` tree that modules read
//!   and rewrite;
//! * [`crosscheck`]: compares a compiled kernel with the reference one.
//!
//! fem-form never sees meshes or spaces: assembly hands it plain numbers in
//! a [`CellBatch`] (L-40).
//!
//! ```
//! use fem_form::{parse_form, Symbols};
//! use fem_units::Unit;
//!
//! let mut sym = Symbols::new(2, 2);
//! sym.trial("u", 1, Unit::parse("K").unwrap());
//! sym.test("v", "u");
//! sym.coefficient("k", 1, Unit::parse("W*m^-1*K^-1").unwrap());
//! sym.coefficient("f", 1, Unit::parse("W*m^-3").unwrap());
//! let form = parse_form("k*inner(grad(u), grad(v))*dx - f*v*dx = 0", &sym).unwrap();
//! assert_eq!(form.terms.len(), 2);
//! ```

mod check;
mod diff;
mod error;
mod eval;
mod graph;
mod interp;
mod lower;
mod ops;
mod parse;
mod pxf;
mod shape;
mod symbols;
mod time;

#[cfg(test)]
mod tests;

pub use check::{Sample, crosscheck, symmetric};
pub use diff::{derivative, is_linear};
pub use error::{FormError, Result, Span};
pub use eval::{eval_scalar, gamma};
pub use graph::{DepSet, ExprId, GeomQty, Graph, GraphCtx, Node, NodeKind, Side, TimeOp};
pub use interp::{
    BasisView, CellBatch, CoefNeed, CoefSource, CoefView, GeomNeeds, GeomView, Items, KernelNeeds,
    LocalKernel, LocalOut, OpEval, OutKind, QpNeed, QpStateView, RefKernel, SideView,
};
pub use lower::{
    IN_DEFINE, Measure, MeasureKind, Term, WeakForm, lower, parse_form, text, unit_errors,
};
pub use ops::{Op, is_operator};
pub use parse::{Ast, AstKind, BinOp, is_sign, parse};
pub use pxf::{SCHEMA, from_json, to_json, to_pxf};
pub use shape::Shape;
pub use symbols::{FieldInfo, Macro, OpSig, Symbols, TimeArg, TimeUse};
pub use time::{ClassicalView, Density, DensityForm, TimeAtom, TimeSystem, split_time};

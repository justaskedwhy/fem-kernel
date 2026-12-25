//! `fem conform` and `fem test` (LLD 13b, D-050, D-116).
//!
//! Nine tests every module takes and one suite per module type, run
//! against the module over its real tier by a real kernel. The oracles are
//! kernel code and the fixture pack, never another module.
//!
//! ```no_run
//! use fem_conform::{Level, Options, run};
//! let o = Options::new("my_mesher", Level::Strict);
//! let report = run(&o, &mut |t| println!("{} {}", t.id.as_str(), t.verdict)).unwrap();
//! assert!(report.passed);
//! ```

#![warn(missing_docs)]
// Every error of a call is an ErrorObject, as in fem-host.
#![allow(clippy::result_large_err)]

pub mod bench;
pub mod ctx;
pub mod examples;
pub mod geo;
pub mod native;
pub mod problems;
mod runner;
pub mod suites;
pub mod systems;

use fem_ids::ErrorCode;

use ctx::{Ctx, R};

pub use fem_schema::ConformanceReport;
pub use fem_schema::generated::conformance::TestResult;
pub use runner::{Options, TEST_TIMEOUT, run, worker};

/// How far a module is tested (D-116).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// Protocol, shapes, units, error codes and the kernel's checks.
    Basic,
    /// The mathematical properties.
    Strict,
    /// Timings: reported, never a failure.
    Perf,
}

impl Level {
    /// `basic`, `strict` or `perf`.
    pub fn as_str(self) -> &'static str {
        match self {
            Level::Basic => "basic",
            Level::Strict => "strict",
            Level::Perf => "perf",
        }
    }
}

/// One check.
#[derive(Clone, Copy, Debug)]
pub struct Test {
    /// `conform.<type>.<nnn>`: stable, never used again for another test.
    pub id: &'static str,
    /// What it checks, in one line.
    pub purpose: &'static str,
    /// Its level.
    pub level: Level,
    /// Whether it applies to what the module declares; `Err` says why not.
    pub needs: fn(&Ctx) -> Result<(), String>,
    /// The code it usually fails with.
    pub expects: ErrorCode,
    /// Usual causes of a failure, for `--explain`.
    pub causes: &'static str,
    /// The check.
    pub run: fn(&mut Ctx) -> R,
}

/// The [`Test::needs`] of a test for every module of its type.
pub fn always(_: &Ctx) -> Result<(), String> {
    Ok(())
}

/// The test called `id`.
pub fn test(id: &str) -> Option<&'static Test> {
    suites::all().find(|t| t.id == id)
}

/// The text of `fem conform --explain`.
pub fn explain(id: &str) -> Option<String> {
    let t = test(id)?;
    Some(format!(
        "{} ({})\n  {}\n  fails with: {}\n  usual causes: {}\n",
        t.id,
        t.level.as_str(),
        t.purpose,
        t.expects.0,
        t.causes
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_in_order_and_unique() {
        let groups = std::iter::once(("common", suites::common::TESTS))
            .chain(suites::SUITES.iter().map(|(t, s)| (*t, s.tests)))
            .chain([
                ("hook", suites::hook::TESTS),
                ("service", suites::service::TESTS),
            ]);
        for (name, tests) in groups {
            for (i, t) in tests.iter().enumerate() {
                assert_eq!(t.id, format!("conform.{name}.{:03}", i + 1));
                assert!(!t.purpose.ends_with('.'), "{}", t.id);
                assert!(t.causes.ends_with('.'), "{}", t.id);
            }
        }
    }

    #[test]
    fn every_module_type_has_a_suite() {
        for (ty, _) in fem_schema::iface::SOURCES {
            assert!(suites::of(ty).is_some(), "{ty}");
        }
        // And providers, which have no interface of their own.
        assert_eq!(fem_schema::iface::SOURCES.len() + 1, suites::SUITES.len());
    }
}

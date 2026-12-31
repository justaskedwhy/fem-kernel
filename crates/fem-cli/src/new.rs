//! `fem new`: a problem file or a module.

#![allow(clippy::result_large_err)] // the usual error object, once per command

use std::io::{BufRead, IsTerminal, Write};

use fem_conform::examples;
use fem_ids::codes;
use fem_schema::ErrorObject;
use fem_tools::problem::{Kind, Start, example_text, new_problem, problem_text};
use fem_tools::scaffold::{Language, NewModule, new_module};
use fem_tools::{self as tools, ModulesScope};

use crate::console::Console;
use crate::{KindArg, Lang, NewModuleArgs, NewProblemArgs, fail};

pub fn module(con: &Console, a: &NewModuleArgs) -> i32 {
    let new = NewModule {
        language: match a.lang {
            Lang::Python => Language::Python,
            Lang::Cpp => Language::Cpp,
        },
        module_type: a.module_type.clone(),
        id: a.id.clone(),
        out: a.out.clone(),
        templates: a.templates.clone(),
    };
    match new_module(&new) {
        Ok(dir) => {
            println!("made {}; its README.md says how to go on", dir.display());
            0
        }
        Err(e) => fail(con, &[e]),
    }
}

impl From<KindArg> for Kind {
    fn from(k: KindArg) -> Kind {
        match k {
            KindArg::Static => Kind::Static,
            KindArg::Transient => Kind::Transient,
            KindArg::Eigen => Kind::Eigen,
            KindArg::Nonlinear => Kind::Nonlinear,
            KindArg::Mixed => Kind::Mixed,
        }
    }
}

const KINDS: [(&str, Kind); 5] = [
    ("static", Kind::Static),
    ("transient", Kind::Transient),
    ("eigen", Kind::Eigen),
    ("nonlinear", Kind::Nonlinear),
    ("mixed", Kind::Mixed),
];

/// Asks until the answer is one that `read` takes; an empty answer or the
/// end of the input is `default`.
fn ask<T>(
    input: &mut impl BufRead,
    question: &str,
    default: T,
    read: impl Fn(&str) -> Option<T>,
) -> T {
    loop {
        eprint!("{question} ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        let n = input.read_line(&mut line).unwrap_or(0);
        let answer = line.trim();
        if n == 0 || answer.is_empty() {
            return default;
        }
        if let Some(v) = read(answer) {
            return v;
        }
    }
}

/// The three questions.
fn questions(input: &mut impl BufRead) -> Start {
    let names = KINDS.map(|k| k.0).join(", ");
    let kind = ask(
        input,
        &format!("What kind of problem: {names}? [static]"),
        Kind::Static,
        |a| KINDS.iter().find(|k| k.0.starts_with(a)).map(|k| k.1),
    );
    let dim = ask(input, "In 2 or 3 dimensions? [2]", 2, |a| {
        a.parse().ok().filter(|d| (2..=3).contains(d))
    });
    let components = match kind {
        // The velocity has one per axis.
        Kind::Mixed => dim,
        _ => ask(
            input,
            &format!(
                "How many components has the unknown: 1 for a scalar such as a temperature, \
                 {dim} for a displacement? [1]"
            ),
            1,
            |a| a.parse().ok().filter(|n| (1..=9).contains(n)),
        ),
    };
    Start {
        kind,
        dim,
        components,
    }
}

/// The files to write: name and text.
fn files(a: &NewProblemArgs) -> Result<Vec<(String, String)>, ErrorObject> {
    if let Some(from) = &a.from {
        let Some((name, all)) = examples::files(from) else {
            let m = format!("there is no standard example {from}");
            return Err(ErrorObject::new(codes::PLAN_PROBLEM, m)
                .with_hint(format!("the examples are {}", examples::names().join(", "))));
        };
        let own = |(file, text): (&str, &str)| match file.ends_with(".toml") {
            true => (file.to_string(), example_text(name, text)),
            false => (file.to_string(), text.to_string()),
        };
        return Ok(all.into_iter().map(own).collect());
    }
    let asked = a.kind.is_none() && a.dim.is_none() && a.components.is_none();
    let tty = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    let start = match a.kind {
        _ if asked && tty => questions(&mut std::io::stdin().lock()),
        None => {
            let m = "say what to start from";
            return Err(ErrorObject::new(codes::PLAN_PROBLEM, m).with_hint(
                "--kind static, transient, eigen, nonlinear or mixed, or --from with a \
                 standard example such as E03",
            ));
        }
        Some(k) => Start {
            kind: k.into(),
            dim: a.dim.unwrap_or(2),
            components: a.components.unwrap_or(1),
        },
    };
    Ok(vec![("problem.toml".into(), problem_text(&start)?)])
}

pub fn problem(con: &Console, a: &NewProblemArgs) -> i32 {
    let made = files(a).and_then(|f| new_problem(&a.dir, &f));
    let file = match made {
        Ok(f) => f,
        Err(e) => return fail(con, &[e]),
    };
    println!("made {}", file.display());
    // For completion in editors. The problem runs without it.
    let scope = ModulesScope {
        project: a.dir.clone(),
        extra: vec![],
        isolated: false,
    };
    match tools::write_project_schema(&scope) {
        Ok(p) => println!("made {}, for your editor", p.display()),
        Err(all) => all.iter().for_each(|e| con.error(e)),
    }
    println!("next: fem check {0}, then fem run {0}", file.display());
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers() {
        let go = |text: &str| questions(&mut text.as_bytes());
        let start = |kind, dim, components| Start {
            kind,
            dim,
            components,
        };
        assert_eq!(go(""), start(Kind::Static, 2, 1));
        assert_eq!(go("\n\n\n"), start(Kind::Static, 2, 1));
        assert_eq!(go("eigen\n3\n3\n"), start(Kind::Eigen, 3, 3));
        // Asked again after an answer that is none.
        assert_eq!(go("what\ntr\n5\n2\n0\n2\n"), start(Kind::Transient, 2, 2));
        assert_eq!(go("mixed\n3\n"), start(Kind::Mixed, 3, 3));
    }
}

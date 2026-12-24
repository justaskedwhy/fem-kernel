//! The manufactured solutions of the fixture pack, solved with the reference
//! modules: the sources belong to the solutions they claim.

use std::process::Command;

use toml::{Table, Value, toml};

mod support;
use support::{modules, text};

fn table(t: Table) -> Value {
    Value::Table(t)
}

#[test]
fn every_solution_solves_its_equation() {
    for s in fem_fixtures::solutions() {
        let mut p = s.problem();
        // Quadratic elements hold the linear solutions exactly; the others
        // must halve the mesh size to order 3, or the step to order 2.
        p["fields"]["u"]["space"]["degree"] = 2.into();
        p.insert(
            "mesher".into(),
            table(toml! {
                use = "fem.ref.box_mesher@^1"
                params = { cells = 3, cell = "quad" }
            }),
        );
        if s.dim == 3 {
            p["mesher"]["params"]["cell"] = "hex".into();
        }
        p.insert(
            "linalg".into(),
            table(toml! { default = { use = "fem.ref.direct@^1" } }),
        );
        let expect = p["expect"].as_table_mut().unwrap();
        if s.order > 0 {
            let (module, params) = match s.order {
                1 => ("fem.ref.bdf@^1", toml! { order = 2 }),
                _ => ("fem.ref.newmark@^1", Table::new()),
            };
            expect.insert(
                "convergence".into(),
                table(toml! {
                    quantity = "error.l2"
                    vary = "time.dt0"
                    levels = 3
                    rate = { value = 2.0, tol = 0.2 }
                }),
            );
            let mut integrator = toml! { use = "" };
            integrator["use"] = module.into();
            integrator.insert("params".into(), table(params));
            p.insert("time_integrator".into(), table(integrator));
            let time = p["time"].as_table_mut().unwrap();
            time.insert("dt0".into(), (s.end / 20.0).into());
            // Fine enough to leave only the error of the steps.
            p["fields"]["u"]["space"]["degree"] = if s.free { 1 } else { 4 }.into();
        } else if s.name.starts_with("linear") || s.name.contains("patch") {
            expect.insert("error.l2".into(), table(toml! { value = 0 atol = 1e-11 }));
        } else {
            expect.insert(
                "convergence".into(),
                table(toml! {
                    quantity = "error.l2"
                    vary = "mesh.refine"
                    levels = 3
                    rate = { value = 3.0, tol = 0.2 }
                }),
            );
        }
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("problem.toml");
        std::fs::write(&file, toml::to_string(&p).unwrap()).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_fem"))
            .env("FEM_BUILTIN_MODULES", modules())
            .arg("run")
            .arg(&file)
            .arg("--project")
            .arg(dir.path())
            .output()
            .unwrap();
        let t = text(&out);
        assert!(out.status.success(), "{}:\n{t}", s.name);
        assert!(t.contains("expect pass"), "{} checks nothing:\n{t}", s.name);
    }
}

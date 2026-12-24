//! `postprocessor/1`: fields and numbers from known solutions.

use fem_ids::codes;
use toml::Table;

use super::Suite;
use crate::ctx::{Case, Ctx, R, contract, ensure};
use crate::{Level, Test, always, problems};

/// The suite.
pub const SUITE: Suite = Suite {
    tests: TESTS,
    sample,
};

const TESTS: &[Test] = &[
    Test {
        id: "conform.postprocessor.001",
        purpose: "Fields fit their location, and the report lists every scalar",
        level: Level::Basic,
        needs: always,
        expects: codes::HOST_PORT_TYPE,
        causes: "location = \"node\" for a field with a value per cell, or a unit left out.",
        run: fields,
    },
    Test {
        id: "conform.postprocessor.002",
        purpose: "Fields live where the manifest says",
        level: Level::Basic,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "locations in [capabilities] is not what the fields have in their meta.",
        run: locations,
    },
    Test {
        id: "conform.postprocessor.003",
        purpose: "Quantities of a known solution have their exact values",
        level: Level::Strict,
        needs: always,
        expects: codes::EXPECT_FAILED,
        causes: "Values at the dofs taken for values at the mesh nodes: they differ from order 2 on.",
        run: exact,
    },
    Test {
        id: "conform.postprocessor.004",
        purpose: "Error indicators are a number per cell, none below zero",
        level: Level::Strict,
        needs: always,
        expects: codes::CONFORMANCE_CONTRACT,
        causes: "The square root is missing, or signed differences are summed.",
        run: indicators,
    },
    super::perf("conform.postprocessor.005"),
];

/// The problems of a case: its own, else two of the pack.
fn all(cx: &Ctx, case: &Case) -> R<Vec<Table>> {
    let mut v = match case.problem {
        Some(_) => vec![cx.problem(case)?],
        None => {
            let mut heat = problems::solution("heat_2d", "quad", 4, 2);
            heat.remove("expect");
            let mut poisson = problems::solution("poisson_2d", "tri", 4, 1);
            poisson.remove("expect");
            vec![poisson, heat]
        }
    };
    for p in &mut v {
        problems::fill(p, "postprocessor", &cx.reference(), &case.params, "");
    }
    Ok(v)
}

fn sample(cx: &mut Ctx) -> R {
    for case in cx.cases.clone() {
        for p in all(cx, &case)? {
            cx.run(&p)?;
        }
    }
    Ok(())
}

fn fields(cx: &mut Ctx) -> R {
    // The kernel checks sizes and units; what is left is that something
    // came out.
    let s = cx.sample()?;
    for c in s.calls.iter().filter(|c| c.name() == "run") {
        let Ok(r) = &c.outcome else { continue };
        let scalars = r.result.get("scalars").and_then(|s| s.as_object());
        let any = !r.outputs.is_empty() || scalars.is_some_and(|s| !s.is_empty());
        ensure(any, || "run returned no field and no scalar".into())?;
        for (name, v) in scalars.into_iter().flatten() {
            let finite = |v: &serde_json::Value| v.as_f64().is_some_and(f64::is_finite);
            let ok = finite(v) || v["value"].is_number() || v.is_array() || v.is_object();
            ensure(ok, || format!("the scalar {name} is {v}"))?;
        }
    }
    Ok(())
}

fn locations(cx: &mut Ctx) -> R {
    let given = cx.list("locations");
    let given = if given.is_empty() {
        vec!["node".into()]
    } else {
        given
    };
    for c in &cx.sample()?.calls {
        for f in c.outputs("fields") {
            let at = f.meta()["location"].as_str().unwrap_or("");
            ensure(given.iter().any(|l| l == at), || {
                format!(
                    "the field {} lives at \"{at}\"; locations is {given:?}",
                    f.meta()["name"]
                )
            })?;
        }
    }
    Ok(())
}

fn exact(cx: &mut Ctx) -> R {
    let mut any = false;
    for case in cx.cases.clone().iter().filter(|c| c.problem.is_some()) {
        for p in all(cx, case)? {
            any |= super::expected(&cx.run(&p)?)?;
        }
    }
    ensure(any, || {
        "no case has a problem with an [expect] for what the module computes: \
         [[conformance.cases]] problem = \"conformance/problem.toml\""
            .into()
    })
}

fn indicators(cx: &mut Ctx) -> R {
    let mut seen = 0;
    for c in &cx.sample()?.calls {
        for i in c.outputs("indicator") {
            let v: Vec<f64> = i.array("values")?.to_vec()?;
            seen += 1;
            if let Some(k) = v.iter().position(|v| v.is_nan() || *v < 0.0) {
                return contract(format!("the indicator of cell {k} is {}", v[k]));
            }
            let cells = c
                .input("mesh")
                .map(|m| crate::ctx::kernel_mesh(m))
                .transpose()?;
            let cells = cells.map_or(v.len(), |m| m.num_cells());
            ensure(cells == v.len(), || {
                format!("{} indicators for {cells} cells", v.len())
            })?;
        }
    }
    match seen {
        0 => crate::ctx::skip("the module returned no indicator"),
        _ => Ok(()),
    }
}

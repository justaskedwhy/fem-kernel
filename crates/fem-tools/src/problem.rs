//! `fem new problem`: a problem file that runs as it is, with marks where
//! one's own problem goes in.

use std::path::{Path, PathBuf};

use fem_ids::codes;
use fem_schema::ErrorObject;

use crate::show::PROJECT_SCHEMA;
use crate::tools::Res;

/// The kinds of problems there are starting points for.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Nothing depends on time.
    Static,
    /// First order in time, or a solid that moves (second order).
    Transient,
    /// Eigenvalues.
    Eigen,
    /// Solved by Newton's method.
    Nonlinear,
    /// Two unknowns.
    Mixed,
}

/// What to start from.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Start {
    pub kind: Kind,
    /// 2 or 3.
    pub dim: usize,
    /// Components of the unknown; a mixed problem has `dim` of them.
    pub components: usize,
}

const TAGS: [&str; 6] = ["left", "right", "bottom", "top", "back", "front"];

/// `["a", "b"]`.
fn list(items: &[&str]) -> String {
    let all: Vec<String> = items.iter().map(|i| format!("\"{i}\"")).collect();
    format!("[{}]", all.join(", "))
}

/// `{ expr = ["0", ..., "last"] }`.
fn vector(n: usize, last: &str) -> String {
    let mut all = vec!["0"; n];
    all[n - 1] = last;
    format!("{{ expr = {} }}", list(&all))
}

/// The text of the problem file.
pub fn problem_text(s: &Start) -> Res<String> {
    let (dim, n) = match s.kind {
        Kind::Mixed => (s.dim, s.dim),
        _ => (s.dim, s.components),
    };
    if !(2..=3).contains(&dim) {
        let m = format!("no starting point in {dim} dimensions");
        return Err(ErrorObject::new(codes::PLAN_PROBLEM, m).with_hint("--dim is 2 or 3"));
    }
    if !(1..=9).contains(&n) {
        let m = format!("no starting point with {n} components");
        return Err(ErrorObject::new(codes::PLAN_PROBLEM, m)
            .with_hint("--components is 1 for a scalar such as a temperature, or up to 9"));
    }
    let scalar = n == 1;
    let solid = n == dim && !scalar;
    let sides = &TAGS[..2 * dim];
    let zero = match scalar {
        true => "0".to_string(),
        false => vector(n, "0"),
    };
    let one = match scalar {
        true => "1".to_string(),
        false => vector(n, "-1"),
    };
    // The product of a source with the test function, and of two gradients.
    let times = |f: &str, v: &str| match scalar {
        true => format!("{f}*{v}"),
        false => format!("dot({f}, {v})"),
    };
    let shape = if dim == 2 { "square" } else { "cube" };
    let cells = match (s.kind, dim) {
        (Kind::Mixed, 2) => 8,
        (Kind::Mixed, _) => 3,
        (_, 2) => 16,
        _ => 6,
    };

    let title = match s.kind {
        Kind::Static => "A static problem",
        Kind::Transient => "A problem in time",
        Kind::Eigen => "An eigenvalue problem",
        Kind::Nonlinear => "A nonlinear problem",
        Kind::Mixed => "A problem with two unknowns, velocity and pressure",
    };
    let mut t = format!(
        "#:schema ./{PROJECT_SCHEMA}\n\
         # {title}, made by `fem new problem`. It runs as it is:\n\
         #\n\
         #   fem check problem.toml     finds mistakes without running\n\
         #   fem run problem.toml       runs it; the results go to runs/\n\
         #   fem report runs/<name>     what happened in a run\n\
         #   fem view runs/<name>       opens the results in ParaView\n\
         #\n\
         # Each TODO marks a place for your own problem. `fem keys <table>` lists what\n\
         # a table can hold, `fem modules show <module>` what a module can do.\n\
         schema = \"fem.problem/1.0\"\n\n\
         [meta]\n\
         name = \"My problem\"  # TODO: a name for the reports\n\n\
         # No units: every number is dimensionless. With system = \"si\" each value has\n\
         # its unit, such as \"210 GPa\", and the kernel checks that they fit together.\n\
         [units]\n\
         system = \"nondimensional\"\n\n\
         # TODO: your domain. This mesher makes squares, rectangles, cubes and boxes and\n\
         # calls the sides {}.\n\
         # For other shapes, fem.ref.gmsh reads a Gmsh file.\n\
         [geometry]\n\
         shape = \"{shape}\"\n\
         size = 1\n\n\
         [mesher]\n\
         use = \"fem.ref.box_mesher@^1\"\n",
        sides.join(", ")
    );
    let cell = if s.kind == Kind::Mixed && dim == 3 {
        "tet"
    } else {
        ["quad", "hex"][dim - 2]
    };
    t += &format!(
        "params = {{ cells = {cells}, cell = \"{cell}\" }}  # TODO: more cells for a finer mesh\n\n"
    );

    // The unknowns.
    let components = match scalar {
        true => String::new(),
        false => format!(", components = {n}"),
    };
    if s.kind == Kind::Mixed {
        t += &format!(
            "# The unknowns. The velocity has one degree more than the pressure\n\
             # (Taylor-Hood), which keeps the pair stable.\n\
             [fields.u]\n\
             space = {{ degree = 2{components} }}\n\
             units = \"1\"\n\n\
             [fields.p]\n\
             space = {{ degree = 1 }}\n\
             units = \"1\"\n\n"
        );
    } else {
        let degree = if dim == 2 { 2 } else { 1 };
        t += &format!(
            "# The unknown. TODO: its name, and the degree of its polynomials.\n\
             [fields.u]\n\
             space = {{ degree = {degree}{components} }}\n\
             units = \"1\"\n\n"
        );
    }

    // Data and equation.
    let lame = "mu = 1\nlambda = 1\n";
    let load = "a number, or { expr = \"sin(pi*x)\" }";
    let stress = "define = [\"eps = sym(grad(u))\", \
                  \"sigma = 2*mu*eps + lambda*tr(eps)*Identity(DIM)\"]\n"
        .replace("DIM", &dim.to_string());
    let fv = times("f", "v");
    let large = match solid {
        true => {
            "# This is diffusion, not a solid. For a solid at large strain start from the\n\
             # standard example E10, a Neo-Hookean material: `fem new problem <folder> --from E10`.\n\
             # The page \"Solids at large strain\" of the guide goes on from there.\n"
        }
        false => "",
    };
    t += &match s.kind {
        Kind::Static if solid => format!(
            "# TODO: your material and load.\n\
             [coefficients]\n{lame}\
             f = {one}\n\n\
             # Linear elasticity in the weak form; v is the test function of u, dx the\n\
             # volume and ds(\"right\") the side called right.\n\
             [equations]\n{stress}\
             weak_form = \"inner(sigma, sym(grad(v)))*dx = {fv}*dx\"\n\n"
        ),
        Kind::Static => format!(
            "# TODO: your material and load: {load}.\n\
             [coefficients]\n\
             k = 1\n\
             f = {one}\n\n\
             # -div(k grad(u)) = f in the weak form; v is the test function of u, dx the\n\
             # volume and ds(\"right\") the side called right.\n\
             [equations]\n\
             weak_form = \"k*inner(grad(u), grad(v))*dx = {fv}*dx\"\n\n"
        ),
        Kind::Transient if solid => format!(
            "# TODO: your material and load. In {{ expr = \"...\" }} a load may use t. The\n\
             # damping is c*rho, with c in 1/time.\n\
             [coefficients]\n{lame}\
             rho = 1\n\
             c = 0.1\n\
             f = {one}\n\n\
             # A solid that moves: mass times acceleration, damping and stiffness. Leave the\n\
             # term with dt(u) out for no damping. The standard example E19 has units and a\n\
             # load that changes in time: `fem new problem <folder> --from E19`.\n\
             [equations]\n{stress}\
             weak_form = \"\"\"\n\
             rho*dot(dt2(u), v)*dx + c*rho*dot(dt(u), v)*dx + inner(sigma, sym(grad(v)))*dx\n  \
             = {fv}*dx\n\
             \"\"\"\n\n"
        ),
        Kind::Transient => format!(
            "# TODO: your material and load: {load}. An expression may use t.\n\
             [coefficients]\n\
             k = 0.1\n\
             f = {one}\n\n\
             # du/dt - div(k grad(u)) = f in the weak form; v is the test function of u.\n\
             # For the vibrations of a solid: `fem new problem <folder> --kind transient\n\
             # --dim {dim} --components {dim}`.\n\
             [equations]\n\
             weak_form = \"{}*dx + k*inner(grad(u), grad(v))*dx = {fv}*dx\"\n\n",
            times("dt(u)", "v")
        ),
        Kind::Eigen if solid => format!(
            "# TODO: your material.\n\
             [coefficients]\n{lame}\
             rho = 1\n\n\
             # The vibrations of a solid: K x = lambda M x with K from a and M from b.\n\
             # lambda is the square of the angular frequency.\n\
             [eigen]\n\
             a = \"2*mu*inner(sym(grad(u)), sym(grad(v)))*dx + lambda*div(u)*div(v)*dx\"\n\
             b = \"rho*dot(u, v)*dx\"\n\
             nev = 6  # TODO: how many, from the smallest up\n\n"
        ),
        Kind::Eigen => format!(
            "# TODO: your material.\n\
             [coefficients]\n\
             k = 1\n\n\
             # K x = lambda M x with K from a and M from b.\n\
             [eigen]\n\
             a = \"k*inner(grad(u), grad(v))*dx\"\n\
             b = \"{}*dx\"\n\
             nev = 6  # TODO: how many, from the smallest up\n\n",
            times("u", "v")
        ),
        Kind::Nonlinear => format!(
            "{large}# TODO: your load: {load}.\n\
             [coefficients]\n\
             f = {one}\n\n\
             # -div((1 + u^2) grad(u)) = f in the weak form. The kernel takes the\n\
             # derivative that Newton's method needs.\n\
             [equations]\n\
             weak_form = \"(1 + {})*inner(grad(u), grad(v))*dx = {fv}*dx\"\n\n\
             # When Newton's method stops. line_search = true helps when it does not get\n\
             # there.\n\
             [nonlinear]\n\
             rtol = 1e-10\n\
             max_iterations = 25\n\n",
            times("u", "u")
        ),
        Kind::Mixed => format!(
            "# TODO: your load.\n\
             [coefficients]\n\
             nu = 1\n\
             f = {zero}\n\n\
             # Stokes flow: one equation for each unknown, with v the test function of u\n\
             # and q that of p.\n\
             [equations.weak_form]\n\
             u = \"nu*inner(grad(u), grad(v))*dx - p*div(v)*dx = {fv}*dx\"\n\
             p = \"q*div(u)*dx = 0\"\n\n"
        ),
    };

    // Boundary.
    let bc =
        |on: &str, value: &str| format!("[[bc]]\nfield = \"u\"\non = {on}\nvalue = {value}\n\n");
    if s.kind == Kind::Mixed {
        let profile = match dim {
            2 => "4*y*(1 - y)",
            _ => "16*y*(1 - y)*z*(1 - z)",
        };
        let mut inflow = vec!["0"; n];
        inflow[0] = profile;
        t += "# TODO: your boundary. It flows in at the left, sticks to the walls and leaves\n\
              # at the right, where nothing is prescribed.\n";
        t += &bc("\"left\"", &format!("{{ expr = {} }}", list(&inflow)));
        t += &bc(&list(&sides[2..]), &zero);
    } else if solid {
        t += "# TODO: your boundary. The sides not named here are free. A force on one goes\n\
              # into the weak form, as + dot(g, v)*ds(\"right\") on the right of the = sign.\n";
        t += &bc("\"left\"", &zero);
    } else {
        t += "# TODO: your boundary. Nothing flows through a side not named here.\n";
        t += &bc(&list(sides), &zero);
    }

    if s.kind == Kind::Transient {
        let (start, end, dt0, integrator, every) = match solid {
            true => (
                format!(
                    "# TODO: the displacement and the velocity at the start.\n\
                     [initial.u]\nvalue = {zero}\nrate = {zero}\n\n"
                ),
                "10",
                "0.1  # 20 steps or more for the period of the slowest vibration",
                "use = \"fem.ref.newmark@^1\"",
                "1",
            ),
            false => (
                format!("# TODO: the state at the start.\n[initial.u]\nvalue = {zero}\n\n"),
                "1",
                "0.05",
                "use = \"fem.ref.bdf@^1\"\nparams = { order = 2 }",
                "0.1",
            ),
        };
        t += &start;
        t += &format!(
            "# TODO: how long, and the first step.\n\
             [time]\n\
             end = {end}\n\
             dt0 = {dt0}\n\n\
             [time_integrator]\n\
             {integrator}\n\n\
             # When results are written.\n\
             [output]\n\
             times = {{ every = {every} }}\n\n"
        );
    }
    t += "# How the linear systems are solved. fem.ref.cg_amg is faster for large 3D\n\
          # problems with a symmetric matrix.\n\
          [linalg.default]\n\
          use = \"fem.ref.direct@^1\"\n\n";
    if s.kind == Kind::Eigen {
        t += "[linalg.eigen]\nuse = \"fem.ref.eigen@^1\"\n\n";
    } else {
        let middle = vec!["0.5"; dim].join(", ");
        t += &format!(
            "# The values at chosen points; `fem run` prints them at the end.\n\
             [[postprocessor]]\n\
             use = \"fem.ref.probe@^1\"\n\
             params = {{ points = [[{middle}]] }}  # TODO: your points\n\n"
        );
    }
    t += "# Files for ParaView.\n[[writer]]\nuse = \"fem.ref.vtkhdf@^1\"\n";
    if s.kind != Kind::Eigen {
        t += "\n# When you know the answer, let the run check it; `fem run` then ends with exit\n\
              # code 5 if it is off:\n\
              # [expect]\n\
              # \"probe.u[0]\" = { value = 1, rtol = 0.01 }\n";
    }
    Ok(t)
}

/// A copy of a standard example, with the line for editors.
pub fn example_text(name: &str, text: &str) -> String {
    format!(
        "#:schema ./{PROJECT_SCHEMA}\n\
         # TODO: a copy of the standard example {name}; change it to your problem.\n{text}"
    )
}

/// Writes `files` (name and text) into `dir` and returns the problem file.
/// The folder may be there, but none of the files.
pub fn new_problem(dir: &Path, files: &[(String, String)]) -> Res<PathBuf> {
    for (name, _) in files {
        let p = dir.join(name);
        if p.symlink_metadata().is_ok() {
            let m = format!("{} is already there", p.display());
            return Err(ErrorObject::new(codes::PLAN_PROBLEM, m)
                .with_hint("fem new never writes over files; name another folder"));
        }
    }
    let io = |p: &Path, e: std::io::Error| {
        ErrorObject::new(
            codes::PLAN_PROBLEM,
            format!("cannot write {}: {e}", p.display()),
        )
    };
    std::fs::create_dir_all(dir).map_err(|e| io(dir, e))?;
    for (name, text) in files {
        let p = dir.join(name);
        std::fs::write(&p, text).map_err(|e| io(&p, e))?;
    }
    Ok(dir.join("problem.toml"))
}

//! `fem.ref.newmark`: Newmark's method and explicit central differences
//! for `M u'' + C u' + K u = F(t, u)`. The states are `u` and `u'`.
//!
//! The acceleration at the start comes from the equation. Later ones are
//! kept in the kernel's history, so a resumed run goes on unchanged.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

#[path = "../../bdf/src/system.rs"]
mod system;

use fem_module_rt::{Cx, ErrorCode, Module, Out, Reply, Res, bad_param, codes, fail};
use serde_json::{Value, json};
use system::{Newton, Past, Settled, Step, System, Times, axpy, constrain, norm, solve};

/// Larger steps than this scheme takes make the solution blow up.
const CONDITIONAL: ErrorCode = ErrorCode("fem.ref.newmark.conditionally_stable");
/// The lumped mass costs the order of the elements.
const LUMPED: ErrorCode = ErrorCode("fem.ref.newmark.lumped_order");

/// The module.
#[derive(Debug)]
pub struct Newmark {
    explicit: bool,
    beta: f64,
    gamma: f64,
    lumping: &'static str,
    exact: bool,
    newton: Newton,
    system: System,
    /// Lumped mass, once it was needed.
    mass: Option<Vec<f64>>,
    times: Times,
}

impl Default for Newmark {
    fn default() -> Newmark {
        Newmark {
            explicit: false,
            beta: 0.25,
            gamma: 0.5,
            lumping: "hrz",
            exact: true,
            newton: Newton::read(&Value::Null),
            system: System::default(),
            mass: None,
            times: Times::default(),
        }
    }
}

impl Newmark {
    fn lumped(&mut self, cx: &Cx<'_>) -> Res<&[f64]> {
        if self.mass.is_none() {
            let a = json!({"op": self.system.ops[2], "method": self.lumping});
            let m = cx.read("core.assemble.lumped", a, "values")?;
            if let Some(i) = m.iter().position(|m| m.is_nan() || *m <= 0.0) {
                return Err(fail(
                    codes::LINALG_SINGULAR,
                    format!("the lumped mass of dof {i} is {}", m[i]),
                )
                .with_hint("use lumping = \"hrz\""));
            }
            self.mass = Some(m);
        }
        Ok(self.mass.as_deref().expect("just made"))
    }

    /// `M a = F(t, u) - C v - K u`, with the constrained accelerations.
    fn acceleration(&mut self, cx: &Cx<'_>, t: f64, u: &[f64], v: &[f64]) -> Res<Vec<f64>> {
        if self.explicit {
            let r = self.system.residual(cx, t, [Some(u), Some(v), None])?;
            let m = self.lumped(cx)?;
            let a: Vec<f64> = r.iter().zip(m).map(|(r, m)| -r / m).collect();
            return constrain(cx, &a, t, 2);
        }
        let a = constrain(cx, &vec![0.0; u.len()], t, 2)?;
        let r = self.system.residual(cx, t, [Some(u), Some(v), Some(&a)])?;
        let m = self.system.matrix(cx, [0.0, 0.0, 1.0], t, u)?;
        Ok(axpy(&a, -1.0, &solve(cx, &m, &r)?))
    }

    fn step(&mut self, cx: &Cx<'_>) -> Res<Reply> {
        let s = Step::read(cx, self.exact, &self.times)?;
        let (dt, t1) = (s.dt, s.t + s.dt);
        let u = cx.input("state")?.f64("values")?;
        let v = cx.input("state[1]")?.f64("values")?;
        let past = Past::open(cx, "acceleration", u.len())?;
        let a = match past.len {
            0 => self.acceleration(cx, s.t, u, v)?,
            _ => past.get(cx, 0)?.0,
        };
        let (u1, v1, a1) = if self.explicit {
            // Velocity Verlet, the one-step form of central differences.
            let half = axpy(v, 0.5 * dt, &a);
            let u1 = constrain(cx, &axpy(u, dt, &half), t1, 0)?;
            // C takes the velocity at t1, as the last acceleration predicts
            // it. That at the half step would make the scheme one of first
            // order in the damping.
            let ahead = axpy(&half, 0.5 * dt, &a);
            let a1 = self.acceleration(cx, t1, &u1, &ahead)?;
            let v1 = constrain(cx, &axpy(&half, 0.5 * dt, &a1), t1, 1)?;
            (u1, v1, a1)
        } else {
            let (b, g) = (self.beta * dt * dt, self.gamma * dt);
            let up = axpy(&axpy(u, dt, v), (0.5 - self.beta) * dt * dt, &a);
            let vp = axpy(v, (1.0 - self.gamma) * dt, &a);
            // Unknown: the new displacement x, with a1 = (x - up) / b.
            let mut x = constrain(cx, &axpy(&up, b, &a), t1, 0)?;
            let rates = |x: &[f64]| {
                let a1: Vec<f64> = x.iter().zip(&up).map(|(x, p)| (x - p) / b).collect();
                (axpy(&vp, g, &a1), a1)
            };
            let mut done = false;
            let mut settled = Settled::default();
            for _ in 0..self.newton.max {
                cx.stop().check()?;
                let (v1, a1) = rates(&x);
                let sys = &self.system;
                let r = sys.residual(cx, t1, [Some(&x), Some(&v1), Some(&a1)])?;
                let m = sys.matrix(cx, [1.0, g / b, 1.0 / b], t1, &x)?;
                let d = solve(cx, &m, &r)?;
                x = axpy(&x, -1.0, &d);
                if !norm(&d).is_finite() {
                    break;
                }
                done = !sys.nonlinear || settled.after(sys, self.newton.rtol, &d, &x);
                if done {
                    break;
                }
            }
            if !done {
                return s.reject(0.5 * dt, "Newton did not converge");
            }
            let (v1, a1) = rates(&x);
            (x, v1, a1)
        };
        if let Some(i) = u1.iter().position(|x| !x.is_finite()) {
            return Err(fail(
                codes::HOST_MODULE_ERROR,
                format!("dof {i} is not finite at t = {t1}"),
            )
            .with_hint(
                "an explicit step above the stability limit grows without bound: lower dt0",
            ));
        }
        past.push(cx, &a1, t1, 1)?;
        Ok(s.accept(self.times.next(cx, &s)?)
            .output("state_new", Out::vector(u1))
            .output("state_new[1]", Out::vector(v1)))
    }
}

impl Newmark {
    /// The name of the scheme, and what the user should know about it.
    fn about(&self, system: &Value) -> Reply {
        let (b, g) = (self.beta, self.gamma);
        if !self.explicit {
            let method = match (b, g) {
                (0.25, 0.5) => "Newmark, average acceleration".into(),
                _ => format!("Newmark, beta = {b}, gamma = {g}"),
            };
            let reply = Reply::new().value("method", method);
            // beta = 0.3025 and gamma = 0.6 are not to be one bit apart.
            if b >= 0.5 * g * (1.0 - 1e-12) {
                return reply;
            }
            let m = format!(
                "beta = {b} is less than gamma / 2 = {}: the scheme is stable only below a certain step, which the smallest cell sets; beta = {} is stable for every step",
                0.5 * g,
                0.25 * (0.5 + g) * (0.5 + g)
            );
            return reply.warning(CONDITIONAL, m);
        }
        let reply = Reply::new().value("method", "central differences");
        let list = |k: &str| system[k].as_array().cloned().unwrap_or_default();
        let tensor = ["line", "quad", "hex"];
        let mut cells = list("cell_types").into_iter();
        let others = cells.any(|c| c.as_str().is_some_and(|c| !tensor.contains(&c)));
        let split = list("field_split");
        let degree = |f: &Value| f["degree"].as_u64().unwrap_or(0);
        let top = split.iter().max_by_key(|f| degree(f));
        match top.map(|f| (degree(f), f["field"].as_str().unwrap_or_default())) {
            Some((p, f)) if p > 2 || (p == 2 && others) => {
                let of = match p {
                    2 => "degree 2 on cells other than quads and hexes",
                    _ => "degree 3 and more",
                };
                let m = format!(
                    "{f} has degree {p}: the lumped mass limits the order to about 2 with {of}, so smaller cells gain less than they should; take method = \"newmark\", or degree 1"
                );
                reply.warning(LUMPED, m)
            }
            _ => reply,
        }
    }
}

impl Module for Newmark {
    fn configure(&mut self, p: &Value) -> Res<()> {
        self.explicit = match p["method"].as_str() {
            None | Some("newmark") => false,
            Some("central_difference") => true,
            Some(m) => return Err(bad_param("method", format!("unknown method {m}"))),
        };
        self.beta = p["beta"].as_f64().unwrap_or(self.beta);
        self.gamma = p["gamma"].as_f64().unwrap_or(self.gamma);
        if self.beta.is_nan() || self.beta <= 0.0 {
            return Err(bad_param(
                "beta",
                "must be positive; for beta = 0 use method = \"central_difference\"",
            ));
        }
        if self.gamma.is_nan() || self.gamma < 0.5 {
            return Err(bad_param(
                "gamma",
                "must be at least 0.5: with less the solution grows without bound for every step",
            ));
        }
        self.lumping = match p["lumping"].as_str() {
            None | Some("hrz") => "hrz",
            Some("row_sum") => "row_sum",
            Some(l) => return Err(bad_param("lumping", format!("unknown lumping {l}"))),
        };
        self.exact = p["output"] != "grid";
        self.newton = Newton::read(p);
        Ok(())
    }

    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        match operation {
            "init" => {
                self.system = System::read(cx.input("system")?)?;
                self.mass = None;
                self.times = Times::read(cx);
                if self.system.ops[2].is_none() {
                    return Err(fail(
                        codes::PLAN_TIME_SYSTEM,
                        "newmark solves equations with a second time derivative",
                    ));
                }
                Ok(self.about(cx.input("system")?.meta()))
            }
            "step" => self.step(cx),
            _ => Err(fem_module_rt::no_operation(operation)),
        }
    }
}

fem_module_rt::export_module!(Newmark);

#[cfg(test)]
mod tests {
    use super::*;
    use fem_module_rt::testing::{Dense, Loaded};

    /// Two masses on springs, damped by `c`.
    fn springs(c: f64) -> Dense {
        let m = vec![vec![2.0, 0.0], vec![0.0, 1.0]];
        let k = vec![vec![6.0, -2.0], vec![-2.0, 4.0]];
        let c = vec![vec![2.0 * c, 0.0], vec![0.0, c]];
        Dense {
            ops: [("M", m), ("K", k), ("C", c)]
                .map(|(n, m)| (n.to_string(), m))
                .into(),
            ..Dense::default()
        }
    }

    /// K = 2 M on (1, 1): `u = cos(sqrt(2) t)` without damping.
    fn error(p: &Value, dt: f64) -> f64 {
        let states = vec![vec![1.0, 1.0], vec![0.0, 0.0]];
        let (u, _, _) = springs(0.0)
            .integrate::<Newmark>(p.clone(), states, 2.0, dt)
            .unwrap();
        (u[0][0] - (2.0 * 2f64.sqrt()).cos()).abs()
    }

    fn methods() -> [Value; 2] {
        [json!({}), json!({"method": "central_difference"})]
    }

    #[test]
    fn both_methods_have_order_two() {
        for p in methods() {
            let rate = (error(&p, 0.05) / error(&p, 0.025)).log2();
            assert!((rate - 2.0).abs() < 0.1, "{p}: {rate}");
        }
    }

    #[test]
    fn both_methods_have_order_two_with_damping() {
        // `u'' + c u' + 9 u = 0`, and a C that couples the masses.
        for p in methods() {
            for c in [vec![vec![0.6]], vec![vec![4.0, -2.0], vec![-2.0, 4.0]]] {
                let n = c.len();
                let eye = |x: f64| -> Vec<Vec<f64>> {
                    let one = |i| (0..n).map(|j| if i == j { x } else { 0.0 }).collect();
                    (0..n).map(one).collect()
                };
                let make = || Dense {
                    ops: [("M", eye(1.0)), ("K", eye(9.0)), ("C", c.clone())]
                        .map(|(n, m)| (n.to_string(), m))
                        .into(),
                    ..Dense::default()
                };
                let end = |dt: f64| {
                    let mut u0 = vec![0.0; n];
                    u0[0] = 1.0;
                    let states = vec![u0, vec![0.0; n]];
                    let r = make().integrate::<Newmark>(p.clone(), states, 1.0, dt);
                    r.unwrap().0[0][0]
                };
                let (a, b, c) = (end(0.02), end(0.01), end(0.005));
                let rate = ((a - b) / (b - c)).log2();
                assert!((rate - 2.0).abs() < 0.1, "{p}, {n}: {rate}");
            }
        }
    }

    #[test]
    fn params_that_are_not_stable() {
        let e = Loaded::<Newmark>::new(json!({"gamma": 0.4})).unwrap_err();
        assert!(e.message.contains("at least 0.5"), "{e:?}");
        let note = |p: Value, system: Value| {
            let mut m = Loaded::<Newmark>::new(p).unwrap();
            let mut meta = json!({"atoms": [{"order": 2, "matrix": "M"}], "densities": [],
                "max_order": 2, "classical": true});
            let more = system.as_object().cloned().unwrap_or_default();
            meta.as_object_mut().expect("an object").extend(more);
            let r = m.run(
                "init",
                json!({}),
                vec![("system", Out::new("TimeSystem", meta))],
            );
            let r = r.unwrap().json;
            r["warnings"][0]["message"]
                .as_str()
                .unwrap_or("")
                .to_string()
        };
        let small = json!({"beta": 0.2, "gamma": 0.5});
        assert!(note(small, json!({})).contains("stable only below a certain step"));
        assert_eq!(note(json!({"beta": 0.3025, "gamma": 0.6}), json!({})), "");
        let field = |degree: u64, cell: &str| {
            json!({"cell_types": [cell],
            "field_split": [{"field": "u", "start": 0, "size": 4, "degree": degree}]})
        };
        for (degree, cell, warns) in [
            (1, "tri", false),
            (2, "tri", true),
            (2, "quad", false),
            (3, "quad", true),
        ] {
            let m = note(methods()[1].clone(), field(degree, cell));
            assert_eq!(
                m.contains("limits the order to about 2"),
                warns,
                "{degree} {cell}: {m}"
            );
            assert_eq!(note(json!({}), field(degree, cell)), "");
        }
    }

    fn energy(u: &[Vec<f64>]) -> f64 {
        let (x, v) = (&u[0], &u[1]);
        0.5 * (2.0 * v[0] * v[0] + v[1] * v[1])
            + 0.5 * (6.0 * x[0] * x[0] - 4.0 * x[0] * x[1] + 4.0 * x[1] * x[1])
    }

    #[test]
    fn average_acceleration_conserves_energy() {
        let u0 = vec![vec![1.0, 0.0], vec![0.0, 2.0]];
        let (u, n, _) = springs(0.0)
            .integrate::<Newmark>(json!({}), u0.clone(), 100.0, 0.1)
            .unwrap();
        assert_eq!(n, 1000);
        assert!((energy(&u) / energy(&u0) - 1.0).abs() < 1e-11);
        // Damping, numerical or real, takes energy out.
        for (p, c) in [
            (json!({"gamma": 0.6, "beta": 0.3025}), 0.0),
            (json!({}), 0.1),
        ] {
            let (u, _, _) = springs(c)
                .integrate::<Newmark>(p, u0.clone(), 100.0, 0.1)
                .unwrap();
            assert!(energy(&u) < 0.1 * energy(&u0));
        }
    }

    #[test]
    fn the_explicit_method_solves_no_system() {
        let mut s = springs(0.0);
        let u0 = vec![vec![1.0, 1.0], vec![0.0, 0.0]];
        s.integrate::<Newmark>(methods()[1].clone(), u0, 1.0, 0.1)
            .unwrap();
        assert_eq!(s.solves, 0);
        assert_eq!(s.history["acceleration"].len(), 1);
        assert_eq!(s.history.len(), 1);
    }

    #[test]
    fn a_stiffening_spring() {
        // u'' + u + u^3 = 0 conserves u'^2 / 2 + u^2 / 2 + u^4 / 4.
        let e = |u: f64, v: f64| 0.5 * (v * v + u * u) + 0.25 * u.powi(4);
        for p in methods() {
            let one = |x: f64| vec![vec![x]];
            let mut s = Dense {
                ops: [("M", one(1.0)), ("K", one(1.0)), ("C", one(0.0))]
                    .map(|(n, m)| (n.to_string(), m))
                    .into(),
                rest: Some(Box::new(|_, u| {
                    (vec![u[0].powi(3)], vec![vec![3.0 * u[0] * u[0]]])
                })),
                ..Dense::default()
            };
            let (u, _, _) = s
                .integrate::<Newmark>(p, vec![vec![1.0], vec![0.0]], 10.0, 0.01)
                .unwrap();
            assert!((e(u[0][0], u[1][0]) / e(1.0, 0.0) - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn beta_zero_points_to_the_explicit_method() {
        let e = Loaded::<Newmark>::new(json!({"beta": 0.0})).unwrap_err();
        assert!(e.message.contains("central_difference"));
    }

    #[test]
    fn a_cancelled_call_ends() {
        let mut m = Loaded::<Newmark>::new(json!({})).unwrap();
        let mut s = springs(0.0);
        let system = vec![("system", s.time_system())];
        m.run("init", json!({"t0": 0.0, "t_end": 1.0}), system)
            .unwrap();
        m.cancelled = true;
        let states = [vec![1.0, 0.0], vec![0.0, 0.0]];
        let p = json!({"t": 0.0, "dt": 0.1, "t_next_output": 1.0, "t_end": 1.0});
        let e = s.step(&mut m, p, &states);
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
    }
}

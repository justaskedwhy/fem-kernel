//! `fem.ref.bdf`: backward Euler and BDF2 for `M u' + K u + f(t, u) = 0`.
//!
//! BDF2 takes steps of any size. Its first step is a backward Euler step,
//! which does not lower the order. Adaptive steps compare the solution
//! with an extrapolation of the past ones (Milne's device).

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

mod system;

use fem_module_rt::{Cx, Module, Out, Reply, Res, bad_param, codes, fail};
use fem_units::Unit;
use serde_json::{Value, json};
use system::{Newton, Past, Step, System, axpy, constrain, near, norm, solve, vector};

/// Largest growth of a step; BDF2 is stable up to 1 + sqrt(2).
const GROW: f64 = 2.0;

/// The module.
#[derive(Debug)]
pub struct Bdf {
    order: usize,
    adaptive: bool,
    exact: bool,
    rtol: f64,
    atol: f64,
    atol_unit: Option<Unit>,
    newton: Newton,
    system: System,
    near: f64,
}

/// The step over the one before, which began at `before`. The two are the
/// same when only the rounding of the times tells them apart.
fn ratio(s: &Step, before: f64) -> f64 {
    let old = s.t - before;
    let rounding = 8.0 * f64::EPSILON * s.t.abs().max(before.abs());
    match (s.dt - old).abs() <= rounding.min(1e-6 * s.dt) {
        true => 1.0,
        false => s.dt / old,
    }
}

impl Default for Bdf {
    fn default() -> Bdf {
        Bdf {
            order: 1,
            adaptive: false,
            exact: true,
            rtol: 1e-4,
            atol: 1e-6,
            atol_unit: None,
            newton: Newton::read(&Value::Null),
            system: System::default(),
            near: 0.0,
        }
    }
}

/// `(a0, a1, a2)`: `dt u' = a0 u(t + dt) + a1 u(t) + a2 u(t - dt / w)`.
fn bdf2(w: f64) -> (f64, f64, f64) {
    ((1.0 + 2.0 * w) / (1.0 + w), -(1.0 + w), w * w / (1.0 + w))
}

impl Bdf {
    fn step(&self, cx: &Cx<'_>) -> Res<Reply> {
        let s = Step::read(cx, self.exact, self.near)?;
        let (dt, t1) = (s.dt, s.t + s.dt);
        let sys = &self.system;
        let u = cx.input("state")?.f64("values")?;
        let keep = if self.adaptive {
            self.order
        } else {
            self.order - 1
        };
        let past = match keep {
            0 => Past::default(),
            _ => Past::open(cx, "bdf", u.len())?,
        };
        let old = (0..past.len.min(keep))
            .map(|k| past.get(cx, k))
            .collect::<Res<Vec<_>>>()?;

        let two = self.order == 2 && !old.is_empty();
        let w = |k: usize| ratio(&s, old[k].1);
        let (a0, base) = if two {
            let (a0, a1, a2) = bdf2(w(0));
            let b = u.iter().zip(&old[0].0);
            (a0, b.map(|(u, v)| a1 * u + a2 * v).collect::<Vec<_>>())
        } else {
            (1.0, u.iter().map(|u| -u).collect())
        };

        // The extrapolation, and what to scale its distance by.
        let (guess, scale) = match old.len() {
            0 if self.adaptive => {
                // u + dt u', from the equation itself.
                let r = sys.residual(cx, s.t, [Some(u), None, None])?;
                let m = sys.matrix(cx, [0.0, 1.0, 0.0], s.t, u)?;
                (axpy(u, -dt, &solve(cx, &m, &r)?), 0.5)
            }
            0 => (u.to_vec(), 0.0),
            1 => {
                let v = &old[0].0;
                let guess = u.iter().zip(v).map(|(u, v)| u + w(0) * (u - v)).collect();
                (guess, w(0) / (2.0 * w(0) + 1.0))
            }
            _ => {
                // The parabola through the last three states.
                let (h1, h2) = (s.t - old[0].1, old[0].1 - old[1].1);
                let guess: Vec<f64> = (0..u.len())
                    .map(|i| {
                        let d1 = (u[i] - old[0].0[i]) / h1;
                        let d0 = (old[0].0[i] - old[1].0[i]) / h2;
                        u[i] + dt * d1 + dt * (dt + h1) * (d1 - d0) / (h1 + h2)
                    })
                    .collect();
                let w = w(0);
                // u''' times dt^3, in the BDF2 error and in the distance.
                let e = (1.0 + w) * (1.0 + w) / (6.0 * w * (1.0 + 2.0 * w));
                let p = (dt + h1) * (dt + h1 + h2) / (6.0 * dt * dt);
                (guess, e / (e + p))
            }
        };

        // M (a0 x + base) / dt + K x + f(t1, x) = 0.
        let mut x = constrain(cx, &guess, t1, 0)?;
        let mut done = false;
        for _ in 0..self.newton.max {
            cx.stop().check()?;
            let rate: Vec<f64> = x
                .iter()
                .zip(&base)
                .map(|(x, b)| (a0 * x + b) / dt)
                .collect();
            let r = sys.residual(cx, t1, [Some(&x), Some(&rate), None])?;
            let a = sys.matrix(cx, [1.0, a0 / dt, 0.0], t1, &x)?;
            let d = solve(cx, &a, &r)?;
            x = axpy(&x, -1.0, &d);
            let size = norm(&d);
            if !size.is_finite() {
                break;
            }
            done = !sys.nonlinear || size <= self.newton.rtol * norm(&x);
            if done {
                break;
            }
        }
        if !done {
            return s.reject(0.5 * dt, "Newton did not converge");
        }

        let mut next = s.wanted;
        if self.adaptive {
            let e: Vec<f64> = x.iter().zip(&guess).map(|(x, g)| scale * (x - g)).collect();
            let a = json!({"x": vector(cx, &e)?, "kind": "wrms", "ref": vector(cx, &x)?,
                           "rtol": self.rtol, "atol": self.atol});
            let e = cx.service("core.vector.norm", a)?["value"].as_f64();
            let e = e.filter(|e| e.is_finite()).unwrap_or(f64::INFINITY);
            let p = if two && old.len() > 1 { 3.0 } else { 2.0 };
            let f = (0.9 * e.max(1e-12).powf(-1.0 / p)).clamp(0.2, GROW);
            if e > 1.0 {
                return s.reject(dt * f.min(0.9), "the error estimate is above the tolerance");
            }
            next = dt * f;
            if dt < s.wanted && f >= 1.0 {
                // Shortened for an output time, not for accuracy.
                next = next.max(s.wanted);
            }
        }
        if keep > 0 {
            past.push(cx, u, s.t, keep)?;
        }
        Ok(s.accept(next).output("state_new", Out::vector(x)))
    }
}

impl Module for Bdf {
    fn configure(&mut self, p: &Value) -> Res<()> {
        self.order = match p["order"].as_u64() {
            None | Some(1) => 1,
            Some(2) => 2,
            Some(k) => return Err(bad_param("order", format!("{k}: bdf supports 1 and 2"))),
        };
        self.adaptive = p["adaptive"] == true;
        self.exact = p["output"] != "grid";
        self.rtol = p["rtol"].as_f64().unwrap_or(self.rtol);
        self.newton = Newton::read(p);
        match &p["atol"] {
            Value::Null => {}
            Value::String(s) => {
                let bad = || bad_param("atol", format!("{s:?} is not a value such as \"1e-3 K\""));
                let (v, u) = s.trim().split_once(' ').unwrap_or((s.trim(), "1"));
                self.atol = v.parse().map_err(|_| bad())?;
                self.atol_unit = Some(u.trim().parse().map_err(|_| bad())?);
            }
            v => self.atol = v.as_f64().unwrap_or(self.atol),
        }
        if self.atol < 0.0 || (self.adaptive && self.atol + self.rtol <= 0.0) {
            return Err(bad_param(
                "atol",
                "atol and rtol must not be negative or both 0",
            ));
        }
        Ok(())
    }

    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        match operation {
            "init" => {
                let o = cx.input("system")?;
                self.system = System::read(o)?;
                self.near = near(cx);
                if self.system.ops[1].is_none() || self.system.ops[2].is_some() {
                    return Err(fail(
                        codes::PLAN_TIME_SYSTEM,
                        "bdf solves equations with a first time derivative and no higher one",
                    ));
                }
                let split = o.meta()["field_split"].as_array();
                for f in split.into_iter().flatten() {
                    let unit = f["units"].as_str().and_then(|u| u.parse::<Unit>().ok());
                    if let (Some(a), Some(u)) = (self.atol_unit, unit) {
                        if a != u {
                            return Err(fail(
                                codes::UNITS_MISMATCH,
                                format!("params.atol is in {a}, field {} in {u}", f["field"]),
                            ));
                        }
                    }
                }
                Ok(Reply::new())
            }
            "step" => self.step(cx),
            _ => Err(fem_module_rt::no_operation(operation)),
        }
    }
}

fem_module_rt::export_module!(Bdf);

#[cfg(test)]
mod tests {
    use super::*;
    use fem_module_rt::testing::{Dense, Loaded};

    /// `u' = -u`, twice, with a mass matrix that is not the identity.
    fn decay() -> Dense {
        let m = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        Dense {
            ops: [("M".to_string(), m.clone()), ("K".to_string(), m)].into(),
            ..Dense::default()
        }
    }

    /// `u' = -u^2`, so `u = 1 / (1 + t)`.
    fn square() -> Dense {
        Dense {
            ops: [("M".to_string(), vec![vec![1.0]])].into(),
            rest: Some(Box::new(|_, u| (vec![u[0] * u[0]], vec![vec![2.0 * u[0]]]))),
            ..Dense::default()
        }
    }

    #[test]
    fn orders_one_and_two() {
        for order in [1, 2] {
            for (make, u0, exact) in [
                (decay as fn() -> Dense, vec![1.0, 3.0], (-1f64).exp()),
                (square as fn() -> Dense, vec![1.0], 0.5),
            ] {
                let e: Vec<f64> = [20.0, 40.0]
                    .iter()
                    .map(|n| {
                        let p = json!({ "order": order });
                        let (u, steps, _) = make()
                            .integrate::<Bdf>(p, vec![u0.clone()], 1.0, 1.0 / n)
                            .unwrap();
                        assert_eq!(steps, *n as usize);
                        (u[0][0] - exact).abs()
                    })
                    .collect();
                let rate = (e[0] / e[1]).log2();
                assert!((rate - order as f64).abs() < 0.1, "order {order}: {rate}");
            }
        }
    }

    #[test]
    fn adaptive_steps_meet_the_tolerance() {
        for order in [1, 2] {
            let mut errors = vec![];
            let mut counts = vec![];
            for rtol in [1e-3, 1e-5] {
                let set = json!({"order": order, "adaptive": true, "rtol": rtol, "atol": 0});
                let mut s = square();
                // dt0 far too large on purpose.
                let (u, n, rejected) = s.integrate::<Bdf>(set, vec![vec![1.0]], 10.0, 5.0).unwrap();
                assert!(rejected > 0);
                errors.push((u[0][0] * 11.0 - 1.0).abs());
                counts.push(n);
            }
            // With the error per step held to the tolerance, the error at
            // the end falls like tolerance^(p / (p + 1)).
            let p = order as f64;
            let gain = errors[0] / errors[1];
            let want = 100f64.powf(p / (p + 1.0));
            assert!(errors[0] < 0.05 && gain > 0.6 * want, "{order}: {errors:?}");
            // Steps grow like tolerance^(-1 / (order + 1)).
            let growth = counts[1] as f64 / counts[0] as f64;
            let want = 100f64.powf(1.0 / (p + 1.0));
            assert!(growth > 0.5 * want && growth < 1.6 * want, "{counts:?}");
        }
    }

    #[test]
    fn steps_end_on_output_times_unless_told_not_to() {
        for (output, taken) in [("exact", 0.05), ("grid", 0.1)] {
            let mut s = decay();
            let mut m = Loaded::<Bdf>::new(json!({ "output": output })).unwrap();
            let sys = s.time_system();
            m.run("init", json!({}), vec![("system", sys)]).unwrap();
            let p = json!({"t": 0.0, "dt": 0.1, "t_next_output": 0.05, "t_end": 1.0});
            let (_, r) = s.step(&mut m, p, &[vec![1.0, 1.0]]).unwrap();
            assert_eq!(r["dt_taken"], taken);
            assert_eq!(r["dt_next"], 0.1);
        }
    }

    #[test]
    fn a_linear_step_is_one_solve() {
        let mut s = decay();
        let p = json!({"order": 2});
        s.integrate::<Bdf>(p, vec![vec![1.0, 1.0]], 1.0, 0.1)
            .unwrap();
        assert_eq!(s.solves, 10);
        assert_eq!(s.history.len(), 1);
    }

    #[test]
    fn atol_has_the_unit_of_the_field() {
        assert!(Loaded::<Bdf>::new(json!({"atol": "small"})).is_err());
        let p = json!({"adaptive": true, "atol": "1e-3 K"});
        let mut m = Loaded::<Bdf>::new(p).unwrap();
        let system = |u: &str| {
            let meta = json!({"atoms": [{"order": 1, "matrix": "M"}], "densities": [], "max_order": 1,
                "classical": true, "field_split": [{"field": "T", "start": 0, "size": 1, "units": u}]});
            vec![("system", Out::new("TimeSystem", meta))]
        };
        m.run("init", json!({}), system("K")).unwrap();
        let e = m.run("init", json!({}), system("m")).unwrap_err();
        assert_eq!(e.code.as_str(), codes::UNITS_MISMATCH.0);
    }

    #[test]
    fn a_cancelled_call_ends() {
        let mut m = Loaded::<Bdf>::new(json!({})).unwrap();
        let mut s = square();
        let system = vec![("system", s.time_system())];
        m.run("init", json!({"t0": 0.0, "t_end": 1.0}), system)
            .unwrap();
        m.cancelled = true;
        let p = json!({"t": 0.0, "dt": 0.1, "t_next_output": 1.0, "t_end": 1.0});
        let e = s.step(&mut m, p, &[vec![1.0]]);
        assert_eq!(e.unwrap_err().code.as_str(), "runtime.cancelled");
    }

    #[test]
    fn a_step_too_small_to_matter_is_given_up() {
        let s = Step {
            t: 1.0,
            wanted: 1e-15,
            dt: 1e-15,
        };
        assert!(s.reject(1e-10, "why").is_ok());
        let e = s.reject(1e-17, "Newton did not converge").unwrap_err();
        assert_eq!(e.code.as_str(), codes::INTEGRATOR_STEP_FAILED.as_str());
        assert!(e.message.contains("Newton"), "{e:?}");
    }
}

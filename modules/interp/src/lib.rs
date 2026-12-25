//! `fem.ref.interp`: the solution at an output time between two steps, by
//! cubic Hermite interpolation (hook `output.interpolate`, D-145).
//!
//! The cubic has the values and the time derivatives of both ends of the
//! step. For problems of second order the state has the derivatives. For
//! others the slope at a step is that of the cubic through this step and up
//! to three before it, for steps of any size. It uses nothing that comes
//! later, so the intervals on both sides of a step find the same slope and
//! the output has no kinks. That takes five states: four for the slope at
//! the older end of the step, and the newer end.
//!
//! The first step of a problem of first order has no such past; it gets the
//! line.

// Module errors are ErrorObjects, the wire type (D-096).
#![allow(clippy::result_large_err)]

use fem_module_rt::{Cx, Module, Out, Reply, Res, bad_param, codes, fail, no_operation};
use serde_json::Value;

/// The states behind a slope.
const FIT: usize = 4;

/// The module.
#[derive(Debug, Default)]
pub struct Interp {
    monotone: bool,
}

/// How much each value counts in the slope at `x[0]` of the polynomial
/// through the values at `x`.
fn slope_weights(x: &[f64]) -> Vec<f64> {
    // 1 / prod (x[j] - x[l]), the barycentric weights.
    let w = |j: usize| -> f64 {
        let others = x.iter().enumerate().filter(|(l, _)| *l != j);
        1.0 / others.map(|(_, y)| x[j] - y).product::<f64>()
    };
    let mut c: Vec<f64> = (0..x.len())
        .map(|j| match j {
            0 => 0.0,
            _ => w(j) / w(0) / (x[0] - x[j]),
        })
        .collect();
    c[0] = -c.iter().sum::<f64>();
    c
}

/// The slope at state `k` (0 is the newest), as weights of all states.
fn fit(times: &[f64], k: usize) -> Vec<f64> {
    let mut all = vec![0.0; times.len()];
    let to = times.len().min(k + FIT);
    if to - k > 1 {
        all[k..to].copy_from_slice(&slope_weights(&times[k..to]));
    } else {
        // The start: nothing before it, so the line to the next step.
        let c = 1.0 / (times[k - 1] - times[k]);
        (all[k - 1], all[k]) = (c, -c);
    }
    all
}

/// `slope` times the step, no longer against the change `d` over the step
/// and not steeper than 3 of it: then the cubic stays between its ends
/// (Fritsch and Carlson 1980).
fn limited(slope: f64, d: f64) -> f64 {
    match slope * d <= 0.0 {
        true => 0.0,
        false => slope.signum() * slope.abs().min(3.0 * d.abs()),
    }
}

impl Interp {
    /// The solution at `t`, from the states and their rates, newest first.
    fn at(&self, t: f64, times: &[f64], state: &[&[f64]], rate: &[&[f64]]) -> Vec<f64> {
        let h = times[0] - times[1];
        let s = (t - times[1]) / h;
        let v = 1.0 - s;
        // Of the values and of h times the slopes, at the new and the old end.
        let value = [s * s * (1.0 + 2.0 * v), v * v * (1.0 + 2.0 * s)];
        let slope = [-s * s * v, s * v * v];
        // Every slope as a sum of vectors with weights.
        let sums: Vec<Vec<(f64, &[f64])>> = (0..2)
            .map(|k| match rate.get(k) {
                Some(r) => vec![(h, *r)],
                None => {
                    let c = fit(times, k).into_iter().map(|c| c * h);
                    c.zip(state.iter().copied())
                        .filter(|(c, _)| *c != 0.0)
                        .collect()
                }
            })
            .collect();
        (0..state[0].len())
            .map(|i| {
                let (new, old) = (state[0][i], state[1][i]);
                let mut u = value[0] * new + value[1] * old;
                for (sum, by) in sums.iter().zip(slope) {
                    let mut m: f64 = sum.iter().map(|(c, x)| c * x[i]).sum();
                    if self.monotone {
                        m = limited(m, new - old);
                    }
                    u += by * m;
                }
                u
            })
            .collect()
    }
}

/// The vectors of a list port, `values`, `values[1]`, ...
fn vectors<'a>(cx: &Cx<'a>, port: &str, n: usize) -> Res<Vec<&'a [f64]>> {
    (0..n)
        .map(|k| match k {
            0 => cx.input(port)?.f64("values"),
            _ => cx.input(&format!("{port}[{k}]"))?.f64("values"),
        })
        .collect()
}

impl Module for Interp {
    fn configure(&mut self, params: &Value) -> Res<()> {
        self.monotone = match params["slopes"].as_str() {
            None if params["slopes"].is_null() => false,
            Some("fit") => false,
            Some("monotone") => true,
            _ => return Err(bad_param("slopes", "\"fit\" or \"monotone\"")),
        };
        Ok(())
    }

    fn run(&mut self, operation: &str, cx: &mut Cx<'_>) -> Res<Reply> {
        if operation != "output.interpolate" {
            return Err(no_operation(operation));
        }
        let times: Vec<f64> = cx.param("times").as_array().map_or(vec![], |a| {
            a.iter().map(|t| t.as_f64().unwrap_or(f64::NAN)).collect()
        });
        let t = cx.number("t")?;
        if cx.number("valid")? != times.len() as f64 {
            return Err(bad_param("valid", "the number of times"));
        }
        let falls = times.windows(2).all(|w| w[0] > w[1]);
        if times.len() < 2 || !falls || !(times[1]..=times[0]).contains(&t) {
            let m = format!(
                "times must hold two or more numbers, the newest first, with t = {t} between the first two; they are {times:?}"
            );
            return Err(fail(codes::SCHEMA_INVALID, m));
        }
        let state = vectors(cx, "values", times.len())?;
        let rate = match cx.input_opt("rates") {
            Some(_) => vectors(cx, "rates", 2)?,
            None => vec![],
        };
        let n = state[0].len();
        if state.iter().chain(&rate).any(|v| v.len() != n) {
            let m = "the values and rates have different sizes";
            return Err(fail(codes::HOST_PORT_TYPE, m));
        }
        let u = Out::vector(self.at(t, &times, &state, &rate));
        Ok(Reply::new().output("u", u))
    }
}

fem_module_rt::export_module!(Interp);

#[cfg(test)]
mod tests {
    use super::*;

    /// `u` between the two newest of these times, from their values.
    fn between(u: impl Fn(f64) -> f64, times: &[f64], s: f64, monotone: bool) -> f64 {
        let t = times[1] + s * (times[0] - times[1]);
        let values: Vec<[f64; 1]> = times.iter().map(|t| [u(*t)]).collect();
        let state: Vec<&[f64]> = values.iter().map(|v| v.as_slice()).collect();
        Interp { monotone }.at(t, times, &state, &[])[0]
    }

    const UNEVEN: [f64; 5] = [2.0, 1.6, 1.5, 0.9, 0.2];

    #[test]
    fn cubics_come_out_exactly_for_steps_of_any_size() {
        let cubic = |t: f64| 1.0 - t + 2.0 * t * t - 0.5 * t.powi(3);
        for s in [0.0, 0.1, 0.5, 0.9, 1.0] {
            let t = 1.6 + 0.4 * s;
            let got = between(cubic, &UNEVEN, s, false);
            assert!((got - cubic(t)).abs() < 1e-12, "{s}: {got}");
        }
        // Three states: a parabola at the new end, a line at the start.
        let line = |t: f64| 3.0 * t - 1.0;
        for n in 2..5 {
            let got = between(line, &UNEVEN[..n], 0.3, false);
            assert!((got - line(1.72)).abs() < 1e-12, "{n}: {got}");
        }
    }

    #[test]
    fn both_sides_of_a_step_have_the_same_slope() {
        let times: Vec<f64> = vec![2.3, 2.0, 1.6, 1.5, 0.9, 0.2, 0.0];
        for first in 0..times.len() - 2 {
            let newer: Vec<f64> = times[first..].iter().copied().take(5).collect();
            let older: Vec<f64> = times[first + 1..].iter().copied().take(5).collect();
            let e = 1e-7;
            let h = (newer[0] - newer[1], older[0] - older[1]);
            let u = |t: f64| (3.0 * t).sin();
            let at = u(newer[1]);
            let after = (between(u, &newer, e / h.0, false) - at) / e;
            let before = (at - between(u, &older, 1.0 - e / h.1, false)) / e;
            assert!((after - before).abs() < 1e-5, "{first}: {before} {after}");
        }
    }

    #[test]
    fn the_error_falls_with_the_fourth_power_of_the_step() {
        let u = |t: f64| (2.0 * t).cos();
        let worst = |h: f64| {
            let times: Vec<f64> = (0..5).map(|k| 1.0 - k as f64 * h).collect();
            (1..10)
                .map(|k| {
                    let s = f64::from(k) / 10.0;
                    (between(u, &times, s, false) - u(times[1] + s * h)).abs()
                })
                .fold(0.0, f64::max)
        };
        let order = (worst(0.02) / worst(0.01)).log2();
        assert!((3.8..4.2).contains(&order), "{order}");
    }

    #[test]
    fn monotone_slopes_do_not_swing_past_a_jump() {
        let jump = |t: f64| if t > 1.55 { 1.0 } else { 0.0 };
        let swing = |monotone| {
            let all = (0..=20).map(|k| between(jump, &UNEVEN, f64::from(k) / 20.0, monotone));
            all.fold(0.0f64, |m, u| m.max(u - 1.0).max(-u))
        };
        assert!(swing(false) > 0.01, "{}", swing(false));
        assert!(swing(true) < 1e-14, "{}", swing(true));
    }

    #[test]
    fn rates_of_the_state_take_the_place_of_the_fit() {
        let (u, r) = (|t: f64| t.powi(3), |t: f64| 3.0 * t * t);
        let (a, b, c, d) = ([u(2.0)], [u(1.0)], [r(2.0)], [r(1.0)]);
        let got = Interp::default().at(1.5, &[2.0, 1.0], &[&a, &b], &[&c, &d]);
        assert!((got[0] - u(1.5)).abs() < 1e-14, "{got:?}");
    }
}

//! What a run checks of its own steps (D-137, D-141). Every new state is
//! looked at for numbers that are not finite and for the pattern of a time
//! step that is too large; only when a step failed is it made again, with
//! every result on the way looked at, to say who gave the first bad number.

use fem_host::{CallOutput, InstanceId};
use fem_plan::load::Validate;

use fem_schema::words::number;
use super::solve::no_loop;
use super::*;

/// How many entries of a state stand for all of them.
const SAMPLE: usize = 1 << 16;
/// So many steps in a row must turn around and grow.
const TURNS: u32 = 8;
/// And the change per step must grow by so much on the way.
const BLOWN: f64 = 1e3;
/// At the end of a run fewer turns are enough for a warning.
const LAST_TURNS: u32 = 3;
/// Growth per step that may still end by itself.
const SLOW: f64 = 1.002;

/// The changes per step so far.
///
/// An explicit integrator above its limit multiplies the fastest mode with a
/// number below -1 in every step, so the change per step points the other
/// way each time and grows. No smooth solution does that for long, however
/// fast it grows.
#[derive(Default)]
pub(super) struct Trend {
    /// The last change, at the sampled entries.
    change: Vec<f64>,
    size: f64,
    dt: f64,
    turns: u32,
    /// The largest change up to when the turning began.
    from: f64,
    /// Growth of the change in the last step.
    growth: f64,
    /// Fewer turns than [`TURNS`], but nothing better came after them.
    suspect: Option<Suspect>,
}

/// What the end of a run is told of a blow-up that has only begun.
#[derive(Clone, Copy)]
pub(super) struct Suspect {
    turns: u32,
    /// The change per step against that before it turned.
    times: f64,
    growth: f64,
    dt: f64,
}

impl Trend {
    /// Takes the step from `old` to `new`; true when it blows up.
    fn step(&mut self, old: &[f64], new: &[f64], dt: f64) -> bool {
        let stride = old.len() / SAMPLE + 1;
        let pairs = old.iter().zip(new).step_by(stride);
        let change: Vec<f64> = pairs.map(|(a, b)| b - a).collect();
        let size = change.iter().map(|x| x * x).sum::<f64>().sqrt();
        let both = change.iter().zip(&self.change);
        let dot: f64 = both.map(|(a, b)| a * b).sum();
        let same = (dt - self.dt).abs() <= 1e-6 * dt;
        let turned = dot < -0.5 * size * self.size && same;
        // The last step is often a shorter one, and says nothing new.
        if same || size < self.size {
            self.suspect = None;
        }
        if turned && size > self.size {
            self.turns += 1;
            self.growth = size / self.size;
        } else {
            self.turns = 0;
            self.from = self.from.max(size);
        }
        (self.change, self.size, self.dt) = (change, size, dt);
        if self.turns >= LAST_TURNS && self.growth > SLOW && size > BLOWN * self.from {
            self.suspect = Some(Suspect {
                turns: self.turns,
                times: size / self.from.max(f64::MIN_POSITIVE),
                growth: self.growth,
                dt,
            });
        }
        // Just below the limit the change grows too for a while, but ever less.
        self.turns >= TURNS && self.growth > SLOW && size > BLOWN * self.from
    }

    /// The largest stable step, from how fast the fastest mode grows. For
    /// `u'' = -w^2 u` with central differences its factor `-g` obeys
    /// `g + 1/g = (w dt)^2 - 2`, and the limit is `w dt = 2`; for `u' = -k u`
    /// with forward Euler `g = k dt - 1`, and the limit is `k dt = 2`.
    fn stable(dt: f64, g: f64, order: f64) -> f64 {
        match order > 1.0 {
            true => 2.0 * dt / (2.0 + g + 1.0 / g).sqrt(),
            false => 2.0 * dt / (1.0 + g),
        }
    }
}

/// The two closest nodes of a cell, over all cells.
fn smallest_edge(mesh: &Mesh) -> Option<f64> {
    let x = mesh.points().to_vec::<f64>().ok()?;
    let at = |n: i32| -> [f64; 3] {
        let k = 3 * n as usize;
        [x[k], x[k + 1], x[k + 2]]
    };
    let mut least = f64::INFINITY;
    let seen = mesh.for_each_cell(|_, _, nodes| {
        for (i, a) in nodes.iter().enumerate() {
            for b in &nodes[..i] {
                let (a, b) = (at(*a), at(*b));
                let d: f64 = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum();
                least = least.min(d);
            }
        }
    });
    seen.ok()?;
    Some(least.sqrt()).filter(|d| d.is_finite())
}

/// Whether an error, or one that led to it, is about a number that is not
/// finite.
fn about_nonfinite(e: &ErrorObject) -> bool {
    let all = std::iter::successors(Some(e), |e| e.cause.as_deref());
    let codes = [codes::ASSEMBLY_NONFINITE, codes::STEP_NONFINITE];
    all.into_iter()
        .any(|e| codes.iter().any(|c| c.as_str() == e.code.as_str()))
}

impl Run {
    pub(super) fn validates(&self, level: Validate) -> bool {
        self.problem.settings.validate >= level
    }

    /// The state a step gave is finite.
    pub(super) fn finite_step(&self, out: &CallOutput, m: &SlotUse, t: f64) -> Res<()> {
        if !self.validates(Validate::Basic) {
            return Ok(());
        }
        for (port, o) in out
            .outputs
            .iter()
            .filter(|(p, _)| p.starts_with("state_new"))
        {
            // A wrong object has its own message later.
            let v = fem_assembly::vector_from_pxf(o).unwrap_or_default();
            if let Some(k) = v.iter().position(|x| !x.is_finite()) {
                let e = format!(
                    "the step of {} from t = {} gave {} in {port}[{k}]",
                    m.record.label(),
                    short(t),
                    v[k]
                );
                let mut e = ErrorObject::new(codes::STEP_NONFINITE, e).with_detail("t", t);
                if v.iter().all(|x| x.is_nan()) {
                    // As the SDKs hand an output out.
                    e = e.with_hint(format!(
                        "every entry of {port} is NaN: was it never filled?"
                    ));
                }
                return Err(blame_on(e, m));
            }
        }
        Ok(())
    }

    /// Makes a step that failed for good once more, to find the first
    /// result that is not finite, and says so in the error.
    pub(super) fn first_nonfinite(
        &mut self,
        id: InstanceId,
        spec: CallSpec,
        e: ErrorObject,
    ) -> ErrorObject {
        if !about_nonfinite(&e) || !self.validates(Validate::Basic) {
            return e;
        }
        let Ok(stage) = self.eng.store().begin_step() else {
            return e;
        };
        self.host.watch();
        let _ = self.host.call(id, spec);
        self.discard(stage);
        let Some(first) = self.host.watched() else {
            return e;
        };
        let was = e.hint.clone().map(|h| format!("\n{h}")).unwrap_or_default();
        e.with_detail("first", first.clone())
            .with_hint(format!("the first number that is not finite: {first}{was}"))
    }

    /// When an integral was not finite: which coefficient is the reason, and
    /// where, or that none is.
    pub(super) fn bad_coefficient(&self, e: ErrorObject) -> ErrorObject {
        let all = std::iter::successors(Some(&e), |e| e.cause.as_deref());
        let mut codes = all.map(|e| e.code.as_str());
        if !codes.any(|c| c == codes::ASSEMBLY_NONFINITE.as_str()) {
            return e;
        }
        let Ok(mesh) = self.eng.system().map(|s| s.mesh.clone()) else {
            return e;
        };
        let mut times = vec![self.t];
        times.extend(self.time.as_ref().map(|l| l.t + l.dt));
        if let Some(found) = self.coefficient_at(&mesh, &times) {
            // A mistake in the problem file, not a failure of the kernel.
            return ErrorObject::new(codes::PLAN_BAD_VALUE, found)
                .with_stage("solve")
                .with_hint("change its `expr` so that it is finite everywhere in the mesh and at all times")
                .with_cause(e);
        }
        let say = "every coefficient is finite, so it comes from the state: look for a logarithm, a root, a power or a division in the form that cannot take the values of the unknowns";
        let was = e.hint.clone().map(|h| format!("\n{h}")).unwrap_or_default();
        e.with_hint(format!("{say}{was}"))
    }

    /// The first coefficient with a value that is not finite inside a cell.
    fn coefficient_at(&self, mesh: &Mesh, times: &[f64]) -> Option<String> {
        let x = mesh.points().to_vec::<f64>().ok()?;
        let gdim = mesh.gdim as usize;
        let coeffs = &self.forms.coeffs;
        let mut found = None;
        let mut look = |at: [f64; 3]| {
            if found.is_some() {
                return;
            }
            for (name, (_, v)) in coeffs {
                for t in times {
                    let bad = v.iter().map(|v| v.at(&at, *t)).find(|x| !x.is_finite());
                    if let Some(b) = bad {
                        found = Some(format!(
                            "the coefficient {name} is {b} at x = {:.4?}, t = {}",
                            &at[..gdim],
                            short(*t)
                        ));
                        return;
                    }
                }
            }
        };
        let seen = mesh.for_each_cell(|_, _, nodes| {
            let node = |n: &i32, k: usize| x[3 * *n as usize + k];
            let mean = |k| nodes.iter().map(|n| node(n, k)).sum::<f64>() / nodes.len() as f64;
            let c = [mean(0), mean(1), mean(2)];
            look(c);
            // Near the corners, but inside, as the points of a rule are.
            for n in nodes {
                look([0, 1, 2].map(|k| 0.9 * node(n, k) + 0.1 * c[k]));
            }
        });
        seen.ok()?;
        found
    }

    /// Looks at an accepted step: `step.unstable` when it blows up.
    pub(super) fn steady(
        &mut self,
        m: &SlotUse,
        old: &[f64],
        new: &[f64],
        t: f64,
        dt: f64,
    ) -> Res<()> {
        if !self.validates(Validate::Basic) {
            return Ok(());
        }
        let order = self.forms.max_order;
        let l = self.time.as_mut().ok_or_else(no_loop)?;
        if !l.trend.step(old, new, dt) {
            return Ok(());
        }
        let (stable, growth) = (
            Trend::stable(l.trend.dt, l.trend.growth, order),
            l.trend.growth,
        );
        let mesh = self.eng.system().ok().map(|s| s.mesh.clone());
        let edge = mesh.as_deref().and_then(smallest_edge);
        let e = format!(
            "the solution blows up at t = {}; the change per step turns around and grows {growth:.1} times in every step, as it does when dt is above the limit of {}",
            short(t),
            m.record.label()
        );
        let mut hint = format!(
            "take dt0 below about {:.2e} (it is {dt}), or an implicit integrator",
            0.95 * stable
        );
        let mut e = ErrorObject::new(codes::STEP_UNSTABLE, e)
            .with_detail("t", t)
            .with_detail("dt", dt)
            .with_detail("dt_stable", stable)
            .with_detail("growth", growth);
        if let Some(h) = edge {
            hint += &format!(
                "\nthe limit goes with the smallest cell, where two nodes are {h:.2e} apart"
            );
            e = e.with_detail("smallest_cell", h);
        }
        Err(blame_on(e.with_hint(hint), m))
    }

    /// Looks once more when the last step is done: a short run ends before
    /// [`Run::steady`] can be sure.
    pub(super) fn steady_end(&mut self) -> Res<()> {
        let l = self.time.as_ref().ok_or_else(no_loop)?;
        let Some(x) = l.trend.suspect.filter(|_| self.validates(Validate::Basic)) else {
            return Ok(());
        };
        let stable = Trend::stable(x.dt, x.growth, self.forms.max_order);
        let m = format!(
            "the solution seems to blow up: at the end the change per step turned around {} times in a row and became {:.0e} times what it was",
            x.turns, x.times
        );
        let w = ErrorObject::new(warnings::STEP_SUSPECT, m).with_stage("solve");
        self.host.warn(w.with_hint(format!(
            "do not trust this result; take dt0 below about {:.2e} (it is {}), or an implicit integrator",
            0.95 * stable,
            x.dt
        )));
        Ok(())
    }

    /// With `--validate strict`: compiled kernels against the reference
    /// evaluator on some cells, at a solution of the run.
    pub(super) fn compare_kernels(&mut self, u: &[f64], t: f64) -> Res<()> {
        if self.pipe.form_compiler.is_none() || !self.validates(Validate::Strict) {
            return Ok(());
        }
        let (sys, u) = (self.eng.system()?, u.to_vec());
        let (n, worst) = self.eng.par("compare_kernels", move |ctx| {
            sys.compare_compiled(ctx, &u, t)
        })?;
        let seen = self.stats.get("compared_cells").and_then(Value::as_u64);
        self.stats
            .insert("compared_cells", json!(seen.unwrap_or(0) + n as u64));
        match worst {
            None => Ok(()),
            Some(m) => Err(ErrorObject::new(codes::FORM_KERNEL_MISMATCH, m).with_stage("solve")),
        }
    }
}

fn blame_on(e: ErrorObject, m: &SlotUse) -> ErrorObject {
    e.with_module(m.record.id.as_str()).with_stage("solve")
}

/// A time as people write it: 0.72, not 0.7200000000000002.
fn short(t: f64) -> String {
    number(format!("{t:.8e}").parse().unwrap_or(t))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `u'' = -w^2 u` by central differences.
    fn oscillator(w_dt: f64, steps: usize) -> Option<(usize, f64)> {
        let (mut trend, mut old, mut new) = (Trend::default(), 1.0, 1.0 - 0.5 * w_dt * w_dt);
        for k in 0..steps {
            let next = 2.0 * new - old - w_dt * w_dt * new;
            (old, new) = (new, next);
            if trend.step(&[old], &[new], 0.1) {
                return Some((k, Trend::stable(trend.dt, trend.growth, 2.0)));
            }
        }
        None
    }

    #[test]
    fn a_step_above_the_limit_is_seen_and_the_limit_told() {
        for w_dt in [2.1, 2.5, 4.0] {
            let (_, dt) = oscillator(w_dt, 500).expect("it blows up");
            // dt = 0.1, so w = w_dt / 0.1 and the limit is 2 / w.
            let limit = 0.2 / w_dt;
            assert!((dt / limit - 1.0).abs() < 1e-3, "{w_dt}: {dt} for {limit}");
        }
        for w_dt in [0.1, 1.0, 1.9, 1.999] {
            assert!(oscillator(w_dt, 5000).is_none(), "{w_dt}");
        }
        // Forward Euler for u' = -k u with k dt = 3.
        let (mut trend, mut u) = (Trend::default(), 1.0);
        let seen = (0..50).any(|_| {
            let new = -2.0 * u;
            let seen = trend.step(&[u], &[new], 0.3);
            u = new;
            seen
        });
        assert!(seen && (Trend::stable(trend.dt, trend.growth, 1.0) - 0.2).abs() < 1e-12);
    }

    #[test]
    fn a_solution_that_really_grows_is_left_alone() {
        let (mut trend, mut u) = (Trend::default(), 1e-30);
        for _ in 0..200 {
            assert!(!trend.step(&[u, 0.0], &[3.0 * u, 0.0], 0.1));
            u *= 3.0;
        }
    }
}

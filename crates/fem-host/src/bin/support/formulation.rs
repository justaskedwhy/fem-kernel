//! Formulation modules (D-134): element matrices and vectors written out by
//! hand for the equations of some examples. The module id picks one.

use fem_pxf::types;
use fem_shm::Allocator;
use fem_units::Unit;
use serde_json::json;

use super::pipeline::{Call, Make, Outs};
use super::{Res, fail};

type M2 = [[f64; 2]; 2];

/// The functions of one field on one side of the facet, or in the cell.
struct Basis {
    n: usize,
    block: usize,
    values: Vec<f64>,
    derivs: Vec<f64>,
}

/// One side: basis of the test and the trial field, and dxi/dx.
struct Side {
    at: &'static str,
    test: Basis,
    trial: Option<Basis>,
    jinv: Vec<f64>,
}

/// One function at one quadrature point.
#[derive(Copy, Clone)]
struct Fun {
    /// Component.
    c: usize,
    v: f64,
    g: [f64; 2],
    /// 1 on the '+' side, -1 on the other.
    side: f64,
}

struct Block<'a> {
    c: &'a Call<'a>,
    nc: usize,
    nq: usize,
    sides: Vec<Side>,
    /// Weight times measure.
    dx: Vec<f64>,
}

fn basis(c: &Call<'_>, at: &str, arg: &serde_json::Value) -> Res<Basis> {
    let f = arg["field"].as_str().unwrap_or_default();
    let values = c.input("block")?.get(&format!("{at}basis/{f}/values"));
    Ok(Basis {
        n: values.ok_or_else(|| fail("no basis"))?.shape()[1],
        block: arg["block_size"].as_u64().unwrap_or(1) as usize,
        values: c.numbers("block", &format!("{at}basis/{f}/values"))?,
        derivs: c.numbers("block", &format!("{at}basis/{f}/derivs"))?,
    })
}

impl<'a> Block<'a> {
    fn new(c: &'a Call<'a>) -> Res<Block<'a>> {
        let o = c.input("block")?;
        let args = &o.meta()["arguments"];
        let mut sides = Vec::new();
        for at in ["", "minus/"] {
            if o.get(&format!("{at}cells")).is_none() {
                continue;
            }
            sides.push(Side {
                at,
                test: basis(c, at, &args[0])?,
                trial: args.get(1).map(|a| basis(c, at, a)).transpose()?,
                jinv: c.numbers("block", &format!("{at}jinv"))?,
            });
        }
        let w = c.numbers("block", "weights")?;
        let detj = c.numbers("block", "detj")?;
        let nq = w.len();
        Ok(Block {
            c,
            nc: detj.len() / nq,
            nq,
            sides,
            dx: detj
                .iter()
                .enumerate()
                .map(|(k, d)| d * w[k % nq])
                .collect(),
        })
    }

    /// The test or trial functions at a point, in the order of the dofs.
    fn functions(&self, trial: bool, p: usize) -> Vec<Fun> {
        let q = p % self.nq;
        let mut out = Vec::new();
        for (s, side) in self.sides.iter().zip([1.0, -1.0]).map(|(a, b)| (b, a)) {
            let b = match (&side.trial, trial) {
                (Some(t), true) => t,
                _ => &side.test,
            };
            for i in 0..b.n {
                let d = &b.derivs[(q * b.n + i) * 2..][..2];
                let j = &side.jinv[p * 4..][..4];
                let g = [d[0] * j[0] + d[1] * j[2], d[0] * j[1] + d[1] * j[3]];
                let v = b.values[q * b.n + i];
                out.extend((0..b.block).map(|c| Fun { c, v, g, side: s }));
            }
        }
        out
    }

    /// A coefficient: `what` is `values` or `grads`.
    fn coefficient(&self, name: &str, what: &str) -> Res<Vec<f64>> {
        self.c
            .numbers("block", &format!("coefficients/{name}/{what}"))
    }

    /// `sum over the points of f(p, test function) dx`.
    fn vector(&self, f: impl Fn(usize, Fun) -> f64) -> Vec<f64> {
        let n: usize = self.sides.iter().map(|s| s.test.n * s.test.block).sum();
        let mut out = vec![0.0; self.nc * n];
        for (p, dx) in self.dx.iter().enumerate() {
            let row = &mut out[p / self.nq * n..][..n];
            for (o, v) in row.iter_mut().zip(self.functions(false, p)) {
                *o += dx * f(p, v);
            }
        }
        out
    }

    /// The same with a trial function too.
    fn matrix(&self, f: impl Fn(usize, Fun, Fun) -> f64) -> Vec<f64> {
        let of = |b: Option<&Basis>| b.map_or(0, |b| b.n * b.block);
        let n: usize = self.sides.iter().map(|s| of(Some(&s.test))).sum();
        let m: usize = self.sides.iter().map(|s| of(s.trial.as_ref())).sum();
        let mut out = vec![0.0; self.nc * n * m];
        for (p, dx) in self.dx.iter().enumerate() {
            let cell = &mut out[p / self.nq * n * m..][..n * m];
            let trial = self.functions(true, p);
            for (row, v) in cell.chunks_mut(m).zip(self.functions(false, p)) {
                for (o, u) in row.iter_mut().zip(&trial) {
                    *o += dx * f(p, *u, v);
                }
            }
        }
        out
    }
}

/// Answers `local`, `local_facets` and `action`.
pub fn run(a: &Allocator, c: &Call<'_>) -> Res<(serde_json::Value, Outs)> {
    if c.op == "assemble" {
        return whole(a, c);
    }
    let b = Block::new(c)?;
    let meta = c.input("block")?.meta();
    if meta["out"] == "qp_state" && c.module == "test.counter" {
        return counted(a, &b);
    }
    if c.module == "test.long" {
        let new = long(&b)?;
        if meta["out"] == "qp_state" {
            let o = Make::new::<types::Field>(a, json!({"location": "qp", "name": "m"}));
            let shape = [b.nc, b.nq, new.len() / b.nc / b.nq];
            let o = o.f64("values", &shape, Unit::ONE, &new).done();
            return Ok((json!({}), vec![("qp_state".into(), o)]));
        }
    }
    let matrix = meta["out"] == "matrix";
    let name = |k: usize| meta["arguments"][k]["field"].as_str().unwrap_or_default();
    let mut values = match (c.module, c.op) {
        ("test.neo_hooke", _) => Some(neo_hooke(&b, matrix)?),
        ("test.stokes", "local") => stokes(&b, matrix, name(0), name(1))?,
        ("test.stokes", _) if !matrix && name(0) == "u" => {
            // The traction on the right side.
            let (g, n) = (b.coefficient("g", "values")?, c.numbers("block", "normal")?);
            let right = |p: usize| n[p * 2] > 0.5;
            Some(b.vector(|p, v| if right(p) { -g[p * 2 + v.c] * v.v } else { 0.0 }))
        }
        ("test.dg", op) => Some(dg(&b, matrix, op == "local_facets")?),
        ("test.counter", _) => Some(counter(&b, matrix, meta["term"] == "dt")?),
        ("test.long", _) => Some(heat(&b, matrix, false)?),
        (m, _) if m.starts_with("test.heat") => Some(heat(&b, matrix, meta["term"] == "dt")?),
        _ => None,
    };
    let bad = c.params["config"]["bad"].as_str().unwrap_or_default();
    if bad == "no_matrix" && matrix {
        values = None;
    }
    let mut vector = !matrix;
    if c.op == "action" {
        let u = c.numbers("u", "values")?;
        let scale = c.params["config"]["action"].as_f64().unwrap_or(1.0);
        let m = values.unwrap_or_default();
        let (rows, cols) = (m.len() / u.len(), u.len() / b.nc);
        let dot = |r: usize| -> f64 {
            let x = &u[r / rows * cols..][..cols];
            x.iter().zip(&m[r * cols..]).map(|(x, m)| x * m).sum()
        };
        values = Some((0..rows * b.nc).map(|r| scale * dot(r)).collect());
        vector = true;
    }
    let Some(mut v) = values else {
        return Ok((json!({}), vec![]));
    };
    match bad {
        "nan" => v[0] = f64::NAN,
        "not_symmetric" if matrix => v[1] += 1.0,
        "size" => v.truncate(b.nc),
        _ => {}
    }
    let rows = b
        .sides
        .iter()
        .map(|s| s.test.n * s.test.block)
        .sum::<usize>();
    let rows = if bad == "size" { 1 } else { rows };
    let meta = json!({"cell_block": meta["cell_block"]});
    let one = Unit::ONE;
    let (port, o) = if vector {
        let o = Make::new::<types::LocalVectors>(a, meta).f64("values", &[b.nc, rows], one, &v);
        ("vectors", o)
    } else {
        let shape = [b.nc, rows, v.len() / b.nc / rows];
        let o = Make::new::<types::LocalMatrices>(a, meta).f64("values", &shape, one, &v);
        ("matrices", o)
    };
    Ok((json!({}), vec![(port.into(), o.done())]))
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// E10: P = mu (F - F^-T) + lambda ln(J) F^-T, with its own derivative.
fn neo_hooke(b: &Block<'_>, matrix: bool) -> Res<Vec<f64>> {
    let get = |n: &str| b.coefficient(n, "values");
    let (mu, la, grad) = (get("mu")?, get("lambda")?, b.coefficient("u", "grads")?);
    // F^-T and ln J.
    let state = |p: usize| -> (M2, M2, f64) {
        let g = &grad[p * 4..][..4];
        let f = [[1.0 + g[0], g[1]], [g[2], 1.0 + g[3]]];
        let j = f[0][0] * f[1][1] - f[0][1] * f[1][0];
        let t = [[f[1][1] / j, -f[1][0] / j], [-f[0][1] / j, f[0][0] / j]];
        (f, t, j.ln())
    };
    if matrix {
        return Ok(b.matrix(|p, u, v| {
            let (_, t, lnj) = state(p);
            // dF has the row u.g in row u.c; the test gradient likewise.
            let same = if u.c == v.c { dot(u.g, v.g) } else { 0.0 };
            let cross = dot(t[u.c], v.g) * dot(t[v.c], u.g);
            let trace = dot(t[u.c], u.g) * dot(t[v.c], v.g);
            mu[p] * same + (mu[p] - la[p] * lnj) * cross + la[p] * trace
        }));
    }
    let (c, dphi, hc, lap) = (get("c")?, get("dphi")?, get("hc")?, get("lap")?);
    let at = |x: &[f64], p: usize| [x[p * 2], x[p * 2 + 1]];
    Ok(b.vector(|p, v| {
        let (f, t, lnj) = state(p);
        let i = v.c;
        let stress = |k: usize| mu[p] * (f[i][k] - t[i][k]) + la[p] * lnj * t[i][k];
        // The load of the exact solution, as in the problem file.
        let (c, d, h) = (at(&c, p), at(&dphi, p), at(&hc, p));
        let jx = 1.0 + dot(c, d);
        let w = h[i] / jx - d[i] * dot(c, h) / jx / jx;
        let load = -mu[p] * lap[p * 2 + i] - (mu[p] + la[p] * (1.0 - jx.ln())) * w;
        dot([stress(0), stress(1)], v.g) - load * v.v
    }))
}

/// E6: dt(u) - div(k grad(u)) = 0.
fn heat(b: &Block<'_>, matrix: bool, dt: bool) -> Res<Vec<f64>> {
    // A conductivity the module keeps at the quadrature points.
    let k = match b.c.input("block")?.get("qp_state/k") {
        Some(_) => b.c.numbers("block", "qp_state/k")?,
        None => vec![1.0; b.dx.len()],
    };
    if matrix {
        let k = |p: usize, u: Fun, v: Fun| if dt { u.v * v.v } else { k[p] * dot(u.g, v.g) };
        return Ok(b.matrix(k));
    }
    let g = b.coefficient("u", "grads")?;
    Ok(b.vector(|p, v| k[p] * dot([g[p * 2], g[p * 2 + 1]], v.g)))
}

/// The new values of `m`: number `k` of a point grows by `k dt` in a step.
/// The old ones must then be `k t` at the time of the last solution.
fn long(b: &Block<'_>) -> Res<Vec<f64>> {
    let block = b.c.input("block")?;
    let meta = block.meta();
    let number = |k: &str| {
        meta[k]
            .as_f64()
            .ok_or_else(|| fail(format!("no {k}: {meta}")))
    };
    let (t, dt, step) = (number("time")?, number("dt")?, number("step")?);
    let mut m = b.c.numbers("block", "qp_state/m")?;
    let n = m.len() / b.nc / b.nq;
    for (i, m) in m.iter_mut().enumerate() {
        let k = (i % n) as f64;
        if (*m - k * (t - dt)).abs() > 1e-9 * (1.0 + k) || (step * dt - (t - dt)).abs() > 1e-9 {
            return Err(fail(format!(
                "m[{k}] = {m} at t = {t}, dt = {dt}, step {step}"
            )));
        }
        *m += k * dt;
    }
    Ok(m)
}

/// dt(u) = 1 + n, where `n` counts the accepted steps at every quadrature
/// point and `last` is the solution and the time of the last one.
fn counter(b: &Block<'_>, matrix: bool, dt: bool) -> Res<Vec<f64>> {
    let config = &b.c.params["config"];
    if matrix {
        // The derivative of the rest is 0. This one is wrong, so that Newton
        // takes many iterations, more of them when the step is long.
        let wrong = config["tangent"].as_f64().unwrap_or(0.0);
        let c = if dt { 1.0 } else { wrong };
        return Ok(b.matrix(|_, u, v| c * u.v * v.v));
    }
    let n = b.c.numbers("block", "qp_state/n")?;
    let last = b.c.numbers("block", "qp_state/last")?;
    // What `last` must be after n steps of this length.
    let step = config["step"].as_f64().unwrap_or(0.1);
    let wrong = |p: usize| {
        let (u, t) = (step * n[p] * (n[p] + 1.0) / 2.0, step * n[p]);
        (last[p * 2] - u).abs() + (last[p * 2 + 1] - t).abs()
    };
    Ok(b.vector(|p, v| -(1.0 + n[p] + wrong(p)) * v.v))
}

/// The new values of its fields; `last` first, the other order than in the
/// manifest.
fn counted(a: &Allocator, b: &Block<'_>) -> Res<(serde_json::Value, Outs)> {
    let bad = b.c.params["config"]["bad"].as_str().unwrap_or_default();
    let u = b.coefficient("u", "values")?;
    let t = b.c.input("block")?.meta()["time"].as_f64().unwrap_or(0.0);
    let last: Vec<f64> = u.iter().flat_map(|u| [*u, t]).collect();
    let mut n = b.c.numbers("block", "qp_state/n")?;
    n.iter_mut().for_each(|n| *n += 1.0);
    let (mut name, mut unit) = ("n", Unit::ONE);
    match bad {
        "state_nan" => n[0] = f64::NAN,
        "state_size" => n.truncate(b.nc),
        "state_name" => name = "m",
        "state_twice" => name = "last",
        "state_unit" => unit = "m".parse().expect("a unit"),
        _ => {}
    }
    let field = |name: &str, shape: &[usize], unit: Unit, v: &[f64]| {
        let meta = json!({"location": "qp", "name": name});
        let o = Make::new::<types::Field>(a, meta);
        o.f64("values", shape, unit, v).done()
    };
    let mut out = vec![(
        "qp_state".to_string(),
        field("last", &[b.nc, b.nq, 2], Unit::ONE, &last),
    )];
    if bad != "state_part" {
        let shape = [b.nc, n.len() / b.nc];
        out.push(("qp_state[1]".into(), field(name, &shape, unit, &n)));
    }
    Ok((json!({}), out))
}

/// E4: velocity u and pressure p. The two pressure functions give 0.
fn stokes(b: &Block<'_>, matrix: bool, test: &str, trial: &str) -> Res<Option<Vec<f64>>> {
    if matrix {
        return Ok(match (test, trial) {
            ("u", "u") => Some(b.matrix(|_, u, v| if u.c == v.c { dot(u.g, v.g) } else { 0.0 })),
            ("u", _) => Some(b.matrix(|_, p, v| -p.v * v.g[v.c])),
            (_, "u") => Some(b.matrix(|_, u, q| q.v * u.g[u.c])),
            _ => Some(b.matrix(|_, _, _| 0.0)),
        });
    }
    let g = b.coefficient("u", "grads")?;
    if test == "p" {
        return Ok(Some(b.vector(|p, q| q.v * (g[p * 4] + g[p * 4 + 3]))));
    }
    let (pres, f) = (b.coefficient("p", "values")?, b.coefficient("f", "values")?);
    Ok(Some(b.vector(|p, v| {
        let row = &g[p * 4 + v.c * 2..][..2];
        dot([row[0], row[1]], v.g) - pres[p] * v.g[v.c] - f[p * 2 + v.c] * v.v
    })))
}

/// E14: the interior penalty method.
fn dg(b: &Block<'_>, matrix: bool, facet: bool) -> Res<Vec<f64>> {
    let grads = |s: &Side| {
        b.c.numbers("block", &format!("{}coefficients/u/grads", s.at))
    };
    if !facet {
        if matrix {
            return Ok(b.matrix(|_, u, v| dot(u.g, v.g)));
        }
        let (g, f) = (grads(&b.sides[0])?, b.coefficient("f", "values")?);
        return Ok(b.vector(|p, v| dot([g[p * 2], g[p * 2 + 1]], v.g) - f[p] * v.v));
    }
    let n = b.c.numbers("block", "normal")?;
    let penalty = b.coefficient("penalty", "values")?;
    let inner = b.sides.len() == 2;
    let mut h = b.c.numbers("block", "h")?;
    if inner {
        let other = b.c.numbers("block", "minus/h")?;
        h.iter_mut()
            .zip(other)
            .for_each(|(a, b)| *a = 0.5 * (*a + b));
    }
    // Jump and mean normal derivative; at the boundary both are the value.
    let half = if inner { 0.5 } else { 1.0 };
    let normal = |p: usize| [n[p * 2], n[p * 2 + 1]];
    let form = |p: usize, (ju, du): (f64, f64), v: Fun| {
        let (jv, dv) = (v.side * v.v, half * dot(v.g, normal(p)));
        -du * jv - dv * ju + penalty[p] / h[p / b.nq] * ju * jv
    };
    if matrix {
        let of = |p: usize, u: Fun| (u.side * u.v, half * dot(u.g, normal(p)));
        return Ok(b.matrix(|p, u, v| form(p, of(p, u), v)));
    }
    let mut state = Vec::new();
    for (s, sign) in b.sides.iter().zip([1.0, -1.0]) {
        let path = format!("{}coefficients/u/values", s.at);
        state.push((sign, b.c.numbers("block", &path)?, grads(s)?));
    }
    Ok(b.vector(|p, v| {
        let u = state.iter().fold((0.0, 0.0), |(j, d), (sign, u, g)| {
            let g = [g[p * 2], g[p * 2 + 1]];
            (j + sign * u[p], d + half * dot(g, normal(p)))
        });
        form(p, u, v)
    }))
}

/// `dt(u) - div(grad(u)) = f` as a global system on bilinear quads whose
/// sides are parallel to the axes; `f` is taken at the nodes.
fn whole(a: &Allocator, c: &Call<'_>) -> Res<(serde_json::Value, Outs)> {
    let x = c.numbers("mesh", "points")?;
    let cells = c.indices("mesh", "blocks/0/connectivity")?;
    let dofs = c.indices("space", "cell_nodes")?;
    let n = c.input("space")?.meta()["num_dofs"].as_u64().unwrap_or(0) as usize;
    let matrix = c.params["out"] == "matrix";
    let mass = c.params["term"] == "dt";
    let f = match c.inputs.get("coefficients") {
        Some(_) => c.numbers("coefficients", "values")?,
        None => vec![0.0; x.len() / 3],
    };
    let u = match c.inputs.get("state") {
        Some(_) => c.numbers("state", "values")?,
        None => vec![0.0; n],
    };
    let (mut v, mut rows) = (vec![0.0; n], vec![std::collections::BTreeMap::new(); n]);
    for (nodes, dofs) in cells.chunks(4).zip(dofs.chunks(4)) {
        let at = |i: usize, k: usize| x[3 * nodes[i] as usize + k];
        let (hx, hy) = (at(1, 0) - at(0, 0), at(2, 1) - at(0, 1));
        // Integrals over one side: of two functions, and of two slopes.
        let m = |i: usize, j: usize| if i == j { 1.0 / 3.0 } else { 1.0 / 6.0 };
        let k = |i: usize, j: usize| if i == j { 1.0 } else { -1.0 };
        for i in 0..4 {
            for j in 0..4 {
                let (mx, my) = (m(i % 2, j % 2), m(i / 2, j / 2));
                let (kx, ky) = (k(i % 2, j % 2), k(i / 2, j / 2));
                let both = hx * hy * mx * my;
                let stiff = hy / hx * kx * my + hx / hy * mx * ky;
                let (r, s) = (dofs[i] as usize, dofs[j] as usize);
                *rows[r].entry(s as i32).or_insert(0.0) += if mass { both } else { stiff };
                v[r] += stiff * u[s] - both * f[nodes[j] as usize];
            }
        }
    }
    let bad = c.params["config"]["bad"].as_str().unwrap_or_default();
    if bad == "entry" {
        rows[0].insert(n as i32 - 1, 1.0);
        rows[n - 1].insert(0, 1.0);
    }
    if !matrix {
        let o = Make::new::<types::Vector>(a, json!({})).f64("values", &[n], Unit::ONE, &v);
        return Ok((json!({}), vec![("vector".into(), o.done())]));
    }
    let mut ptr = vec![0i64];
    ptr.extend(rows.iter().scan(0, |s, r| {
        *s += r.len() as i64;
        Some(*s)
    }));
    let ix: Vec<i32> = rows.iter().flat_map(|r| r.keys().copied()).collect();
    let data: Vec<f64> = rows.iter().flat_map(|r| r.values().copied()).collect();
    let o = Make::new::<types::CsrMatrix>(a, json!({"shape": [n, n]}))
        .i64("indptr", &[ptr.len()], &ptr)
        .i32("indices", &[ix.len()], &ix)
        .f64("data", &[data.len()], Unit::ONE, &data);
    Ok((json!({}), vec![("matrix".into(), o.done())]))
}

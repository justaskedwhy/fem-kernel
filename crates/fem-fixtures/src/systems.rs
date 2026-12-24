//! Linear systems, eigenproblems and time systems with known answers, from
//! `data/systems.json`. The SDKs carry a copy of that file.

use std::f64::consts::PI;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

/// A dense matrix by rows.
pub type Dense = Vec<Vec<f64>>;

/// `A x = b`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Linear {
    /// Its name.
    pub name: String,
    /// What it is.
    pub about: String,
    /// A equals its transpose.
    pub symmetric: bool,
    /// A is symmetric and all its eigenvalues are positive.
    pub positive_definite: bool,
    /// A.
    pub matrix: Dense,
    /// b.
    pub rhs: Vec<f64>,
    /// x; none when the system has no solution.
    pub solution: Option<Vec<f64>>,
}

/// `K x = l M x`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Eigen {
    /// Its name.
    pub name: String,
    /// What it is.
    pub about: String,
    /// K and M equal their transposes, and M is positive definite.
    pub symmetric: bool,
    /// K.
    pub k: Dense,
    /// M; none for the identity.
    pub m: Option<Dense>,
    /// All eigenvalues as (real, imaginary) pairs, smallest first, repeated
    /// ones as often as they occur.
    pub values: Vec<[f64; 2]>,
}

/// A time-dependent system as in `fem_sdk.testing.systems`, with values of
/// its solution. The SDKs build these from the arguments.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Time {
    /// Name of the function in the SDKs.
    pub name: String,
    /// Its arguments.
    pub args: Vec<f64>,
    /// Orders of the time derivatives, highest first.
    pub orders: Vec<f64>,
    /// The matrix of each order.
    pub matrices: Vec<Dense>,
    /// Times.
    pub t: Vec<f64>,
    /// The solution at each of them.
    pub u: Vec<Vec<f64>>,
}

/// The whole file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Systems {
    /// Version of the pack.
    pub version: String,
    /// Linear systems.
    pub linear: Vec<Linear>,
    /// Eigenproblems.
    pub eigen: Vec<Eigen>,
    /// Time systems.
    pub time: Vec<Time>,
}

/// The file itself.
pub const SOURCE: &str = include_str!("../data/systems.json");

static ALL: LazyLock<Systems> =
    LazyLock::new(|| serde_json::from_str(SOURCE).expect("the pack's systems"));

/// Every system of the pack.
pub fn all() -> &'static Systems {
    &ALL
}

/// The linear system called `name`.
pub fn linear(name: &str) -> Option<&'static Linear> {
    ALL.linear.iter().find(|s| s.name == name)
}

/// The eigenproblem called `name`.
pub fn eigen(name: &str) -> Option<&'static Eigen> {
    ALL.eigen.iter().find(|s| s.name == name)
}

/// `a x`.
pub fn times(a: &Dense, x: &[f64]) -> Vec<f64> {
    let row = |r: &Vec<f64>| r.iter().zip(x).map(|(a, x)| a * x).sum();
    a.iter().map(row).collect()
}

fn matrix(n: usize, at: impl Fn(usize, usize) -> f64) -> Dense {
    (0..n).map(|i| (0..n).map(|j| at(i, j)).collect()).collect()
}

fn banded(n: usize, low: f64, mid: f64, high: f64) -> Dense {
    matrix(n, |i, j| match j as i64 - i as i64 {
        -1 => low,
        0 => mid,
        1 => high,
        _ => 0.0,
    })
}

/// Four neighbours on an `n * n` grid.
fn five_point(n: usize) -> Dense {
    matrix(n * n, |a, b| {
        let (x, y) = ((a % n).abs_diff(b % n), (a / n).abs_diff(b / n));
        match x + y {
            0 => 4.0,
            1 => -1.0,
            _ => 0.0,
        }
    })
}

fn real(mut v: Vec<f64>) -> Vec<[f64; 2]> {
    v.sort_by(f64::total_cmp);
    v.into_iter().map(|x| [x, 0.0]).collect()
}

/// Makes the systems anew. Solutions of linear systems are chosen, and
/// spectra are the closed forms of these matrices, not computed ones.
pub fn generate() -> Systems {
    let solved = |name: &str, about: &str, spd: bool, sym: bool, a: Dense| {
        let x: Vec<f64> = (0..a.len()).map(|i| 1.0 + (i % 7) as f64 / 4.0).collect();
        Linear {
            name: name.into(),
            about: about.into(),
            symmetric: sym,
            positive_definite: spd,
            rhs: times(&a, &x),
            solution: Some(x),
            matrix: a,
        }
    };
    let n = 6;
    let mut saddle = banded(n, -1.0, 2.0, -1.0);
    for (i, row) in saddle.iter_mut().enumerate() {
        row.push(if i % 2 == 0 { 1.0 } else { -0.5 });
    }
    let mut last: Vec<f64> = saddle.iter().map(|r| r[n]).collect();
    last.push(0.0);
    saddle.push(last);
    let mut neumann = banded(8, -1.0, 2.0, -1.0);
    neumann[0][0] = 1.0;
    neumann[7][7] = 1.0;
    let linear = vec![
        solved(
            "laplace_2d",
            "five-point Laplacian on a 5 x 5 grid",
            true,
            true,
            five_point(5),
        ),
        solved(
            "convection_diffusion",
            "upwinded convection with diffusion in 1D, not symmetric",
            false,
            false,
            banded(12, -3.0, 4.0, -1.0),
        ),
        solved(
            "saddle_point",
            "a Laplacian with one constraint, symmetric and indefinite",
            false,
            true,
            saddle,
        ),
        Linear {
            name: "pure_neumann".into(),
            about: "a Laplacian without a fixed value, with a load that is not in balance: \
                    no solution"
                .into(),
            symmetric: true,
            positive_definite: false,
            matrix: neumann,
            rhs: vec![1.0; 8],
            solution: None,
        },
    ];

    let angle = |k: usize, n: usize| (PI * k as f64 / (n + 1) as f64).cos();
    let m = 10;
    let h = 1.0 / (m + 1) as f64;
    let fe = |k: usize| {
        let c = angle(k, m);
        6.0 / (h * h) * (1.0 - c) / (2.0 + c)
    };
    let mut square = Vec::new();
    for i in 1..=4 {
        square.extend((1..=4).map(|j| 4.0 - 2.0 * angle(i, 4) - 2.0 * angle(j, 4)));
    }
    let mut ring: Vec<[f64; 2]> = (0..5)
        .map(|k| {
            let (s, c) = (2.0 * PI * k as f64 / 5.0).sin_cos();
            [2.0 + c, s]
        })
        .collect();
    ring.sort_by(|a, b| {
        let near = (a[0] - b[0]).abs() < 1e-12;
        if near {
            a[1].total_cmp(&b[1])
        } else {
            a[0].total_cmp(&b[0])
        }
    });
    let eigen = vec![
        Eigen {
            name: "diagonal".into(),
            about: "1, 2, ..., 6 on the diagonal".into(),
            symmetric: true,
            k: matrix(6, |i, j| if i == j { (i + 1) as f64 } else { 0.0 }),
            m: None,
            values: real((1..=6).map(f64::from).collect()),
        },
        Eigen {
            name: "laplace_1d".into(),
            about: "second differences on 12 points: 2 - 2 cos(k pi/13)".into(),
            symmetric: true,
            k: banded(12, -1.0, 2.0, -1.0),
            m: None,
            values: real((1..=12).map(|k| 2.0 - 2.0 * angle(k, 12)).collect()),
        },
        Eigen {
            name: "laplace_2d".into(),
            about: "five-point Laplacian on a 4 x 4 grid, with repeated eigenvalues".into(),
            symmetric: true,
            k: five_point(4),
            m: None,
            values: real(square),
        },
        Eigen {
            name: "string".into(),
            about: "linear elements for -u'' = l u on (0, 1): K and M".into(),
            symmetric: true,
            k: banded(m, -1.0 / h, 2.0 / h, -1.0 / h),
            m: Some(banded(m, h / 6.0, 4.0 * h / 6.0, h / 6.0)),
            values: real((1..=m).map(fe).collect()),
        },
        Eigen {
            name: "ring".into(),
            about: "2 on the diagonal plus a cyclic shift of 5: complex pairs".into(),
            symmetric: false,
            k: matrix(5, |i, j| match (j + 5 - i) % 5 {
                0 => 2.0,
                1 => 1.0,
                _ => 0.0,
            }),
            m: None,
            values: ring,
        },
    ];

    let t = vec![0.0, 0.1, 0.5, 1.0];
    let at = |f: &dyn Fn(f64) -> Vec<f64>| t.iter().map(|t| f(*t)).collect::<Vec<_>>();
    let rate = fe(1);
    let time = vec![
        Time {
            name: "scalar_decay".into(),
            args: vec![2.0],
            orders: vec![1.0, 0.0],
            matrices: vec![vec![vec![1.0]], vec![vec![2.0]]],
            u: at(&|t| vec![(-2.0 * t).exp()]),
            t: t.clone(),
        },
        Time {
            name: "harmonic_oscillator".into(),
            args: vec![3.0],
            orders: vec![2.0, 0.0],
            matrices: vec![vec![vec![1.0]], vec![vec![9.0]]],
            u: at(&|t| vec![(3.0 * t).cos()]),
            t: t.clone(),
        },
        Time {
            name: "heat_1d".into(),
            args: vec![m as f64],
            orders: vec![1.0, 0.0],
            matrices: vec![
                banded(m, h / 6.0, 4.0 * h / 6.0, h / 6.0),
                banded(m, -1.0 / h, 2.0 / h, -1.0 / h),
            ],
            u: at(&|t| {
                let mode = |i: usize| (PI * h * i as f64).sin() * (-rate * t).exp();
                (1..=m).map(mode).collect()
            }),
            t: t.clone(),
        },
        Time {
            name: "fractional_relaxation".into(),
            args: vec![0.5, 1.0],
            orders: vec![0.5, 0.0],
            matrices: vec![vec![vec![1.0]], vec![vec![1.0]]],
            u: at(&|t| vec![mittag_leffler_half(t.sqrt())]),
            t: t.clone(),
        },
    ];
    Systems {
        version: super::VERSION.into(),
        linear,
        eigen,
        time,
    }
}

/// `E_1/2(-z)`, by its series.
fn mittag_leffler_half(z: f64) -> f64 {
    // Gamma(k/2 + 1), from Gamma(1) = 1 and Gamma(3/2) = sqrt(pi)/2.
    let mut gamma = [1.0, PI.sqrt() / 2.0];
    let (mut sum, mut power) = (0.0, 1.0);
    for k in 0..80 {
        let g = gamma[k % 2];
        sum += power / g;
        power *= -z;
        gamma[k % 2] = g * (k as f64 / 2.0 + 1.0);
    }
    sum
}

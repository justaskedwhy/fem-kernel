//! General linear constraints (D-022): `u_i = sum_j c_ij u_j + g_i`.
//! A function space adds the ones it implies (hanging nodes, periodicity,
//! C1 ...); boundary conditions add theirs later.

use fem_pxf::PxfObject;

use crate::{Result, SpaceError};

/// Constraint rows in CSR form: row `k` says dof `rows[k]` equals
/// `sum vals[j] * u[cols[j]]` over `j` in `offsets[k]..offsets[k+1]`, plus
/// `rhs[k]` when given.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Constraints {
    /// Constrained dofs.
    pub rows: Vec<i32>,
    /// `rows.len() + 1` offsets into `cols`/`vals`.
    pub offsets: Vec<i64>,
    /// Master dofs.
    pub cols: Vec<i32>,
    /// Coefficients.
    pub vals: Vec<f64>,
    /// Inhomogeneous parts, if any.
    pub rhs: Option<Vec<f64>>,
}

impl Constraints {
    /// No constraints.
    pub fn new() -> Constraints {
        Constraints {
            offsets: vec![0],
            ..Constraints::default()
        }
    }

    /// Reads the arrays of a `Constraints/1.0` object, or with a prefix
    /// (`constraints/`) those of a larger object; none there = no rows.
    pub fn from_pxf(obj: &PxfObject, prefix: &str) -> Result<Constraints> {
        let at = |name: &str| obj.get(&format!("{prefix}{name}"));
        let (Some(rows), Some(offsets)) = (at("rows"), at("offsets")) else {
            return Ok(Constraints::new());
        };
        let (Some(cols), Some(vals)) = (at("cols"), at("vals")) else {
            return Ok(Constraints::new());
        };
        Ok(Constraints {
            rows: rows.to_vec()?,
            offsets: offsets.to_vec()?,
            cols: cols.to_vec()?,
            vals: vals.to_vec()?,
            rhs: at("rhs").map(|a| a.to_vec()).transpose()?,
        })
    }

    /// Adds one row.
    pub fn push(&mut self, dof: i32, masters: &[(i32, f64)], rhs: Option<f64>) {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        self.rows.push(dof);
        for &(c, v) in masters {
            self.cols.push(c);
            self.vals.push(v);
        }
        self.offsets.push(self.cols.len() as i64);
        if let Some(g) = rhs {
            let n = self.rows.len();
            let r = self.rhs.get_or_insert_with(Vec::new);
            r.resize(n - 1, 0.0);
            r.push(g);
        } else if let Some(r) = &mut self.rhs {
            r.push(0.0);
        }
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// True without rows.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Row `k`: (dof, masters, coefficients).
    pub fn row(&self, k: usize) -> (i32, &[i32], &[f64]) {
        let (a, b) = (self.offsets[k] as usize, self.offsets[k + 1] as usize);
        (self.rows[k], &self.cols[a..b], &self.vals[a..b])
    }

    /// Fails with `space.constraint_cycle` when rows depend on each other
    /// in a loop (chains without a loop are fine). Also rejects a dof
    /// constrained twice.
    pub fn check(&self, num_dofs: usize, source: &str) -> Result<()> {
        let mut row_of = vec![-1i64; num_dofs];
        for (k, &d) in self.rows.iter().enumerate() {
            let bad = d < 0 || d as usize >= num_dofs;
            if bad {
                return Err(SpaceError::DofRange {
                    source_name: source.into(),
                    cell: usize::MAX,
                    dof: i64::from(d),
                    num: num_dofs,
                });
            }
            if row_of[d as usize] >= 0 {
                return Err(SpaceError::ConstraintCycle {
                    source_name: source.into(),
                    dofs: vec![d],
                });
            }
            row_of[d as usize] = k as i64;
        }
        for &c in &self.cols {
            if c < 0 || c as usize >= num_dofs {
                return Err(SpaceError::DofRange {
                    source_name: source.into(),
                    cell: usize::MAX,
                    dof: i64::from(c),
                    num: num_dofs,
                });
            }
        }
        // Iterative DFS over rows: 0 = new, 1 = on stack, 2 = done.
        let mut state = vec![0u8; self.rows.len()];
        for start in 0..self.rows.len() {
            if state[start] != 0 {
                continue;
            }
            let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
            state[start] = 1;
            while let Some(&mut (k, ref mut next)) = stack.last_mut() {
                let (_, cols, _) = self.row(k);
                if *next < cols.len() {
                    let c = cols[*next] as usize;
                    *next += 1;
                    let r = row_of[c];
                    if r < 0 {
                        continue;
                    }
                    let r = r as usize;
                    match state[r] {
                        0 => {
                            state[r] = 1;
                            stack.push((r, 0));
                        }
                        1 => {
                            let pos = stack.iter().position(|&(s, _)| s == r).unwrap_or(0);
                            let dofs = stack[pos..].iter().map(|&(s, _)| self.rows[s]).collect();
                            return Err(SpaceError::ConstraintCycle {
                                source_name: source.into(),
                                dofs,
                            });
                        }
                        _ => {}
                    }
                } else {
                    state[k] = 2;
                    stack.pop();
                }
            }
        }
        Ok(())
    }
}

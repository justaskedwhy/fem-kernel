# E1: Poisson on the unit square

Solves −Δu = f with u = 0 on the boundary. The load f = 2π² sin(πx) sin(πy)
is made so that the exact solution is u = sin(πx) sin(πy) (the method of
manufactured solutions).

| File | Element | Cells |
|---|---|---|
| `problem.toml` | P1 | triangles |
| `p1_quad.toml` | Q1 | quadrilaterals |
| `p2_tri.toml` | P2 | triangles |
| `p2_quad.toml` | Q2 | quadrilaterals |

Run one with

```text
cargo build -p fem-cli && cargo xtask modules
target/debug/fem run examples/E01_poisson/problem.toml
```

**Check.** Each file runs on 5 meshes, every one split from the one before.
The error in the L2 norm must fall with order p + 1 and its gradient with
order p, both within 0.1.

**Source.** The rates are the standard a priori estimates for Lagrange
elements on a convex domain: S. C. Brenner and L. R. Scott, *The Mathematical
Theory of Finite Element Methods*, 3rd ed., Springer, 2008, chapter 5
(Theorem 5.4.8 for the L2 norm).

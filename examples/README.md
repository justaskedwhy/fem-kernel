# examples/

The standard examples, one folder each: problem files whose `[expect]` table
`fem run` checks after the run, and a README that says where the known answer
comes from. A run ends with exit code 0 when every check holds and 5 when one
does not. `cargo test -p fem-cli --test examples` runs them all.

They use the reference modules in `modules/`. Build those once, next to the
`fem` binary:

```text
cargo build --release -p fem-cli
cargo xtask modules --release
target/release/fem run examples/E01_poisson/problem.toml
```

| Example | Problem |
|---|---|
| [E1](E01_poisson/README.md) | Poisson on the unit square |

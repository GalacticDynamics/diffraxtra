---
description: Which tool fits which problem, and when diffrax alone is enough.
---

# Is diffraxtra right for you?

Find the row that matches your situation.

| You have                                                       | Use                                                        | Read more                                                                               |
| -------------------------------------------------------------- | ---------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| One equation to solve in one place                             | `diffrax.diffeqsolve`                                      | [diffrax's getting started](https://docs.kidger.site/diffrax/usage/getting-started/)    |
| A method and tolerances to reuse, store, or pass to a function | `DiffEqSolver`                                             | [How to build a solver](../how-to/build-a-solver.md)                                    |
| Your own library, where users pick the method                  | `DiffEqSolver.from_`, or a subclass                        | [How to write your own solver class](../how-to/write-a-solver-class.md)                 |
| Dense output to evaluate at an array of times                  | `vectorize_interpolation=True`                             | [How to evaluate at many times](../how-to/evaluate-at-many-times.md)                    |
| Many initial conditions                                        | `DiffEqSolver` with `y0_core_ndim`, or `jax.vmap` yourself | [How to solve a batch](../how-to/solve-a-batch.md)                                      |
| Different parameters in `args` for each solve                  | `jax.vmap` over a function that solves                     | [How to solve a batch](../how-to/solve-a-batch.md#give-each-element-its-own-parameters) |
| A fixed number of steps                                        | `fixed_steps`                                              | [How to take fixed steps](../how-to/take-fixed-steps.md)                                |
| A gradient through a solve                                     | diffrax's default adjoint, with or without diffraxtra      | [diffrax's adjoints](https://docs.kidger.site/diffrax/api/adjoints/)                    |
| A Hessian through a fixed-step solve                           | `ScanAdjoint`                                              | [How to take fixed steps](../how-to/take-fixed-steps.md#take-a-hessian)                 |
| A Hessian through an adaptive solve                            | `diffrax.DirectAdjoint`, with or without diffraxtra        | [diffrax's adjoints](https://docs.kidger.site/diffrax/api/adjoints/)                    |
| Dense output that takes too much memory                        | `subsample`                                                | [How to shrink a dense solution](../how-to/shrink-a-dense-solution.md)                  |

## What it does not do

- It has no numerical methods, controllers or events of its own. You pass
  diffrax's.
- It does not map `args` over a batch. A batch covers `y0`, `t0`, `t1`, `dt0`
  and the saved solver state.

## What it costs

- It needs Python 3.11, JAX 0.7.2, Equinox 0.13.1 and diffrax 0.7.1, or newer.
  diffrax must be below 0.8.
- It adds `jaxmore`, `packaging` and `plum-dispatch` to diffrax's own
  dependencies.

[What diffraxtra adds to diffrax](../explanation/diffraxtra-and-diffrax.md)
gives the reasons behind this table.

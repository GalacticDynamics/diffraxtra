---
description: What diffraxtra contains.
---

# Reference

Descriptions of what diffraxtra contains. If you want to get something done, see
the [how-to guides](../how-to/index.md). If you are new, start with a
[tutorial](../tutorials/index.md).

Everything public is imported from `diffraxtra` itself:

| Name                                                                                                      | Kind                | What it is                                         |
| --------------------------------------------------------------------------------------------------------- | ------------------- | -------------------------------------------------- |
| [`DiffEqSolver`](solvers.md#diffraxtra.DiffEqSolver)                                                      | class               | A configured, callable `diffrax.diffeqsolve`       |
| [`AbstractDiffEqSolver`](solvers.md#diffraxtra.AbstractDiffEqSolver)                                      | abstract base class | The base for your own solver classes               |
| [`MaxSteps`](solvers.md#diffraxtra.MaxSteps)                                                              | enum                | `MaxSteps.AUTO`, the named spelling of `"auto"`    |
| [`VectorizedDenseInterpolation`](dense-output.md#diffraxtra.VectorizedDenseInterpolation)                 | class               | Dense output you can evaluate at an array of times |
| [`AbstractVectorizedDenseInterpolation`](dense-output.md#diffraxtra.AbstractVectorizedDenseInterpolation) | abstract base class | Its base                                           |
| [`subsample`](dense-output.md#diffraxtra.subsample)                                                       | function            | Shrinks a dense solution                           |
| [`fixed_steps`](fixed-steps.md#diffraxtra.fixed_steps)                                                    | function            | The grid for a number of fixed steps               |
| [`ScanAdjoint`](fixed-steps.md#diffraxtra.ScanAdjoint)                                                    | class               | An adjoint for fixed-step solves                   |

Two pages are not about one name:

- [Output shapes](shapes.md): the shape of every field of a solution, with and
  without a batch.
- [Errors](errors.md): what each error means and how to fix it.

Release notes are on the
[GitHub releases page](https://github.com/GalacticDynamics/diffraxtra/releases).

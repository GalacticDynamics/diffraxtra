---
description: DiffEqSolver, AbstractDiffEqSolver and MaxSteps.
---

# Solvers

The constructor of a solver takes `solver` as its first argument and the other
fields by keyword. A solver is called as
[`AbstractDiffEqSolver.__call__`](#diffraxtra.AbstractDiffEqSolver.__call__)
describes, either in that order or with everything after `terms` by keyword. In
the keyword form `dt0` can be left out, which is the same as `dt0=None`.

A default written as `default_...` is read from the signature of
`diffrax.diffeqsolve` when diffraxtra is imported, so it is the default of the
diffrax you have installed.

::: diffraxtra.DiffEqSolver

## What `from_` accepts { #what-from_-accepts }

| Argument                              | Result                                                                                                                             |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| An instance of the same class         | That instance, unchanged. An instance of another class raises a `TypeError`.                                                       |
| A `diffrax.AbstractSolver`            | A new solver. Keyword arguments set the other fields.                                                                              |
| A `Mapping`                           | A new solver with these fields.                                                                                                    |
| An `equinox.Partial` of `diffeqsolve` | A new solver with its keywords as fields, so it cannot set others such as `saveat`. A partial of another function raises an error. |

::: diffraxtra.AbstractDiffEqSolver

::: diffraxtra.MaxSteps

---
description:
  Build a DiffEqSolver from what you have, change a field, and override
  max_steps or event for one call.
---

# How to build a solver and override it for one call

This guide shows you how to make a `DiffEqSolver`, change it, and override parts
of it for a single solve.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import dataclasses
>>> import diffrax as dfx
>>> import equinox as eqx
>>> from diffraxtra import DiffEqSolver
>>> term = dfx.ODETerm(lambda t, y, args: -y)
>>> pid = dfx.PIDController(rtol=1e-8, atol=1e-8)
>>> solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid)
```

Any field you leave out takes diffrax's own default, with two exceptions.
`max_steps` [adapts to the controller](#use-another-max_steps-for-one-call), and
`loop_strategy`, which diffrax does not have, is `NoLoop`.

## Accept whatever the caller has

If you are writing a function that takes "a solver", pass the argument through
`DiffEqSolver.from_`. It accepts a `DiffEqSolver`, a diffrax solver, a mapping
of fields, or an `equinox.Partial` of `diffrax.diffeqsolve` that sets only
fields of the solver:

```pycon
>>> DiffEqSolver.from_(solver) is solver
True
>>> from_solver = DiffEqSolver.from_(dfx.Dopri5(), stepsize_controller=pid)
>>> from_mapping = DiffEqSolver.from_({"solver": dfx.Dopri5(), "stepsize_controller": pid})
>>> from_partial = DiffEqSolver.from_(
...     eqx.Partial(dfx.diffeqsolve, solver=dfx.Dopri5(), stepsize_controller=pid)
... )
>>> from_solver == from_mapping == from_partial == solver
True
```

## Change a field

A solver is immutable. To get one that differs in a field, use
`dataclasses.replace`:

```pycon
>>> loose = dataclasses.replace(
...     solver, stepsize_controller=dfx.PIDController(rtol=1e-3, atol=1e-3)
... )
>>> loose.solver == solver.solver
True
```

## Use another `max_steps` for one call

Pass `max_steps` to the call. Leaving it out uses the solver's field, and `None`
removes the bound:

```pycon
>>> kw = dict(t0=0.0, t1=3.0, dt0=0.1, y0=1.0)
>>> int(solver(term, **kw).stats["max_steps"])
4096
>>> int(solver(term, **kw, max_steps=100).stats["max_steps"])
100
>>> solver(term, **kw, max_steps=None).ys.round(4)
Array([0.0498], dtype=float64)
```

The field defaults to `"auto"`. For a `diffrax.StepTo` controller that is the
number of steps on its grid, and for any other controller it is diffrax's
default, 4096 here.

If you save every step, keep a bound. diffrax allocates `max_steps` rows for
them, so `max_steps=None` raises an error with `SaveAt(steps=True)`.

## Use another event for one call

`event` works the same way. A solver that stops early can be told not to with
`event=None`, and a solver without an event can be given one:

```pycon
>>> half = dfx.Event(lambda t, y, args, **kwargs: y - 0.5)
>>> stopping = dataclasses.replace(solver, event=half)
>>> stopping(term, **kw).ts < 3.0
Array([ True], dtype=bool)
>>> stopping(term, **kw, event=None).ts
Array([3.], dtype=float64)
>>> solver(term, **kw, event=half).ts < 3.0
Array([ True], dtype=bool)
```

This event stops at the end of the step in which `y` crosses 0.5. To stop at the
crossing itself, give `diffrax.Event` a root finder, as
[diffrax's page on events](https://docs.kidger.site/diffrax/api/events/) shows.

## See also

- [Solvers](../reference/solvers.md) lists the fields and every argument of a
  call.
- [How to avoid recompiling](avoid-recompiling.md) says which changes trigger a
  new compilation.

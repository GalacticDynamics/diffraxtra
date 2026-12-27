---
description:
  Subclass AbstractDiffEqSolver to give a solver your own defaults or extra
  fields.
---

# How to write your own solver class

This guide shows you how to make a solver class with your own defaults.
`DiffEqSolver` is final, so subclass `AbstractDiffEqSolver`. You inherit the
call and every form of `from_`.

If you only want one configured solver, you do not need a class. Build a
`DiffEqSolver` once and pass it around.

## Declare the five fields

The base class leaves `solver`, `stepsize_controller`, `adjoint`, `event` and
`max_steps` for you to declare. `loop_strategy` has a default already. Declare
`solver` first, because `from_` passes a diffrax solver as the first argument.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> from typing import Any
>>> import diffrax as dfx
>>> import equinox as eqx
>>> from diffraxtra import AbstractDiffEqSolver, MaxSteps
>>> class TightSolver(AbstractDiffEqSolver):
...     solver: dfx.AbstractSolver = dfx.Dopri8()
...     stepsize_controller: dfx.AbstractStepSizeController = dfx.PIDController(
...         rtol=1e-10, atol=1e-10
...     )
...     adjoint: dfx.AbstractAdjoint = dfx.RecursiveCheckpointAdjoint()
...     event: dfx.Event | None = None
...     max_steps: int | None | MaxSteps = eqx.field(default=MaxSteps.AUTO, static=True)
...
```

Keep `static=True` on `max_steps`. It sets array sizes, so it has to be known
when JAX compiles.

Then use it like a `DiffEqSolver`:

```pycon
>>> term = dfx.ODETerm(lambda t, y, args: -y)
>>> TightSolver()(term, t0=0.0, t1=3.0, dt0=0.1, y0=1.0).ys.round(8)
Array([0.04978707], dtype=float64)
>>> isinstance(TightSolver.from_(dfx.Dopri5()), TightSolver)
True
```

## Check that no field is missing

Equinox does not complain when you define a class that lacks a field. The error
comes when you first build one, so build one in your tests:

```pycon
>>> class Forgetful(AbstractDiffEqSolver):
...     solver: dfx.AbstractSolver
...
>>> Forgetful(dfx.Dopri5())
Traceback (most recent call last):
...
TypeError: Can't instantiate abstract class Forgetful ...
```

## Convert between classes

`from_` returns an instance of the class you call it on, and does not turn one
solver class into another. To do that, pass the fields you want to keep. The
others take the defaults of the new class:

```pycon
>>> from diffraxtra import DiffEqSolver
>>> tight = TightSolver()
>>> plain = DiffEqSolver.from_(
...     {"solver": tight.solver, "stepsize_controller": tight.stepsize_controller}
... )
>>> type(plain).__name__, plain.stepsize_controller.rtol
('DiffEqSolver', 1e-10)
```

## See also

- [Solvers](../reference/solvers.md) describes each field.
- [Abstract and final classes](https://docs.kidger.site/equinox/pattern/) in
  Equinox's documentation explains the pattern.

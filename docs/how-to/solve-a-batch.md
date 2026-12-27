---
description:
  Solve many initial conditions in one call, with batched start times and saved
  states.
---

# How to solve a batch

This guide shows you how to solve many initial conditions in one call. You need
a `DiffEqSolver` and a `y0` with the batch dimensions in front.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import dataclasses
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> import jaxmore.loop_strategies as lstrat
>>> from diffraxtra import DiffEqSolver
>>> term = dfx.ODETerm(lambda t, y, args: -y)
>>> solver = DiffEqSolver(
...     dfx.Dopri5(),
...     stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-8),
...     loop_strategy=lstrat.VMap,
... )
```

## Say which dimensions are the batch

An array of shape `(4, 3)` could be four 3-vectors or one state of 12 numbers.
Pass `y0_core_ndim`, the number of trailing dimensions that belong to one
element. Everything in front of them is the batch.

```pycon
>>> y0 = jnp.ones((4, 3))  # four 3-vectors
>>> saveat = dfx.SaveAt(ts=[0.0, 1.0, 2.0])
>>> soln = solver(term, t0=0.0, t1=2.0, dt0=0.1, y0=y0, saveat=saveat, y0_core_ndim=1)
>>> soln.ys.shape  # (batch, time, core)
(4, 3, 3)
>>> soln.stats["num_steps"].shape  # one count per element
(4,)
```

The batch always comes first in the solution.
[Output shapes](../reference/shapes.md) lists every field.

If each element is a scalar, pass `y0_core_ndim=0`.

If `y0` is a PyTree whose leaves have different core dimensions, pass a PyTree
of integers with the same structure:

```pycon
>>> y0 = {"position": jnp.ones((4, 3)), "mass": jnp.ones(4)}
>>> decay = dfx.ODETerm(lambda t, y, args: jax.tree.map(jnp.negative, y))
>>> soln = solver(
...     decay,
...     t0=0.0,
...     t1=2.0,
...     dt0=0.1,
...     y0=y0,
...     saveat=saveat,
...     y0_core_ndim={"position": 1, "mass": 0},
... )
>>> soln.ys["position"].shape, soln.ys["mass"].shape
((4, 3, 3), (4, 3))
```

## Give each element its own times and first step

If the elements start or end at different times, pass arrays for `t0` or `t1`.
They broadcast against the batch dimensions of `y0`.

```pycon
>>> soln = solver(
...     term,
...     t0=jnp.array([0.0, 1.0]),
...     t1=3.0,
...     dt0=0.1,
...     y0=jnp.ones(3),
...     saveat=dfx.SaveAt(t0=True, t1=True),
...     y0_core_ndim=1,
... )
>>> soln.ts
Array([[0., 3.],
       [1., 3.]], dtype=float64)
```

`dt0` can be an array too. For example, if some elements run backwards in time,
give each one a `dt0` with the same sign as its `t1 - t0`:

```pycon
>>> soln = solver(
...     term,
...     t0=0.0,
...     t1=jnp.array([1.0, -1.0]),
...     dt0=jnp.array([0.1, -0.1]),
...     y0=1.0,
...     y0_core_ndim=0,
... )
>>> soln.ys[:, -1].round(4)
Array([0.3679, 2.7183], dtype=float64)
```

This needs a strategy that solves each element on its own. `NoLoop`, the default
`loop_strategy`, raises an error when `t0`, `t1` or `dt0` is an array.
[How to choose a loop strategy](choose-a-loop-strategy.md) covers the options.

## Give each element its own parameters

`args` is shared by every element, and so are `saveat`, `event` and `max_steps`.
If a parameter changes from one element to the next, put it in `y0` with a zero
derivative:

```pycon
>>> def field(t, y, args):
...     return {"x": -y["rate"] * y["x"], "rate": jnp.zeros_like(y["rate"])}
...
>>> y0 = {"x": jnp.ones(3), "rate": jnp.array([0.0, 1.0, 2.0])}
>>> soln = solver(dfx.ODETerm(field), t0=0.0, t1=1.0, dt0=0.1, y0=y0, y0_core_ndim=0)
>>> soln.ys["x"][:, -1].round(4)
Array([1.    , 0.3679, 0.1353], dtype=float64)
```

`jax.vmap` over a function that takes the parameters and solves does this too.
Inside it the solver sees one element, so use the default `NoLoop` there.

## Continue from a saved state

To stop an adaptive solve and pick it up later, save the solver's and the
controller's state, then pass them back. They hold what the solver and the
controller remember of the steps before, but not the size of the next step. The
new solve starts with the `dt0` you give it, so give one close to the steps the
first solve ended with:

```pycon
>>> keep = dfx.SaveAt(t1=True, solver_state=True, controller_state=True, made_jump=True)
>>> y0 = jnp.ones((4, 3))
>>> first = solver(term, t0=0.0, t1=0.5, dt0=0.1, y0=y0, saveat=keep, y0_core_ndim=1)
>>> second = solver(
...     term,
...     t0=0.5,
...     t1=1.0,
...     dt0=0.1,
...     y0=first.ys[:, -1],
...     solver_state=first.solver_state,
...     controller_state=first.controller_state,
...     made_jump=first.made_jump,
...     y0_core_ndim=1,
... )
>>> bool(jnp.allclose(second.ys[:, -1], jnp.exp(-1.0)))
True
```

If the steps are constant or come from a `diffrax.StepTo` grid, leave
`controller_state` out. It holds the place in the first solve's grid, so the new
solve would take the wrong steps.

Continue with the same strategy you started with. `NoLoop` saves one state for
the whole batch, and `VMap`, `Vectorize` and `Scan` save one per element.
`Determine` saves one or the other. If `t0`, `t1` or `dt0` was an array in the
first solve, at least one of them has to be an array in the second. If none was,
keep all three as single numbers.

If you build a state yourself, build it for the whole batch. Under `NoLoop`, and
under `Determine` when none of `t0`, `t1` and `dt0` is an array, that is the
state of the one system. Otherwise, give every leaf the full batch dimensions in
front.

## See also

- [How to choose a loop strategy](choose-a-loop-strategy.md)
- [Output shapes](../reference/shapes.md)
- [One system or many](../explanation/one-system-or-many.md) explains what a
  batch shares under each strategy.

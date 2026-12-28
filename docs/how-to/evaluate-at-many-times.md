---
description:
  Evaluate a dense solution, or a batch of them, at an array of times of any
  shape.
---

# How to evaluate a solution at many times

This guide shows you how to evaluate a dense solution at an array of times. A
plain diffrax solution takes one time per call, so you would write the
`jax.vmap` yourself. diffraxtra wraps the interpolation so that it takes an
array of any shape, for one solve or a batch.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> from diffraxtra import DiffEqSolver, VectorizedDenseInterpolation
>>> term = dfx.ODETerm(lambda t, y, args: -y)
>>> pid = dfx.PIDController(rtol=1e-8, atol=1e-8)
>>> solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid)
>>> dense = dfx.SaveAt(dense=True)
>>> ts = jnp.linspace(0.0, 3.0, 6)
```

## From a `DiffEqSolver`

Ask for dense output and pass `vectorize_interpolation=True`:

```pycon
>>> soln = solver(
...     term,
...     t0=0.0,
...     t1=3.0,
...     dt0=0.1,
...     y0=jnp.array([1.0, 2.0]),
...     saveat=dense,
...     vectorize_interpolation=True,
... )
>>> soln.evaluate(ts).shape  # (time, state)
(6, 2)
>>> soln.evaluate(ts.reshape(2, 3)).shape
(2, 3, 2)
```

If you solve a batch with `y0_core_ndim`, the interpolation is always vectorized
and you can leave the argument out.

## From any diffrax solution

If the solution came from `diffrax.diffeqsolve` or from another library, wrap it
afterwards. This works on a batch made with `jax.vmap` too:

```pycon
>>> @jax.vmap
... def solve(y0):
...     return dfx.diffeqsolve(
...         term,
...         dfx.Dopri5(),
...         t0=0.0,
...         t1=3.0,
...         dt0=0.1,
...         y0=y0,
...         saveat=dense,
...         stepsize_controller=pid,
...     )
...
>>> batch = solve(jnp.array([1.0, 2.0, 3.0]))
>>> batch = VectorizedDenseInterpolation.apply_to_solution(batch)
>>> batch.evaluate(ts).shape  # (batch, time)
(3, 6)
```

Wrap after the `jax.vmap`, as here, and not inside the mapped function. With
`vectorize_interpolation=True` inside it, each solution is wrapped before the
batch exists, so the wrapper does not know the batch shape and `evaluate` works
only under another `jax.vmap`.

`apply_to_solution` returns a new solution and leaves the original alone. If you
want the interpolation without the solution around it, call
`VectorizedDenseInterpolation.from_(soln.interpolation)`. An interpolation that
is already wrapped comes back unchanged.

## Get the change between two times

Pass a second time to get `evaluate(t1) - evaluate(t0)`. The two broadcast
against each other:

```pycon
>>> batch.evaluate(0.0, ts).shape
(3, 6)
```

This subtracts the states, so it needs a state that is a single array. For a
PyTree state, evaluate twice and subtract with `jax.tree.map`.

## Stay inside the solve

Outside the times that were solved, the result is `nan`, as in diffrax:

```pycon
>>> soln.evaluate(jnp.array([1.0, 4.0])).round(4)
Array([[0.3679, 0.7358],
       [   nan,    nan]], dtype=float64)
```

## See also

- [Output shapes](../reference/shapes.md) gives the shape of the result in every
  case.
- [How to shrink a dense solution](shrink-a-dense-solution.md) if the dense
  output takes too much memory.
- [Dense output](../reference/dense-output.md) is the API.

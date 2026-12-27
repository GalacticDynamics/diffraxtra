---
description:
  The shape of every field of a solution, with and without a declared batch.
---

# Output shapes

The names below stand for shapes:

- `time`: the number of saved times.
- `state`: the shape of one leaf of `y0`.
- `batch` and `core`: with `y0_core_ndim=n`, `core` is the last `n` dimensions
  of a leaf of `y0`, and `batch` is the rest, broadcast with the shapes of `t0`,
  `t1` and `dt0`.
- `mapped`: the dimensions added by a `jax.vmap` around the solve, if there is
  one and the solution was wrapped after it.
- `t`: the shape of the times passed to `evaluate`.

## Fields of a solution

| Field              | Without `y0_core_ndim` | With `y0_core_ndim`     |
| ------------------ | ---------------------- | ----------------------- |
| `ys`, each leaf    | `(time, *state)`       | `(*batch, time, *core)` |
| `ts`               | `(time,)`              | `(*batch, time)`        |
| `t0`, `t1`         | `()`                   | `(*batch,)`             |
| `result`           | `()`                   | `(*batch,)`             |
| `stats`, each leaf | `()`                   | `(*batch,)`             |
| `event_mask`       | `()`, or `None`        | `(*batch,)`, or `None`  |

The second column is what diffrax returns. The third is the same under every
`loop_strategy`. Under `NoLoop` the values of all fields but `ys` are those of
the one solve, repeated for each element.

`solver_state`, `controller_state` and `made_jump` are left as the strategy made
them. Under `NoLoop` they belong to the one solve, and under the other
strategies each leaf has `batch` in front.

## Result of `evaluate`

| Interpolation                                        | Shape of `evaluate(t)`  |
| ---------------------------------------------------- | ----------------------- |
| `diffrax.DenseInterpolation`                         | `state`, for one time   |
| `VectorizedDenseInterpolation`                       | `(*mapped, *t, *state)` |
| `VectorizedDenseInterpolation` from a declared batch | `(*batch, *t, *core)`   |

`derivative(t)` takes one time and gives the same shape with `t` empty.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> import jaxmore.loop_strategies as lstrat
>>> from diffraxtra import DiffEqSolver
>>> term = dfx.ODETerm(lambda t, y, args: -y)
>>> pid = dfx.PIDController(rtol=1e-6, atol=1e-6)
>>> saveat = dfx.SaveAt(ts=jnp.linspace(0.0, 1.0, 5), dense=True)
>>> for strategy in (lstrat.NoLoop, lstrat.VMap, lstrat.Scan):
...     solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
...     soln = solver(
...         term,
...         t0=0.0,
...         t1=1.0,
...         dt0=0.1,
...         y0=jnp.ones((4, 3)),
...         saveat=saveat,
...         y0_core_ndim=1,
...     )
...     print(
...         soln.ys.shape,
...         soln.ts.shape,
...         soln.stats["num_steps"].shape,
...         soln.evaluate(jnp.zeros((2, 6))).shape,
...         soln.derivative(0.5).shape,
...     )
...
(4, 5, 3) (4, 5) (4,) (4, 2, 6, 3) (4, 3)
(4, 5, 3) (4, 5) (4,) (4, 2, 6, 3) (4, 3)
(4, 5, 3) (4, 5) (4,) (4, 2, 6, 3) (4, 3)
```

## Fields of the interpolation

An interpolation wrapped inside a function that `jax.vmap` maps has
`batch_shape=()`, whatever is mapped, so use it under another `jax.vmap`.

| Field          | `NoLoop` with `y0_core_ndim` | Other strategies | Wrapped after a `jax.vmap` |
| -------------- | ---------------------------- | ---------------- | -------------------------- |
| `batch_shape`  | `()`                         | `batch`          | `mapped`                   |
| `y_batch_ndim` | `len(batch)`                 | `0`              | `0`                        |
| `t0`, `t1`     | `()`                         | `(*batch,)`      | `(*mapped,)`               |

`ts`, `infos` and the other arrays of the interpolation have one leading
dimension, of size `prod(batch_shape)`.

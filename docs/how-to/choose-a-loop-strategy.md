---
description:
  Pick NoLoop, VMap, Vectorize, Scan or Determine for a batched solve.
---

# How to choose a loop strategy

This guide shows you how to pick the way a `DiffEqSolver` runs a batch. You
declare the batch with `y0_core_ndim`, as in
[How to solve a batch](solve-a-batch.md), and the solver's `loop_strategy` field
does the rest.

- If the elements behave alike, share their start and end times, and the solver
  is explicit, like `diffrax.Tsit5`, keep the default, `NoLoop`. It solves the
  batch as one system.
- If the solver is implicit, such as `diffrax.Kvaerno5` for a stiff problem, use
  `VMap`. Under `NoLoop` each step solves one linear system for the whole batch,
  and its cost grows like the cube of the batch size.
- If one element is much harder than the others, or if an element's answer must
  not depend on the rest of the batch, solve each on its own with `VMap`.
- If a `VMap` solve needs too much working memory, or if you are on a CPU and
  only a few elements need many more steps than the rest, try `Scan`. It solves
  the elements one after another. The results take as much room as before.
- If `t0`, `t1` or `dt0` is sometimes an array and sometimes one number, use
  `Determine`. It solves each element on its own when any of them is an array,
  and otherwise the whole batch as one system.

`Vectorize` runs the same solves as `VMap`. The strategies are tags from
jaxmore, and
[jaxmore's guide](https://galacticdynamics.github.io/jaxmore/how-to/choose-a-loop-strategy/)
describes them for any function. `Determine` is the one that means something
else here: jaxmore always loops, using `Scan` on a CPU and `Vectorize`
elsewhere, and diffraxtra does that only when `t0`, `t1` or `dt0` is an array.

## Set the strategy

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import dataclasses
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> import jaxmore.loop_strategies as lstrat
>>> from diffraxtra import DiffEqSolver
>>> solver = DiffEqSolver(
...     dfx.Dopri5(),
...     stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-6),
...     loop_strategy=lstrat.VMap,
... )
```

The field is the only place to set it. For one call, replace the field:

```pycon
>>> one_by_one = dataclasses.replace(solver, loop_strategy=lstrat.Scan)
```

## Check whether it matters

Compare the step counts. Here the second element decays a thousand times faster
than the first, so it needs many more steps:

```pycon
>>> def field(t, y, args):
...     return jnp.stack([-y[..., 1] * y[..., 0], jnp.zeros_like(y[..., 1])], axis=-1)
...
>>> y0 = jnp.array([[1.0, 1.0], [1.0, 1000.0]])  # (value, rate)
>>> def steps(solver):
...     soln = solver(dfx.ODETerm(field), t0=0.0, t1=1.0, dt0=1e-3, y0=y0, y0_core_ndim=1)
...     return soln.stats["num_steps"]
...
>>> easy, hard = steps(solver)
>>> bool(hard > 10 * easy)
True
>>> shared = steps(dataclasses.replace(solver, loop_strategy=lstrat.NoLoop))
>>> bool(shared[0] == shared[1]), bool(shared[0] > 10 * easy)
(True, True)
```

Under `NoLoop` the easy element is dragged through the steps of the hard one.

## Write functions that work under every strategy

Under `NoLoop` your vector field sees the whole batch, and under `VMap`,
`Vectorize` and `Scan` it sees one element. `Determine` can do either. A field
that indexes from the end, like `y[..., 0]` above, works for both.

A `diffrax.SubSaveAt` function should index from the end too, and it must keep
the batch dimensions in front of what it returns. For example, stack along the
last axis with `axis=-1`, and take a norm with `axis=-1`.

A `diffrax.Event` condition has to give one number. Under `NoLoop` it sees the
whole batch, so it must reduce the batch to one number, and it stops every
element at once.

## See also

- [One system or many](../explanation/one-system-or-many.md) explains what the
  elements share.
- [Output shapes](../reference/shapes.md) is the same for every strategy.

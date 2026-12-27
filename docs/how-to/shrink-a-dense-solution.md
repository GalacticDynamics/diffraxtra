---
description: Cut the memory of a dense solution with subsample.
---

# How to shrink a dense solution

This guide shows you how to make a dense solution smaller after the solve.
diffrax allocates dense output for `max_steps` steps, however many the solve
takes, so most of it can be padding.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> from diffraxtra import DiffEqSolver, subsample
>>> term = dfx.ODETerm(lambda t, y, args: jnp.array([y[1], -y[0]]))
>>> solver = DiffEqSolver(
...     dfx.Dopri8(), stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-10)
... )
>>> soln = solver(
...     term,
...     t0=0.0,
...     t1=6.0,
...     dt0=0.01,
...     y0=jnp.array([1.0, 0.0]),
...     saveat=dfx.SaveAt(dense=True),
...     vectorize_interpolation=True,
... )
```

## Drop the padding

Pass a `max_steps` at least as large as the number of accepted steps. The curve
does not change:

```pycon
>>> int(soln.stats["num_accepted_steps"]) < 64
True
>>> trimmed = subsample(soln, max_steps=64)
>>> def size(soln):
...     return sum(x.nbytes for x in jax.tree.leaves(soln.interpolation))
...
>>> size(trimmed) < size(soln) / 50
True
>>> ts = jnp.linspace(0.0, 6.0, 500)
>>> def error(small):
...     return float(jnp.max(jnp.abs(small.evaluate(ts) - soln.evaluate(ts))))
...
>>> error(trimmed) < 1e-14
True
```

## Go below the number of steps

If you need it smaller still, pass fewer intervals than the solve took steps.
`subsample` then samples the curve at evenly spaced times and joins the samples
with cubics, which adds an error. The solver's tolerance does not bound that
error, so measure it on your problem, and raise `max_steps` until it is small
enough:

```pycon
>>> error(subsample(soln, max_steps=8)) < 2e-3
True
>>> error(subsample(soln, max_steps=16)) < 1e-4
True
```

Do this only for smooth solutions. Jumps and stochastic paths do not survive the
resampling.

## Shrink a batch

If you declared the batch with `y0_core_ndim`, or wrapped it in a
`VectorizedDenseInterpolation` after a `jax.vmap`, pass it as it is. If it is a
batch of plain diffrax solutions from `jax.vmap`, map `subsample` over it:

```pycon
>>> @jax.vmap
... def solve(y0):
...     return dfx.diffeqsolve(
...         term, dfx.Dopri5(), 0.0, 1.0, 0.1, y0, saveat=dfx.SaveAt(dense=True)
...     )
...
>>> batch = solve(jnp.eye(2))
>>> small = jax.vmap(lambda s: subsample(s, max_steps=16))(batch)
>>> small.interpolation.ts.shape
(2, 17)
```

## Free the memory

`subsample` returns a new solution and leaves the original alone. The memory is
freed only when nothing refers to the original any more, so rebind the name or
`del` it.

The solve itself still needs room for the full solution. If a batch does not fit
in memory, call `subsample` inside the function you pass to `jax.lax.map`. It
solves one element at a time and keeps only the small solutions. Leave
`vectorize_interpolation` out of that function, and wrap the result afterwards:

```pycon
>>> from diffraxtra import VectorizedDenseInterpolation
>>> def solve_small(y0):
...     saveat = dfx.SaveAt(dense=True)
...     soln = solver(term, t0=0.0, t1=6.0, dt0=0.01, y0=y0, saveat=saveat)
...     return subsample(soln, max_steps=64)
...
>>> small = jax.lax.map(solve_small, jnp.eye(2))
>>> small = VectorizedDenseInterpolation.apply_to_solution(small)
>>> small.evaluate(jnp.linspace(0.0, 6.0, 5)).shape
(2, 5, 2)
```

`jax.vmap` returns the small ones too, but it holds all the full ones at once to
make them. If you give the solver itself a lower `max_steps`, the full solution
is smaller in every case.

Saved arrays such as `soln.ys` are not changed. To save fewer of them, change
`diffrax.SaveAt`.

## See also

- [What `subsample` keeps](../explanation/subsample.md) explains where the error
  comes from.
- [`examples/subsample_orbits.py`](https://github.com/GalacticDynamics/diffraxtra/blob/main/examples/subsample_orbits.py)
  measures the storage and the error for two orbits.

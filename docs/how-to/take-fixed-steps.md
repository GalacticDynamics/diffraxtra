---
description:
  Take an exact number of fixed steps, and differentiate through them once or
  twice with ScanAdjoint.
---

# How to take fixed steps and differentiate them

This guide shows you how to run a solve with an exact number of steps, take its
gradient or Hessian, save along the way, and export it.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> from diffraxtra import DiffEqSolver, ScanAdjoint, fixed_steps
>>> term = dfx.ODETerm(lambda t, y, rate: -rate * y)
```

## Take a number of steps

`fixed_steps` takes the start, the step size and the number of steps. Pass the
controller it returns to the solver, and the two times to the call:

```pycon
>>> t0, t1, grid, _ = fixed_steps(0.0, 0.01, 100)
>>> solver = DiffEqSolver(dfx.Tsit5(), stepsize_controller=grid)
>>> soln = solver(term, t0=t0, t1=t1, y0=1.0, args=2.0)
>>> soln.ys.round(4)
Array([0.1353], dtype=float64)
>>> int(soln.stats["num_steps"])
100
```

The fourth value is `max_steps`. Pass it if you call `diffrax.diffeqsolve`
yourself: `ScanAdjoint` needs the exact number, and diffrax's default of 4096 is
too few for a longer grid. A `DiffEqSolver` reads it off the grid.

If you want to go backward in time, pass a negative step size. If the start or
the step size is a traced value, call `fixed_steps` inside the function you
transform. The number of steps must be a plain integer.

If you trace the start under `jax.jit`, trace the step size as well, for example
by making it another argument of the function. With a constant step size,
diffrax can reject the grid with "Must have `t0==ts[0]` and `t1==ts[-1]`".

## Take a Hessian

Reverse mode works with any solver, because diffrax's default adjoint supports
it. A Hessian also needs forward mode, which the default does not have. Set
`adjoint=ScanAdjoint()`:

```pycon
>>> solver = DiffEqSolver(dfx.Tsit5(), stepsize_controller=grid, adjoint=ScanAdjoint())
>>> def final(rate):
...     return solver(term, t0=t0, t1=t1, y0=1.0, args=rate).ys[-1]
...
>>> jax.grad(final)(2.0).round(4)  # -exp(-2)
Array(-0.1353, dtype=float64...)
>>> jax.hessian(final)(2.0).round(4)  # exp(-2)
Array(0.1353, dtype=float64...)
```

`ScanAdjoint` needs fixed steps. If you need both modes through an adaptive
solve, use `diffrax.DirectAdjoint`, which
[diffrax's page on adjoints](https://docs.kidger.site/diffrax/api/adjoints/)
describes. [Fixed steps](../reference/fixed-steps.md) lists what else
`ScanAdjoint` does not support.

## Save along the way

If the times you want are on the grid, save every `k` steps with
`SaveAt(steps=k)`:

```pycon
>>> soln = solver(
...     term, t0=t0, t1=t1, y0=1.0, args=2.0, saveat=dfx.SaveAt(t0=True, steps=25)
... )
>>> soln.ts.round(6)
Array([0.  , 0.25, 0.5 , 0.75, 1.  ], dtype=float64)
```

If they fall between grid points, use `SaveAt(ts=...)`. It costs more, because
every step then evaluates its interpolant, and it allows at most two save times
in each step.

## Choose the block size

`ScanAdjoint` keeps the state at the start of each block of steps for the
backward pass, and recomputes the steps inside a block. By default the block
size is close to the square root of the number of steps, so there are about as
many blocks as steps in a block. A step keeps its solver's stages as well as its
state, so if you are short of memory and your solver has many stages, try a
smaller `checkpoint_every`.

If you save with `SaveAt(steps=k)`, saving adds no work to the steps when the
block size divides `k`. The default looks for such a size near the square root.
If `k` has no divisor there, you can set one yourself. Here there are 100 steps
and we save every 4, which is well below the square root:

```pycon
>>> solver = DiffEqSolver(
...     dfx.Tsit5(), stepsize_controller=grid, adjoint=ScanAdjoint(checkpoint_every=4)
... )
>>> def total(rate):
...     saveat = dfx.SaveAt(steps=4)
...     return solver(term, t0=t0, t1=t1, y0=1.0, args=rate, saveat=saveat).ys.sum()
...
>>> jax.grad(total)(2.0).round(4)
Array(-3.7763, dtype=float64...)
```

## Export a solve

`jax.export` cannot serialise the callback that raises an error from compiled
code. Set `EQX_ON_ERROR=nan` in the environment before Python starts, and a
failed check returns `nan` instead of raising:

```bash
EQX_ON_ERROR=nan python export_my_solve.py
```

Look for `nan` in `soln.ys` afterwards, since no error will tell you that a
check failed. Integers have no `nan`, so `soln.result` and the counts in
`soln.stats` hold the largest integer instead.

## See also

- [How `ScanAdjoint` works](../explanation/scan-adjoint.md)
- [Fit an oscillator to data](../tutorials/fit.md) uses a Hessian for a fit and
  its uncertainties.

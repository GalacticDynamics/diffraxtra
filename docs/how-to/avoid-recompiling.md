---
description: Keep a DiffEqSolver from compiling again on every call.
---

# How to avoid recompiling

This guide shows you how to call a solver many times and compile it once. A
`DiffEqSolver` call is already compiled with `equinox.filter_jit`, which traces
arrays and treats everything else as part of the compile cache key. A call
compiles again whenever something that is not an array changes.

To see when that happens, count how often JAX traces the vector field:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> from diffraxtra import DiffEqSolver
>>> traces = 0
>>> def field(t, y, args):
...     global traces
...     traces += 1
...     return -y
...
>>> term = dfx.ODETerm(field)
>>> solver = DiffEqSolver(dfx.Dopri5())
>>> def compiles(**kw):
...     """Whether this call traced the field, and so compiled."""
...     before = traces
...     _ = solver(term, **{"t0": 0.0, "t1": 1.0, "dt0": 0.1} | kw)
...     return traces > before
...
```

If the field is traced, the call was compiled. The reverse does not always hold,
because JAX can compile again and reuse an earlier trace of the field. To see
every compilation, turn on JAX's log with
`jax.config.update("jax_log_compiles", True)`.

## Pass numbers that change as arrays

A Python number is not an array, so each new value compiles again. This goes for
`y0`, `t0`, `t1`, `dt0`, and the numbers in `args`:

```pycon
>>> compiles(y0=1.0), compiles(y0=2.0)
(True, True)
>>> compiles(y0=jnp.array(1.0)), compiles(y0=jnp.array(2.0))
(True, False)
```

A change of shape or dtype still compiles again. The same rule holds for numbers
inside the solver, such as a controller's `rtol`. If you sweep over tolerances,
make them arrays.

## Define the vector field once

A function is compared by identity. A `lambda` written inside a loop is a new
function each time round, and so is a function defined inside another one.
Define the field and its term outside, and pass what changes through `args`:

```pycon
>>> decay = dfx.ODETerm(lambda t, y, rate: -rate * y)
>>> for rate in jnp.array([1.0, 2.0]):
...     print(solver(decay, t0=0.0, t1=1.0, dt0=0.01, y0=1.0, args=rate).ys.round(3))
...
[0.368]
[0.135]
```

## Keep the static arguments fixed

`max_steps`, `throw`, `vectorize_interpolation`, `y0_core_ndim` and
`loop_strategy` cannot be arrays, so each new value of these compiles again. If
an adaptive solve takes a varying number of steps, pick one bound that covers
every call. A `fixed_steps` grid compiles again whenever its number of steps
changes, because the grid is an array of another shape.

Building the solver again does not matter, as long as the new one equals the
old:

```pycon
>>> y0 = jnp.array(1.0)
>>> compiles(y0=y0)
False
>>> solver = DiffEqSolver(dfx.Dopri5())
>>> compiles(y0=y0)
False
```

## Compile the larger function

If you call the solver inside a loop or a loss function, compile that function
with `jax.jit`. Inside it the values are traced anyway, and JAX can optimise
across calls. Wrapping a single solver call in `jax.jit` saves no compilation if
its arguments are arrays, since it is compiled already. It can make a small
solve start sooner, because the call then skips some Python code.

## See also

- [How to build a solver and override it for one call](build-a-solver.md)
- [`equinox.filter_jit`](https://docs.kidger.site/equinox/api/transformations/#equinox.filter_jit)
  in Equinox's documentation.

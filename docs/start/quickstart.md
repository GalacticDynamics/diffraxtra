---
description: Install diffraxtra, solve an equation and evaluate the solution.
---

# Quick start

Install diffraxtra from PyPI. It needs Python 3.11 or newer, and brings
[diffrax](https://docs.kidger.site/diffrax/) with it.

```bash
pip install diffraxtra
```

The examples on this site use 64-bit floats, which JAX turns off by default:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
```

Put a diffrax solver and a step size controller together in a `DiffEqSolver`:

```pycon
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> from diffraxtra import DiffEqSolver
>>> solver = DiffEqSolver(
...     dfx.Dopri5(), stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-8)
... )
```

Then call it on an equation. Here it is \(\mathrm{d}y/\mathrm{d}t = -y\) with
\(y(0) = 1\), so \(y(3) = e^{-3} \approx 0.0498\):

```pycon
>>> term = dfx.ODETerm(lambda t, y, args: -y)
>>> soln = solver(term, t0=0.0, t1=3.0, dt0=0.1, y0=1.0)
>>> soln.ys.round(4)
Array([0.0498], dtype=float64)
```

`soln` is an ordinary `diffrax.Solution`. To get the solution at any time, ask
for dense output and pass `vectorize_interpolation=True`. `evaluate` then takes
an array of times of any shape:

```pycon
>>> soln = solver(
...     term,
...     t0=0.0,
...     t1=3.0,
...     dt0=0.1,
...     y0=1.0,
...     saveat=dfx.SaveAt(dense=True),
...     vectorize_interpolation=True,
... )
>>> soln.evaluate(jnp.array([[0.0, 1.0], [2.0, 3.0]])).round(4)
Array([[1.    , 0.3679],
       [0.1353, 0.0498]], dtype=float64)
```

## Next steps

- [Solve and plot an orbit](../tutorials/orbit.md) is the first lesson.
- [Is diffraxtra right for you?](is-it-right.md) says which tool fits which
  problem, and when diffrax alone is enough.
- [How-to guides](../how-to/index.md) answer one question each.

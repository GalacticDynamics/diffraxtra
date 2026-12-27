---
description:
  Fit the frequency and damping of an oscillator to noisy data with Newton's
  method, using the gradient and Hessian of a fixed-step solve.
---

# Fit an oscillator to data

In this tutorial we will make noisy measurements of a damped oscillator, then
recover its frequency and damping from them. We will use Newton's method, which
needs the gradient and the Hessian of the misfit, so we will differentiate
through the solver twice. At the end we will have the best-fit curve and an
uncertainty for each parameter. You need diffraxtra and matplotlib:

```bash
pip install diffraxtra matplotlib
```

## Take a fixed number of steps

First, the imports:

```pycon exec="on" source="console" session="fit"
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> import matplotlib.pyplot as plt
>>> from diffraxtra import DiffEqSolver, ScanAdjoint, fixed_steps
```

We will take 200 steps of size 0.05, starting at time 0. `fixed_steps` works out
the grid:

```pycon exec="on" source="console" session="fit"
>>> t0, t1, grid, _ = fixed_steps(0.0, 0.05, 200)
>>> float(t1.round(6))
10.0
```

`grid` is a step size controller that lands on exactly those times. We put it in
a solver, together with `ScanAdjoint`, which lets JAX take second derivatives
through the solve:

```pycon exec="on" source="console" session="fit"
>>> solver = DiffEqSolver(dfx.Tsit5(), stepsize_controller=grid, adjoint=ScanAdjoint())
```

## Write the model

The oscillator obeys \(\ddot x = -\omega^2 x - 2\gamma \dot x\). We pack the
frequency \(\omega\) and the damping \(\gamma\) into one array of parameters,
and save the state every 5 steps:

```pycon exec="on" source="console" session="fit"
>>> def oscillator(t, y, params):
...     x, v = y
...     omega, gamma = params
...     return jnp.array([v, -(omega**2) * x - 2 * gamma * v])
...
>>> def model(params):
...     soln = solver(
...         dfx.ODETerm(oscillator),
...         t0=t0,
...         t1=t1,
...         y0=jnp.array([1.0, 0.0]),
...         args=params,
...         saveat=dfx.SaveAt(steps=5),
...     )
...     return soln.ts, soln.ys[:, 0]
...
```

## Make some data

Our true oscillator has \(\omega = 1\) and \(\gamma = 0.15\). We add noise with
a standard deviation of 0.05 to its 40 saved positions:

```pycon exec="on" source="console" session="fit"
>>> truth = jnp.array([1.0, 0.15])
>>> sigma = 0.05
>>> ts, x_true = model(truth)
>>> data = x_true + sigma * jax.random.normal(jax.random.key(0), ts.shape)
>>> data.shape
(40,)
```

From here on we pretend not to know `truth`.

## Measure the misfit

The misfit is half of \(\chi^2\), which is smallest at the best fit. We start
from a guess that is 10% too high in frequency and too low in damping:

```pycon exec="on" source="console" session="fit"
>>> def misfit(params):
...     _, x = model(params)
...     return 0.5 * jnp.sum(((x - data) / sigma) ** 2)
...
>>> guess = jnp.array([1.1, 0.1])
>>> misfit(guess).round(1)
Array(345.6, dtype=float64)
```

## Walk downhill with Newton's method

Each step of Newton's method solves a linear system made of the Hessian and the
gradient. JAX gives us both from `misfit`:

```pycon exec="on" source="console" session="fit"
>>> @jax.jit
... def newton_step(params):
...     gradient = jax.grad(misfit)(params)
...     hessian = jax.hessian(misfit)(params)
...     return params - jnp.linalg.solve(hessian, gradient)
...
>>> params = guess
>>> for _ in range(6):
...     params = newton_step(params)
...     print(params.round(4), misfit(params).round(2))
...
[1.0073 0.1255] 36.79
[1.0074 0.147 ] 20.85
[1.0089 0.1526] 20.22
[1.009 0.153] 20.22
[1.009 0.153] 20.22
[1.009 0.153] 20.22
```

Notice how fast it settles. After four steps the parameters no longer change in
the digits we print, and the misfit is about 20, which is what we expect for 40
measurements.

## Get the uncertainties

Near the best fit, the inverse of the Hessian is the covariance matrix of the
parameters. The square roots of its diagonal are the uncertainties:

```pycon exec="on" source="console" session="fit"
>>> covariance = jnp.linalg.inv(jax.hessian(misfit)(params))
>>> jnp.sqrt(jnp.diag(covariance)).round(4)
Array([0.0056, 0.0054], dtype=float64)
```

So we found \(\omega = 1.009 \pm 0.006\) and \(\gamma = 0.153 \pm 0.005\). The
true values, 1 and 0.15, are both within two of these uncertainties.

## Draw the fit

```pycon exec="on" source="console" session="fit"
>>> fig, ax = plt.subplots(figsize=(7, 3.8))
>>> _ = ax.errorbar(ts, data, yerr=sigma, fmt="o", ms=4, color="black", label="data")
>>> _ = ax.plot(ts, model(guess)[1], "--", label="first guess")
>>> _ = ax.plot(ts, model(params)[1], label="best fit")
>>> _ = ax.set(xlabel="time", ylabel="position")
>>> _ = ax.legend()
```

```python exec="on" html="on" session="fit"
import sys

sys.path.insert(0, "docs/_static")
from figure import to_svg

print(
    to_svg(
        fig,
        "Noisy positions of a damped oscillator against time. The dashed first guess drifts ahead of the points; the solid best fit goes through them.",
    )
)
```

The dashed blue line is where we started. It swings too fast, so it runs ahead
of the points. The orange line is the best fit, and it goes through them.

You have fitted a differential equation to data, with uncertainties, in six
Newton steps.

## Where to go from here

- [How to take fixed steps and differentiate them](../how-to/take-fixed-steps.md)
  covers other ways to save, and what `ScanAdjoint` does not support.
- [How `ScanAdjoint` works](../explanation/scan-adjoint.md) explains how it can
  run in both modes of automatic differentiation.

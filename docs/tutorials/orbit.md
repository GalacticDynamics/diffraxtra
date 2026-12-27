---
description:
  Build a DiffEqSolver, integrate two orbits around a point mass with it and
  draw them from the dense output.
---

# Solve and plot an orbit

In this tutorial we will integrate the orbit of a small body around a point mass
and draw it. We will build one `DiffEqSolver`, use it for two orbits, and
evaluate each solution at a few hundred times in one call. You need diffraxtra
and matplotlib:

```bash
pip install diffraxtra matplotlib
```

## Write down the equation

First, turn on 64-bit floats and import what we need:

```pycon exec="on" source="console" session="orbit"
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> import matplotlib.pyplot as plt
>>> from diffraxtra import DiffEqSolver
```

The body moves in a plane, so its state is four numbers: the position \((x, y)\)
and the velocity \((v_x, v_y)\). We choose units in which the point mass has
\(GM = 1\), so the acceleration is \(-\mathbf{q} / |\mathbf{q}|^3\):

```pycon exec="on" source="console" session="orbit"
>>> def gravity(t, w, args):
...     q, v = w[:2], w[2:]
...     return jnp.concatenate([v, -q / jnp.linalg.norm(q) ** 3])
...
>>> term = dfx.ODETerm(gravity)
```

## Build the solver

A `DiffEqSolver` holds the parts of a solve that stay the same from one problem
to the next. We give it diffrax's `Dopri8` method and a controller that picks
the step sizes:

```pycon exec="on" source="console" session="orbit"
>>> solver = DiffEqSolver(
...     dfx.Dopri8(), stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-8)
... )
```

Now we start the body at \((1, 0)\), moving up at a speed of 0.8, and follow it
for 10 units of time:

```pycon exec="on" source="console" session="orbit"
>>> w0 = jnp.array([1.0, 0.0, 0.0, 0.8])
>>> soln = solver(term, t0=0.0, t1=10.0, dt0=0.01, y0=w0)
>>> soln.ts
Array([10.], dtype=float64)
>>> soln.ys.round(3)
Array([[-0.45 , -0.161,  0.421, -1.627]], dtype=float64)
```

We asked for nothing else, so the solution holds only the final state. Notice
that both arrays have a leading dimension of 1, for the one saved time.

## Ask for the whole curve

To draw the orbit we need the state at many times. We solve again, and this time
we keep the dense output:

```pycon exec="on" source="console" session="orbit"
>>> def orbit(w0):
...     return solver(
...         term,
...         t0=0.0,
...         t1=10.0,
...         dt0=0.01,
...         y0=w0,
...         saveat=dfx.SaveAt(dense=True),
...         vectorize_interpolation=True,
...     )
...
>>> soln = orbit(w0)
```

`vectorize_interpolation=True` lets us evaluate the solution at a whole array of
times:

```pycon exec="on" source="console" session="orbit"
>>> ts = jnp.linspace(0.0, 10.0, 400)
>>> ws = soln.evaluate(ts)
>>> ws.shape
(400, 4)
```

There is one row for each time, and each row is a state.

## Check the energy

Gravity conserves the energy, so its value along the orbit tells us whether to
trust the solution. Let's compare it with the starting value:

```pycon exec="on" source="console" session="orbit"
>>> def energy(w):
...     speed2 = jnp.sum(w[..., 2:] ** 2, axis=-1)
...     return speed2 / 2 - 1 / jnp.linalg.norm(w[..., :2], axis=-1)
...
>>> energy(w0).round(3)
Array(-0.68, dtype=float64)
>>> bool(jnp.max(jnp.abs(energy(ws) - energy(w0))) < 1e-6)
True
```

At all 400 times the energy stays within a millionth of where it began.

## Draw two orbits

The solver does not know about any particular orbit, so we can use it again. We
start a second body from the same place, a little faster, and draw both:

```pycon exec="on" source="console" session="orbit"
>>> faster = orbit(jnp.array([1.0, 0.0, 0.0, 1.1]))
>>> fig, ax = plt.subplots(figsize=(6, 4.5))
>>> for label, s in {"speed 0.8": soln, "speed 1.1": faster}.items():
...     x, y = s.evaluate(ts)[:, :2].T
...     _ = ax.plot(x, y, label=label)
...
>>> _ = ax.plot(0, 0, "o", color="black")
>>> _ = ax.set(xlabel="x", ylabel="y", aspect="equal")
>>> _ = ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
```

```python exec="on" html="on" session="orbit"
import sys

sys.path.insert(0, "docs/_static")
from figure import to_svg

print(
    to_svg(
        fig,
        "Two ellipses that touch at the starting point, x = 1. The slower one is smaller and lies inside the other. The point mass is at a focus of both.",
    )
)
```

The dot is the point mass. The blue orbit starts too slowly for a circle, so it
falls inward from the point where the two curves touch. The orange one starts
too fast, so it climbs outward from there.

You now have a solver you can call on any starting state, and a solution you can
evaluate at any array of times.

## Where to go from here

- [Solve a batch of pendulums](batch.md) solves many starting states in one
  call.
- [How to evaluate a solution at many times](../how-to/evaluate-at-many-times.md)
  covers batches of solutions and arrays of times of any shape.
- [What diffraxtra adds to diffrax](../explanation/diffraxtra-and-diffrax.md)
  explains why the solver is an object.

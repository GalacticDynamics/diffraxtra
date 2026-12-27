---
description:
  Release four pendulums from different angles, solve them in one call, and
  compare shared steps with per-element steps.
---

# Solve a batch of pendulums

In this tutorial we will release four pendulums from different angles, solve all
four in one call, and draw how they swing. Then we will change one setting, so
that each pendulum gets its own step sizes, and see what that does to the number
of steps. You need diffraxtra and matplotlib:

```bash
pip install diffraxtra matplotlib
```

## Set up one pendulum

First, the imports:

```pycon exec="on" source="console" session="batch"
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import dataclasses
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> import jaxmore.loop_strategies as lstrat
>>> import matplotlib.pyplot as plt
>>> from diffraxtra import DiffEqSolver
```

The state of a pendulum is its angle \(\theta\) and its angular velocity
\(\omega\), and it obeys \(\ddot\theta = -\sin\theta\). We write the equation so
that it works on the last dimension of the state, whatever comes before it:

```pycon exec="on" source="console" session="batch"
>>> def pendulum(t, y, args):
...     angle, velocity = y[..., 0], y[..., 1]
...     return jnp.stack([velocity, -jnp.sin(angle)], axis=-1)
...
>>> term = dfx.ODETerm(pendulum)
>>> solver = DiffEqSolver(
...     dfx.Dopri5(), stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-6)
... )
```

## Stack the starting states

We release the pendulums at rest from four angles, in radians. The last one
hangs almost upside down:

```pycon exec="on" source="console" session="batch"
>>> angles = jnp.array([0.5, 1.5, 2.5, 3.1])
>>> y0 = jnp.stack([angles, jnp.zeros(4)], axis=-1)
>>> y0.shape
(4, 2)
```

Each row is one pendulum. We tell the solver so with `y0_core_ndim=1`: the last
dimension belongs to one pendulum, and the dimension in front counts pendulums.

```pycon exec="on" source="console" session="batch"
>>> ts = jnp.linspace(0.0, 20.0, 201)
>>> def swing(solver):
...     return solver(
...         term,
...         t0=0.0,
...         t1=20.0,
...         dt0=0.1,
...         y0=y0,
...         saveat=dfx.SaveAt(ts=ts),
...         y0_core_ndim=1,
...     )
...
>>> together = swing(solver)
>>> together.ys.shape
(4, 201, 2)
```

We get 4 pendulums, 201 times and 2 numbers for the state, in that order.

## Draw them

```pycon exec="on" source="console" session="batch"
>>> fig, ax = plt.subplots(figsize=(7, 3.8))
>>> for start, y in zip(angles, together.ys):
...     _ = ax.plot(ts, y[:, 0], label=f"{start:.1f} rad")
...
>>> _ = ax.set(xlabel="time", ylabel="angle [rad]")
>>> _ = ax.legend(title="released at", loc="upper left", bbox_to_anchor=(1, 1))
```

```python exec="on" html="on" session="batch"
import sys

sys.path.insert(0, "docs/_static")
from figure import to_svg

print(
    to_svg(
        fig,
        "Angle against time for four pendulums. The larger the starting angle, the longer the period. The one released at 3.1 radians waits near the top, then swings down fast.",
    )
)
```

The larger the swing, the longer it takes. Look at the red curve, released at
3.1 radians: it stays near the top for a while, falls through the bottom
quickly, and waits again on the other side.

## Count the steps

How many steps did the solver take? The solution has a count for each pendulum:

```pycon exec="on" source="console" session="batch"
>>> together.stats["num_steps"].tolist()
[75, 75, 75, 75]
```

All four numbers are the same. By default the solver treats the batch as one
system with one step size, so the pendulums took every step together.

Now let's give each pendulum its own step sizes. We keep everything else and
change only the solver's `loop_strategy`:

```pycon exec="on" source="console" session="batch"
>>> each = dataclasses.replace(solver, loop_strategy=lstrat.VMap)
>>> apart = swing(each)
>>> apart.stats["num_steps"].tolist()
[58, 72, 72, 66]
```

Now the counts differ. The pendulum with the small, gentle swing in the first
row needs the fewest steps. The result has the same shape as before, and the two
sets of curves agree to better than a hundredth of a radian:

```pycon exec="on" source="console" session="batch"
>>> apart.ys.shape
(4, 201, 2)
>>> bool(jnp.max(jnp.abs(apart.ys - together.ys)) < 0.01)
True
```

You have solved a batch two ways without changing the equation or the code that
reads the answer.

## Where to go from here

- [Fit an oscillator to data](fit.md) differentiates through a solve.
- [How to choose a loop strategy](../how-to/choose-a-loop-strategy.md) says
  which one to use.
- [One system or many](../explanation/one-system-or-many.md) explains why the
  step counts differ.

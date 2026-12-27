---
description:
  Extras for diffrax, namely solver objects, batched solves and dense output,
  and fixed-step solves you can differentiate twice.
hide:
  - navigation
  - toc
---

# diffraxtra

diffraxtra is a small set of extras for
[diffrax](https://docs.kidger.site/diffrax/), the differential equation library
for JAX. diffrax does the numerical work. diffraxtra gives you

- `DiffEqSolver`, which holds the method, the tolerances and the rest of the
  setup in one object that you can pass around and call on an equation;
- batches, solved in one call as one system or each with its own steps;
- `VectorizedDenseInterpolation`, which evaluates one solution or a batch at any
  array of times, and `subsample`, which makes dense output smaller;
- `fixed_steps` and `ScanAdjoint`, for fixed-step solves with gradients and
  Hessians.

```bash
pip install diffraxtra
```

## A first look

Solve \(\mathrm{d}y/\mathrm{d}t = -y\) for two starting values, and evaluate
both solutions at three times:

```pycon
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> from diffraxtra import DiffEqSolver
>>> solver = DiffEqSolver(
...     dfx.Dopri5(), stepsize_controller=dfx.PIDController(rtol=1e-5, atol=1e-5)
... )
>>> soln = solver(
...     dfx.ODETerm(lambda t, y, args: -y),
...     t0=0.0,
...     t1=3.0,
...     dt0=0.1,
...     y0=jnp.array([1.0, 2.0]),
...     saveat=dfx.SaveAt(dense=True),
...     y0_core_ndim=0,
... )
>>> print(soln.evaluate(jnp.array([0.0, 1.0, 2.0])).round(2))
[[1.   0.37 0.14]
 [2.   0.74 0.27]]
```

There is one row for each starting value and one column for each time.

## Where to go

- If you are new here, read the [quick start](start/quickstart.md), then
  [solve and plot an orbit](tutorials/orbit.md).
- [Is diffraxtra right for you?](start/is-it-right.md) helps you decide, and
  says when diffrax alone is enough.
- The [how-to guides](how-to/index.md) each answer one question.
- The [reference](reference/index.md) has every public name, the output shapes
  and the errors.
- The [explanation](explanation/index.md) covers the ideas behind the package.

## Citation

If you use diffraxtra in your work, please cite
[its Zenodo record](https://zenodo.org/doi/10.5281/zenodo.14806581).

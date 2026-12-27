<h1 align='center'> diffraxtra </h1>
<h3 align="center"><code>diffrax</code> extras</h3>

<p align="center">
    <a href="https://pypi.org/project/diffraxtra/"> <img alt="PyPI: diffraxtra" src="https://img.shields.io/pypi/v/diffraxtra?style=flat" /> </a>
    <a href="https://pypi.org/project/diffraxtra/"> <img alt="PyPI versions: diffraxtra" src="https://img.shields.io/pypi/pyversions/diffraxtra" /> </a>
    <a href="https://pypi.org/project/diffraxtra/"> <img alt="diffraxtra license" src="https://img.shields.io/github/license/GalacticDynamics/diffraxtra" /> </a>
</p>
<p align="center">
    <a href="https://github.com/GalacticDynamics/diffraxtra/actions"> <img alt="CI status" src="https://github.com/GalacticDynamics/diffraxtra/workflows/CI/badge.svg" /> </a>
    <a href="https://codecov.io/gh/GalacticDynamics/diffraxtra"> <img alt="codecov" src="https://codecov.io/gh/GalacticDynamics/diffraxtra/graph/badge.svg" /> </a>
    <a href="https://scientific-python.org/specs/spec-0000/"> <img alt="ruff" src="https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038" /> </a>
    <a href="https://docs.astral.sh/ruff/"> <img alt="ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json" /> </a>
    <a href="https://pre-commit.com"> <img alt="pre-commit" src="https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit" /> </a>
</p>

---

Extras for [diffrax][diffrax-link], the differential equation library for JAX:

- `DiffEqSolver`: the method, the tolerances and the rest of a solve's setup in
  one object that you call on an equation, for one initial condition or a batch.
- `VectorizedDenseInterpolation`: dense output that you can evaluate at an array
  of times of any shape, for one solution or a batch, and `subsample`, which
  makes it smaller.
- `fixed_steps` and `ScanAdjoint`: solves with an exact number of steps, with
  both reverse- and forward-mode autodiff.

**[Read the documentation][docs-link]** for tutorials, how-to guides and the API
reference.

## Installation

[![PyPI platforms][pypi-platforms]][pypi-link]
[![PyPI version][pypi-version]][pypi-link]

```bash
pip install diffraxtra
```

## Example

```pycon
>>> import diffrax as dfx
>>> import jax.numpy as jnp
>>> from diffraxtra import DiffEqSolver

>>> solver = DiffEqSolver(
...     dfx.Dopri5(), stepsize_controller=dfx.PIDController(rtol=1e-5, atol=1e-5)
... )
>>> term = dfx.ODETerm(lambda t, y, args: -y)
>>> soln = solver(term, t0=0.0, t1=3.0, dt0=0.1, y0=1.0,
...               saveat=dfx.SaveAt(dense=True), vectorize_interpolation=True)
>>> print(soln.evaluate(jnp.array([[0.0, 1.0], [2.0, 3.0]])).round(2))
[[1.   0.37]
 [0.14 0.05]]
```

## Citation

[![DOI][zenodo-badge]][zenodo-link]

If you enjoyed using this library and would like to cite the software you use
then click the link above.

## Development

[![Actions Status][actions-badge]][actions-link]
[![codecov][codecov-badge]][codecov-link]
[![SPEC 0 — Minimum Supported Dependencies][spec0-badge]][spec0-link]
[![pre-commit][pre-commit-badge]][pre-commit-link]
[![ruff][ruff-badge]][ruff-link]

We welcome contributions!

Contributors and AI assistants: this repository ships a queryable code graph —
see [CONTRIBUTING.md](.github/CONTRIBUTING.md#the-code-graph).

<!-- prettier-ignore-start -->
[actions-badge]:            https://github.com/GalacticDynamics/diffraxtra/workflows/CI/badge.svg
[actions-link]:             https://github.com/GalacticDynamics/diffraxtra/actions
[codecov-badge]:            https://codecov.io/gh/GalacticDynamics/diffraxtra/graph/badge.svg
[codecov-link]:             https://codecov.io/gh/GalacticDynamics/diffraxtra
[pre-commit-badge]:         https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit
[pre-commit-link]:          https://pre-commit.com
[pypi-link]:                https://pypi.org/project/diffraxtra/
[pypi-platforms]:           https://img.shields.io/pypi/pyversions/diffraxtra
[pypi-version]:             https://img.shields.io/pypi/v/diffraxtra
[ruff-badge]:               https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json
[ruff-link]:                https://docs.astral.sh/ruff/
[spec0-badge]:              https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038
[spec0-link]:               https://scientific-python.org/specs/spec-0000/
[zenodo-badge]:             https://zenodo.org/badge/DOI/10.5281/zenodo.14806581.svg
[zenodo-link]:              https://zenodo.org/doi/10.5281/zenodo.14806581


[diffrax-link]: https://docs.kidger.site/diffrax/
[docs-link]:    https://diffraxtra.readthedocs.io

<!-- prettier-ignore-end -->

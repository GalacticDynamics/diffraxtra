"""Tests for `AbstractDiffEqSolver.loop_strategy` and the batched solve."""

import dataclasses
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
import pytest

from diffraxtra import AbstractDiffEqSolver, DiffEqSolver
from diffraxtra._src import batching


def test_loop_strategy_default_is_noloop():
    """The default keeps one `diffeqsolve` over the whole state."""
    assert DiffEqSolver(dfx.Dopri5()).loop_strategy is lstrat.NoLoop


def test_loop_strategy_set_and_replace():
    """The field is set at construction; `dataclasses.replace` changes it."""
    solver = DiffEqSolver(dfx.Dopri5(), loop_strategy=lstrat.VMap)
    assert solver.loop_strategy is lstrat.VMap
    other = dataclasses.replace(solver, loop_strategy=lstrat.Scan)
    assert other.loop_strategy is lstrat.Scan


def test_subclass_without_field_still_constructs():
    """A subclass written before the field existed keeps working."""

    class Mine(AbstractDiffEqSolver):
        solver: dfx.AbstractSolver[Any] = dfx.Dopri5()
        stepsize_controller: dfx.AbstractStepSizeController[Any, Any] = (
            dfx.ConstantStepSize()
        )
        adjoint: dfx.AbstractAdjoint = dfx.RecursiveCheckpointAdjoint()
        event: dfx.Event | None = None
        max_steps: int | None = eqx.field(default=4096, static=True)

    assert Mine().loop_strategy is lstrat.NoLoop


# ==========================================================
# Declaring a batch and resolving the strategy

term = dfx.ODETerm(lambda _t, y, _args: jax.tree.map(jnp.negative, y))


def test_mapping_strategy_requires_core_ndim():
    """A per-element strategy can't guess the batch, so it asks for it."""
    solver = DiffEqSolver(dfx.Dopri5(), loop_strategy=lstrat.VMap)
    with pytest.raises(ValueError, match="y0_core_ndim"):
        solver(term, t0=0.0, t1=1.0, dt0=0.1, y0=jnp.ones((4, 3)))


def test_batched_times_require_core_ndim():
    """Batched times can't run without a declared batch either."""
    solver = DiffEqSolver(dfx.Dopri5())
    with pytest.raises(ValueError, match="y0_core_ndim"):
        solver(term, t0=jnp.zeros(4), t1=1.0, dt0=0.1, y0=jnp.ones((4, 3)))


def test_noloop_batched_times_raises():
    """One solve can't have a different start time per element."""
    solver = DiffEqSolver(dfx.Dopri5())
    with pytest.raises(ValueError, match=r"VMap.*Scan"):
        solver(
            term, t0=jnp.zeros(4), t1=1.0, dt0=0.1, y0=jnp.ones((4, 3)), y0_core_ndim=1
        )


def test_resolve_determine():
    """`Determine` maps only when one solve is impossible."""
    assert batching.resolve(lstrat.Determine, times_batched=False) is lstrat.NoLoop
    assert batching.resolve(lstrat.Determine, times_batched=True) is lstrat.Determine
    assert batching.resolve(lstrat.Scan, times_batched=False) is lstrat.Scan


def test_batch_shape_per_leaf_core_ndim():
    """Each leaf of a pytree ``y0`` can have its own core ndim."""
    y0 = (jnp.ones((5, 3)), jnp.ones(5))
    core = batching.core_ndims(y0, (1, 0))
    assert batching.batch_shape(0.0, 1.0, y0, core) == (5,)
    assert batching.core_ndims(y0, 1) == (1, 1)


def test_without_core_ndim_unchanged():
    """Without ``y0_core_ndim`` a call is exactly `diffrax.diffeqsolve`."""
    solver = DiffEqSolver(dfx.Dopri5())
    got = solver(term, t0=0.0, t1=3.0, dt0=0.1, y0=jnp.ones((4, 3)))
    want = dfx.diffeqsolve(term, dfx.Dopri5(), 0.0, 3.0, 0.1, jnp.ones((4, 3)))
    assert got.ys.shape == want.ys.shape == (1, 4, 3)
    assert jnp.array_equal(got.ys, want.ys)


# ==========================================================
# NoLoop with a declared batch

ts = jnp.linspace(0, 1, 5)
saveat = dfx.SaveAt(ts=ts)


def test_noloop_batch_first():
    """One solve, laid out batch-first, with per-element result and stats."""
    solver = DiffEqSolver(dfx.Dopri5())
    y0 = jnp.arange(12.0).reshape(4, 3)
    soln = solver(term, t0=0.0, t1=1.0, dt0=0.1, y0=y0, saveat=saveat, y0_core_ndim=1)
    assert soln.ys.shape == (4, 5, 3)
    assert soln.ts.shape == (5,)
    assert soln.t0.shape == ()
    assert (soln.result == dfx.RESULTS.successful).shape == (4,)
    for leaf in jax.tree.leaves(soln.stats):
        assert leaf.shape == (4,)
        assert (leaf == leaf[0]).all()
    native = solver(term, t0=0.0, t1=1.0, dt0=0.1, y0=y0, saveat=saveat)
    assert jnp.array_equal(jnp.moveaxis(soln.ys, 1, 0), native.ys)


def test_noloop_unbatched_leaf_broadcasts():
    """A leaf with no batch dims still comes back with the whole batch."""
    solver = DiffEqSolver(dfx.Dopri5())
    y0 = (jnp.ones((4, 3)), jnp.ones(3))
    soln = solver(term, t0=0.0, t1=1.0, dt0=0.1, y0=y0, saveat=saveat, y0_core_ndim=1)
    assert soln.ys[0].shape == soln.ys[1].shape == (4, 5, 3)

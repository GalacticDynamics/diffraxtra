"""Tests for `AbstractDiffEqSolver.loop_strategy` and the batched solve."""

from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
import numpy as np
import optimistix as optx
import pytest

from diffraxtra import (
    AbstractDiffEqSolver,
    DiffEqSolver,
    ScanAdjoint,
    VectorizedDenseInterpolation,
    fixed_steps,
)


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
# Declaring a batch

term = dfx.ODETerm(lambda _t, y, _args: jax.tree.map(jnp.negative, y))


def test_batched_times_require_core_ndim():
    """Batched times can't run without a declared batch either."""
    solver = DiffEqSolver(dfx.Dopri5(), loop_strategy=lstrat.Determine)
    with pytest.raises(ValueError, match="y0_core_ndim"):
        solver(term, t0=jnp.zeros(4), t1=1.0, dt0=0.1, y0=jnp.ones((4, 3)))


@pytest.mark.parametrize("y0_core_ndim", [None, 1])
def test_noloop_batched_times_raises(y0_core_ndim):
    """One solve can't start each element at its own time, so it says that first."""
    solver = DiffEqSolver(dfx.Dopri5())
    with pytest.raises(ValueError, match=r"VMap.*Scan"):
        solver(
            term,
            t0=jnp.zeros(4),
            t1=1.0,
            dt0=0.1,
            y0=jnp.ones((4, 3)),
            y0_core_ndim=y0_core_ndim,
        )


@pytest.mark.parametrize(
    "y0_core_ndim", [{"a": 1, "c": 0}, np.int64(1), {"a": 1, "b": np.int64(0)}]
)
def test_bad_core_ndim_raises(y0_core_ndim):
    """``y0_core_ndim`` is a Python int, or Python ints shaped like ``y0``."""
    solver = DiffEqSolver(dfx.Dopri5(), loop_strategy=lstrat.VMap)
    y0 = {"a": jnp.ones((3, 2)), "b": jnp.ones(3)}
    with pytest.raises(TypeError, match="y0_core_ndim"):
        solver(term, t0=0.0, t1=1.0, dt0=0.1, y0=y0, y0_core_ndim=y0_core_ndim)


def test_core_ndim_too_large_raises():
    """A core ndim larger than a leaf's ndim is an error, not a wrong batch."""
    with pytest.raises(ValueError, match="y0_core_ndim=2"):
        DiffEqSolver(dfx.Dopri5())(
            term, t0=0.0, t1=1.0, dt0=0.1, y0=jnp.ones(3), y0_core_ndim=2
        )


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
    assert soln.ts.shape == (4, 5)
    assert soln.t0.shape == soln.t1.shape == (4,)
    assert jnp.array_equal(soln.ts[2], ts)
    assert (soln.result == dfx.RESULTS.successful).shape == (4,)
    for leaf in jax.tree.leaves(soln.stats):
        assert leaf.shape == (4,)
        assert (leaf == leaf[0]).all()
    native = solver(term, t0=0.0, t1=1.0, dt0=0.1, y0=y0, saveat=saveat)
    assert jnp.array_equal(jnp.moveaxis(soln.ys, 1, 0), native.ys)


all_strategies = pytest.mark.parametrize(
    "strategy", [lstrat.NoLoop, lstrat.VMap, lstrat.Scan]
)


@all_strategies
def test_per_leaf_core_ndim(strategy):
    """Each leaf keeps its own core dims; one with no batch gets the whole batch."""
    solver = DiffEqSolver(dfx.Dopri5(), loop_strategy=strategy)
    y0 = (jnp.ones((4, 3)), jnp.ones(3), jnp.ones(4))
    soln = solver(
        term, t0=0.0, t1=1.0, dt0=0.1, y0=y0, saveat=saveat, y0_core_ndim=(1, 1, 0)
    )
    assert [y.shape for y in soln.ys] == [(4, 5, 3), (4, 5, 3), (4, 5)]


# ==========================================================
# Per-element strategies

# `Vectorize` runs as `VMap` does; the tests that name it check that it stays so.
per_element = pytest.mark.parametrize("strategy", [lstrat.VMap, lstrat.Scan])
pid = dfx.PIDController(rtol=1e-8, atol=1e-8)


def loop_of_single_solves(y0, t0=0.0, t1=1.0, dt0=0.1, save=saveat):
    """Solve with one `diffrax.diffeqsolve` per element, for reference."""
    t0s, t1s = jnp.broadcast_to(t0, y0.shape[:-1]), jnp.broadcast_to(t1, y0.shape[:-1])
    return jnp.stack(
        [
            dfx.diffeqsolve(
                term,
                dfx.Dopri5(),
                t0s[i],
                t1s[i],
                dt0,
                y0[i],
                saveat=save,
                stepsize_controller=pid,
            ).ys
            for i in range(y0.shape[0])
        ]
    )


@pytest.mark.parametrize("strategy", [lstrat.VMap, lstrat.Vectorize, lstrat.Scan])
def test_per_element_layout_and_values(strategy):
    """Each element is its own solve, laid out like `NoLoop`."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    y0 = jnp.arange(1.0, 13.0).reshape(4, 3)
    soln = solver(term, t0=0.0, t1=1.0, dt0=0.1, y0=y0, saveat=saveat, y0_core_ndim=1)
    assert soln.ys.shape == (4, 5, 3)
    assert soln.ts.shape == (4, 5)
    assert soln.t0.shape == soln.t1.shape == (4,)
    assert (soln.result == dfx.RESULTS.successful).shape == (4,)
    for leaf in jax.tree.leaves(soln.stats):
        assert leaf.shape == (4,)
    assert jnp.allclose(soln.ys, loop_of_single_solves(y0), rtol=1e-12, atol=0)


# Stiff for an element whose first component starts above 100.
stiff = dfx.ODETerm(lambda _t, y, _a: -jnp.where(y[..., :1] > 100, 1e3, 1.0) * y)
calm_and_stiff = jnp.array([[1.0, 2.0, 3.0], [1e3, 2e3, 3e3]])


def first_element(strategy, y0):
    """Element 0's saved values, solved with ``strategy``."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    return solver(
        stiff, t0=0.0, t1=1.0, dt0=0.01, y0=y0, saveat=saveat, y0_core_ndim=1
    ).ys[0]


@per_element
def test_per_element_independent_of_batch_mates(strategy):
    """A stiff batch-mate leaves element 0 alone under a per-element strategy."""
    alone = first_element(strategy, calm_and_stiff[:1])
    together = first_element(strategy, calm_and_stiff)
    assert jnp.allclose(alone, together, rtol=1e-14, atol=0)


def test_determine_batched_times_per_element():
    """`Determine` solves per element with batched times, keeping their grids."""
    solver = DiffEqSolver(
        dfx.Dopri5(), stepsize_controller=pid, loop_strategy=lstrat.Determine
    )
    y0 = jnp.ones((4, 3))
    t0 = jnp.array([0.0, 0.1, 0.2, 0.3])
    soln = solver(
        term,
        t0=t0,
        t1=1.0,
        dt0=0.1,
        y0=y0,
        saveat=dfx.SaveAt(t0=True, t1=True),
        y0_core_ndim=1,
    )
    assert soln.ts.shape == (4, 2)
    assert soln.t0.shape == (4,)
    assert jnp.array_equal(soln.ts[:, 0], t0)
    want = loop_of_single_solves(y0, t0=t0, save=dfx.SaveAt(t0=True, t1=True))
    assert jnp.allclose(soln.ys, want, rtol=1e-12, atol=0)


@pytest.mark.parametrize("strategy", [lstrat.VMap, lstrat.Vectorize, lstrat.Scan])
def test_per_element_batched_times(strategy):
    """``t0`` and ``t1`` batched with different shapes broadcast into the batch."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    t0 = jnp.array([[0.0], [0.1]])  # (2, 1)
    t1 = jnp.array([1.0, 1.5, 2.0])  # (3,)
    y0 = jnp.ones(3)
    save = dfx.SaveAt(t0=True, t1=True)
    soln = solver(term, t0=t0, t1=t1, dt0=0.1, y0=y0, saveat=save, y0_core_ndim=1)
    assert soln.ys.shape == (2, 3, 2, 3)
    assert soln.ts.shape == (2, 3, 2)
    assert soln.t0.shape == soln.t1.shape == (2, 3)
    want = y0 * jnp.exp(-(t1 - t0))[..., None]
    assert jnp.allclose(soln.ys[:, :, -1], want, rtol=1e-6, atol=0)


def test_determine_scalar_times_is_noloop():
    """With scalar times `Determine` is one solve, which couples the elements."""
    together = first_element(lstrat.NoLoop, calm_and_stiff)
    assert jnp.array_equal(first_element(lstrat.Determine, calm_and_stiff), together)
    alone = first_element(lstrat.NoLoop, calm_and_stiff[:1])
    assert not jnp.allclose(alone, together, rtol=1e-12, atol=0)


# Every per-element strategy runs an empty batch with Scan, so VMap stands for all.
@pytest.mark.parametrize("strategy", [lstrat.NoLoop, lstrat.VMap])
@pytest.mark.parametrize("controller", [dfx.ConstantStepSize(), pid])
def test_empty_batch(strategy, controller):
    """A batch with no elements solves to empty output, dense included."""
    solver = DiffEqSolver(
        dfx.Dopri5(), stepsize_controller=controller, loop_strategy=strategy
    )
    soln = solver(
        term,
        t0=0.0,
        t1=1.0,
        dt0=0.1,
        y0=jnp.ones((0, 3)),
        saveat=dfx.SaveAt(ts=ts, dense=True),
        y0_core_ndim=1,
    )
    assert soln.ys.shape == (0, 5, 3)
    assert soln.ts.shape == (0, 5)
    assert soln.evaluate(jnp.array([0.2, 0.7])).shape == (0, 2, 3)


@per_element
def test_per_element_event(strategy):
    """An event stops each element at its own time, so the times stay per element."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    event = dfx.Event(
        lambda t, y, args, **kwargs: y[0] - 0.5,  # noqa: ARG005
        root_finder=optx.Newton(rtol=1e-10, atol=1e-10),
    )
    y0 = jnp.array([[1.0, 0.0], [2.0, 0.0]])
    soln = solver(
        term,
        t0=0.0,
        t1=3.0,
        dt0=0.1,
        y0=y0,
        event=event,
        saveat=dfx.SaveAt(t1=True),
        y0_core_ndim=1,
    )
    assert soln.ts.shape == (2, 1)
    # y = y0 exp(-t) reaches 0.5 at t = log(2 y0).
    assert jnp.allclose(soln.ts[:, 0], jnp.log(2 * y0[:, 0]), rtol=1e-6, atol=0)


@all_strategies
def test_event_shapes(strategy):
    """An event gives the same output shapes under every strategy."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    event = dfx.Event(lambda t, y, args, **kwargs: jnp.min(y[..., 0]) - 0.5)  # noqa: ARG005
    soln = solver(
        term,
        t0=0.0,
        t1=3.0,
        dt0=0.1,
        y0=jnp.array([[1.0, 0.0], [2.0, 0.0]]),
        event=event,
        saveat=dfx.SaveAt(t1=True),
        y0_core_ndim=1,
    )
    assert soln.ts.shape == (2, 1)
    assert soln.ys.shape == (2, 1, 2)
    assert soln.event_mask.shape == (2,)
    assert soln.event_mask.all()


@all_strategies
def test_save_steps(strategy):
    """Saving every step gives each element its own step grid, or NoLoop's one."""
    solver = DiffEqSolver(
        dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy, max_steps=64
    )
    # Different scales take different numbers of steps against atol.
    y0 = jnp.array([1.0, 1e-6, 1e-3, 10.0])[:, None] * jnp.ones(3)
    steps = dfx.SaveAt(steps=True)
    soln = solver(term, t0=0.0, t1=1.0, dt0=0.1, y0=y0, saveat=steps, y0_core_ndim=1)
    assert soln.ts.shape == (4, 64)
    assert soln.ys.shape == (4, 64, 3)
    if strategy is lstrat.NoLoop:
        assert (soln.ts == soln.ts[0]).all()
        return
    for i in range(4):
        want = dfx.diffeqsolve(
            term,
            dfx.Dopri5(),
            0.0,
            1.0,
            0.1,
            y0[i],
            saveat=steps,
            stepsize_controller=pid,
            max_steps=64,
        ).ts
        # The unused steps are padded with inf, which assert_allclose matches.
        np.testing.assert_allclose(soln.ts[i], want, rtol=1e-9, atol=0)
    assert not (soln.ts == soln.ts[0]).all()


@per_element
def test_one_element_state_is_shared(strategy):
    """A state whose shape doesn't start with the batch goes whole to each element."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    y0 = jnp.ones((4, 5, 3))  # batch (4, 5); a one-element state has leaf (3,)
    # Dopri5's state is (first_step, f0), and init leaves f0 zero. Give twice
    # the vector field, and clear first_step so that the solve uses it.
    first_step, _ = solver.solver.init(term, 0.0, 0.1, y0[0, 0], None)
    state = (~first_step, 2 * term.vf(0.0, y0[0, 0], None))
    soln = solver(
        term,
        t0=0.0,
        t1=1.0,
        dt0=0.1,
        y0=y0,
        saveat=saveat,
        solver_state=state,
        y0_core_ndim=1,
    )
    assert soln.ys.shape == (4, 5, 5, 3)
    want = dfx.diffeqsolve(
        term,
        dfx.Dopri5(),
        0.0,
        1.0,
        0.1,
        y0[0, 0],
        saveat=saveat,
        stepsize_controller=pid,
        solver_state=state,
    ).ys
    assert jnp.allclose(soln.ys, want, rtol=1e-12, atol=0)
    plain = solver(term, t0=0.0, t1=1.0, dt0=0.1, y0=y0, saveat=saveat, y0_core_ndim=1)
    assert not jnp.allclose(soln.ys, plain.ys, rtol=1e-12, atol=0)


def test_state_partly_like_batch_raises():
    """A state leaf that starts like the batch but doesn't match it raises."""
    solver = DiffEqSolver(
        dfx.Dopri5(), stepsize_controller=pid, loop_strategy=lstrat.VMap
    )
    y0 = jnp.ones((3, 5, 3))  # batch (3, 5); a one-element state has leaf (3,)
    state = solver.solver.init(term, 0.0, 0.1, y0[0, 0], None)
    with pytest.raises(ValueError, match="starts like the batch shape"):
        solver(
            term,
            t0=0.0,
            t1=1.0,
            dt0=0.1,
            y0=y0,
            saveat=saveat,
            solver_state=state,
            y0_core_ndim=1,
        )


@all_strategies
def test_given_state_is_used(strategy):
    """A non-default solver state reaches each solve, as in `diffeqsolve`."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    y0 = jnp.arange(1.0, 13.0).reshape(4, 3)
    # Dopri5's state is (first_step, f0), and init leaves f0 zero. Give each
    # element twice its own vector field, so that a wrong split shows, and
    # clear first_step so that the solve uses it.
    first_step, _ = solver.solver.init(term, 0.0, 0.1, y0, None)
    state = (~first_step, 2 * term.vf(0.0, y0, None))
    kw = {"t0": 0.0, "t1": 1.0, "dt0": 0.1, "y0": y0, "saveat": saveat}
    got = solver(term, **kw, solver_state=state, y0_core_ndim=1).ys

    def ref(y0, state):
        return dfx.diffeqsolve(
            term,
            dfx.Dopri5(),
            0.0,
            1.0,
            0.1,
            y0,
            saveat=saveat,
            stepsize_controller=pid,
            solver_state=state,
        ).ys

    if strategy is lstrat.NoLoop:
        want = jnp.moveaxis(ref(y0, state), 0, 1)
    else:
        want = jnp.stack([ref(y0[i], (state[0], state[1][i])) for i in range(4)])
    assert jnp.allclose(got, want, rtol=1e-12, atol=0)
    # The state changes the answer by more than the tolerance above.
    plain = solver(term, **kw, y0_core_ndim=1).ys
    assert not jnp.allclose(got, plain, rtol=1e-12, atol=0)


@all_strategies
def test_made_jump_is_used(strategy):
    """``made_jump=True`` reaches each solve, so a stale f0 is recomputed."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    y0 = jnp.arange(1.0, 13.0).reshape(4, 3)
    # A wrong f0 that the solve would use without the jump.
    first_step, _ = solver.solver.init(term, 0.0, 0.1, y0, None)
    state = (~first_step, 2 * term.vf(0.0, y0, None))
    kw = {"t0": 0.0, "t1": 1.0, "dt0": 0.1, "y0": y0, "saveat": saveat}
    got = solver(term, **kw, solver_state=state, made_jump=True, y0_core_ndim=1).ys
    plain = solver(term, **kw, y0_core_ndim=1).ys
    assert jnp.allclose(got, plain, rtol=1e-12, atol=0)


@all_strategies
def test_continue_from_saved_state(strategy):
    """A solve continues from its own saved state under every strategy."""
    # A PID controller with p and d terms reads its saved error history, so
    # the saved controller state changes the second solve. The saved solver
    # state and made_jump give the same first step as a fresh state, so
    # dropping them would pass here; the given-state and made_jump tests
    # cover that.
    pid_pd = dfx.PIDController(rtol=1e-8, atol=1e-8, pcoeff=0.4, icoeff=0.3, dcoeff=0.1)
    solver = DiffEqSolver(
        dfx.Dopri5(), stepsize_controller=pid_pd, loop_strategy=strategy
    )
    y0 = jnp.arange(1.0, 13.0).reshape(4, 3)
    save = dfx.SaveAt(t1=True, solver_state=True, controller_state=True, made_jump=True)
    first = solver(term, t0=0.0, t1=0.5, dt0=0.1, y0=y0, saveat=save, y0_core_ndim=1)
    saved = {
        "solver_state": first.solver_state,
        "controller_state": first.controller_state,
        "made_jump": first.made_jump,
    }
    kw = {"t0": 0.5, "t1": 1.0, "dt0": 0.1, "saveat": dfx.SaveAt(t1=True)}
    got = solver(term, y0=first.ys[:, -1], **kw, **saved, y0_core_ndim=1).ys
    assert jnp.allclose(got[:, -1], y0 * jnp.exp(-1.0), rtol=1e-7, atol=0)

    def ref(y, state):
        return dfx.diffeqsolve(
            term,
            dfx.Dopri5(),
            0.5,
            1.0,
            0.1,
            y,
            saveat=kw["saveat"],
            stepsize_controller=pid_pd,
            **state,
        ).ys

    if strategy is lstrat.NoLoop:
        want = jnp.moveaxis(ref(first.ys[:, -1], saved), 0, 1)
    else:
        want = jnp.stack(
            [
                ref(first.ys[i, -1], jax.tree.map(lambda x, i=i: x[i], saved))
                for i in range(4)
            ]
        )
    assert jnp.allclose(got, want, rtol=1e-12, atol=0)
    plain = solver(term, y0=first.ys[:, -1], **kw, y0_core_ndim=1).ys
    assert not jnp.allclose(got, plain, rtol=1e-12, atol=0)


@per_element
def test_failed_element_keeps_its_own_times(strategy):
    """With ``throw=False`` one failed element leaves the others' save times."""
    stiff_first = dfx.ODETerm(
        lambda _t, y, _a: -jnp.where(y[..., 1:] > 0.5, 1e4, 1.0) * y
    )
    solver = DiffEqSolver(
        dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy, max_steps=20
    )
    y0 = jnp.array([[1.0, 1.0], [1.0, 0.0]])  # element 0 runs out of steps
    soln = solver(
        stiff_first,
        t0=0.0,
        t1=1.0,
        dt0=0.1,
        y0=y0,
        saveat=saveat,
        throw=False,
        y0_core_ndim=1,
    )
    assert not (soln.result == dfx.RESULTS.successful)[0]
    assert (soln.result == dfx.RESULTS.successful)[1]
    assert soln.ts.shape == (2, 5)
    assert jnp.array_equal(soln.ts[1], ts)


@per_element
def test_per_element_grad(strategy):
    """Gradients through a per-element solve match a loop of single solves."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    y0 = jnp.arange(1.0, 13.0).reshape(4, 3)

    def loss(y0):
        return (
            solver(
                term, t0=0.0, t1=1.0, dt0=0.1, y0=y0, saveat=saveat, y0_core_ndim=1
            ).ys
            ** 2
        ).sum()

    def want(y0):
        return (loop_of_single_solves(y0) ** 2).sum()

    assert jnp.allclose(jax.grad(loss)(y0), jax.grad(want)(y0), rtol=1e-10, atol=0)


@per_element
def test_per_element_backward(strategy):
    """Backward integration matches a loop of single solves."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    y0 = jnp.arange(1.0, 13.0).reshape(4, 3)
    back = dfx.SaveAt(ts=ts[::-1])
    soln = solver(term, t0=1.0, t1=0.0, dt0=-0.1, y0=y0, saveat=back, y0_core_ndim=1)
    want = loop_of_single_solves(y0, t0=1.0, t1=0.0, dt0=-0.1, save=back)
    assert soln.ys.shape == (4, 5, 3)
    assert jnp.allclose(soln.ys, want, rtol=1e-12, atol=0)


# ==========================================================
# A batched dt0


fixed = dfx.ConstantStepSize()


def single_fixed_steps(t0, t1, dt0, y0):
    """One fixed-step `diffrax.diffeqsolve` per element, for reference."""
    batch = jnp.broadcast_shapes(jnp.shape(t0), jnp.shape(t1), jnp.shape(dt0))
    t0, t1, dt0 = (jnp.broadcast_to(x, batch).ravel() for x in (t0, t1, dt0))
    ys = [
        dfx.diffeqsolve(term, dfx.Dopri5(), t0[i], t1[i], dt0[i], y0).ys[-1]
        for i in range(t0.size)
    ]
    return jnp.stack(ys).reshape(*batch, *jnp.shape(y0))


@pytest.mark.parametrize("strategy", [lstrat.VMap, lstrat.Vectorize, lstrat.Scan])
def test_per_element_dt0(strategy):
    """Each element steps with its own ``dt0`` and ``y0``, forward or backward."""
    solver = DiffEqSolver(
        dfx.Dopri5(), stepsize_controller=fixed, loop_strategy=strategy
    )
    t1 = jnp.array([1.0, -1.0, 0.5])
    dt0 = jnp.array([0.25, -0.5, 0.125])
    y0 = jnp.arange(1.0, 10.0).reshape(3, 3)
    soln = solver(term, t0=0.0, t1=t1, dt0=dt0, y0=y0, y0_core_ndim=1)
    assert soln.ys.shape == (3, 1, 3)
    want = jnp.stack([single_fixed_steps(0.0, t1[i], dt0[i], y0[i]) for i in range(3)])
    np.testing.assert_allclose(soln.ys[:, -1], want, rtol=1e-12, atol=0)
    # With a fixed step the answer depends on dt0, so the split is what's tested.
    coarse = single_fixed_steps(0.0, t1[2], 0.25, y0[2])
    assert not jnp.allclose(want[2], coarse, rtol=1e-9, atol=0)


@per_element
def test_dt0_size_one_batch_dims(strategy):
    """A ``dt0`` with size-1 dims broadcasts with ``t1`` into the batch."""
    solver = DiffEqSolver(
        dfx.Dopri5(), stepsize_controller=fixed, loop_strategy=strategy
    )
    t1 = jnp.array([1.0, 2.0, 0.5])  # (3,)
    dt0 = jnp.array([[0.25], [0.125]])  # (2, 1)
    y0 = jnp.ones(3)
    soln = solver(term, t0=0.0, t1=t1, dt0=dt0, y0=y0, y0_core_ndim=1)
    assert soln.ys.shape == (2, 3, 1, 3)
    assert soln.t1.shape == (2, 3)
    want = single_fixed_steps(0.0, t1, dt0, y0)
    np.testing.assert_allclose(soln.ys[..., -1, :], want, rtol=1e-12, atol=0)


@per_element
def test_dt0_none_with_batched_times(strategy):
    """``dt0=None`` lets each element's controller choose its first step."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    t1 = jnp.array([1.0, -1.0, 0.5])
    y0 = jnp.ones((3, 3))
    end = dfx.SaveAt(t1=True)
    soln = solver(term, t0=0.0, t1=t1, dt0=None, y0=y0, saveat=end, y0_core_ndim=1)
    want = loop_of_single_solves(y0, t1=t1, dt0=None, save=end)
    np.testing.assert_allclose(soln.ys, want, rtol=1e-12, atol=0)


def test_noloop_batched_dt0_raises():
    """One solve takes one ``dt0``."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=fixed)
    with pytest.raises(ValueError, match="t0, t1 and dt0"):
        solver(term, t0=0.0, t1=1.0, dt0=jnp.array([0.1, 0.2]), y0=1.0, y0_core_ndim=0)


def test_batched_dt0_requires_core_ndim():
    """A batched ``dt0`` makes a batch, which needs declaring."""
    solver = DiffEqSolver(dfx.Dopri5(), loop_strategy=lstrat.Determine)
    with pytest.raises(ValueError, match="y0_core_ndim"):
        solver(term, t0=0.0, t1=1.0, dt0=jnp.array([0.1, 0.2]), y0=jnp.ones((2, 3)))


def test_determine_batched_dt0_per_element():
    """`Determine` solves per element when only ``dt0`` is batched."""
    solver = DiffEqSolver(
        dfx.Dopri5(), stepsize_controller=fixed, loop_strategy=lstrat.Determine
    )
    dt0 = jnp.array([0.25, 0.125])
    y0 = jnp.arange(1.0, 7.0).reshape(2, 3)
    soln = solver(term, t0=0.0, t1=1.0, dt0=dt0, y0=y0, y0_core_ndim=1)
    want = jnp.stack([single_fixed_steps(0.0, 1.0, dt0[i], y0[i]) for i in range(2)])
    np.testing.assert_allclose(soln.ys[:, -1], want, rtol=1e-12, atol=0)


@all_strategies
def test_size_one_batch_dims_kept(strategy):
    """Batch dims of size 1 stay in the output."""
    solver = DiffEqSolver(dfx.Dopri5(), loop_strategy=strategy)
    soln = solver(
        term,
        t0=0.0,
        t1=1.0,
        dt0=0.1,
        y0=jnp.ones((1, 4, 3)),
        saveat=saveat,
        y0_core_ndim=1,
    )
    assert soln.ys.shape == (1, 4, 5, 3)
    assert jax.tree.leaves(soln.stats)[0].shape == (1, 4)


@all_strategies
def test_scan_adjoint_auto_max_steps(strategy):
    """`ScanAdjoint` on a `StepTo` grid with ``max_steps="auto"``, batch-first."""
    t0, t1, stepto, _ = fixed_steps(0.0, 0.125, 8)

    def solve(adjoint, strategy, y0):
        solver = DiffEqSolver(
            dfx.Tsit5(),
            stepsize_controller=stepto,
            adjoint=adjoint,
            loop_strategy=strategy,
        )
        return solver(
            term, t0=t0, t1=t1, dt0=None, y0=y0, saveat=saveat, y0_core_ndim=1
        ).ys

    y0 = jnp.arange(1.0, 13.0).reshape(4, 3)
    got = solve(ScanAdjoint(), strategy, y0)
    want = solve(dfx.DirectAdjoint(), lstrat.NoLoop, y0)
    assert got.shape == (4, 5, 3)
    assert jnp.allclose(got, want, rtol=1e-14, atol=0)

    def loss(adjoint, strategy):
        return jax.grad(lambda y0: (solve(adjoint, strategy, y0) ** 2).sum())(y0)

    assert jnp.allclose(
        loss(ScanAdjoint(), strategy),
        loss(dfx.DirectAdjoint(), lstrat.NoLoop),
        rtol=1e-12,
        atol=0,
    )


# ==========================================================
# Dense output


@all_strategies
def test_dense_batch_first(strategy):
    """Dense output evaluates batch-first under every strategy."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    y0 = jnp.arange(1.0, 13.0).reshape(4, 3)
    soln = solver(
        term,
        t0=0.0,
        t1=1.0,
        dt0=0.1,
        y0=y0,
        saveat=dfx.SaveAt(ts=ts, dense=True),
        y0_core_ndim=1,
    )
    assert isinstance(soln.interpolation, VectorizedDenseInterpolation)
    t = jnp.array([0.2, 0.7])
    got = soln.evaluate(t)
    assert got.shape == (4, 2, 3)
    assert soln.evaluate(0.2).shape == (4, 3)
    assert soln.evaluate(t[:, None]).shape == (4, 2, 1, 3)
    want = y0[:, None, :] * jnp.exp(-t)[None, :, None]
    assert jnp.allclose(got, want, rtol=1e-6, atol=0)
    assert jnp.allclose(soln.derivative(t), -want, rtol=1e-5, atol=0)


@all_strategies
def test_dense_through_jit(strategy):
    """A dense solution returned from a plain `jax.jit` still evaluates."""
    solver = DiffEqSolver(dfx.Dopri5(), stepsize_controller=pid, loop_strategy=strategy)
    y0 = jnp.arange(1.0, 7.0).reshape(2, 3)

    @jax.jit
    def solve(y0):
        return solver(
            term,
            t0=0.0,
            t1=1.0,
            dt0=0.1,
            y0=y0,
            saveat=dfx.SaveAt(t1=True, dense=True),
            y0_core_ndim=1,
        )

    got = solve(y0).evaluate(0.5)
    assert jnp.allclose(got, y0 * jnp.exp(-0.5), rtol=1e-6, atol=0)

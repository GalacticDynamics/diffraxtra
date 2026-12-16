"""Solve a declared batch with a loop strategy.

This module is private. See `diffraxtra` for the public API.

"""

__all__ = ["batch_shape", "core_ndims", "resolve", "solve_batched"]

import dataclasses
import functools as ft
from collections.abc import Callable
from typing import Any

import diffrax as dfx
import jax
import jax.numpy as jnp
import jaxmore
import jaxmore.loop_strategies as lstrat
from jaxtyping import PyTree

from .interp import VectorizedDenseInterpolation


def core_ndims(y0: PyTree[Any], y0_core_ndim: int | PyTree[int], /) -> PyTree[int]:
    """Give the core ndim of each leaf of ``y0``; one int applies to every leaf."""
    if isinstance(y0_core_ndim, int):
        return jax.tree.map(lambda _: y0_core_ndim, y0)
    return y0_core_ndim


def batch_shape(
    t0: Any, t1: Any, y0: PyTree[Any], core: PyTree[int], /
) -> tuple[int, ...]:
    """Broadcast the batch shapes of the times and of each leaf of ``y0``."""
    y_batches = []
    for y, n in zip(jax.tree.leaves(y0), jax.tree.leaves(core), strict=True):
        if not 0 <= n <= jnp.ndim(y):
            msg = f"y0_core_ndim={n} doesn't fit a y0 leaf of shape {jnp.shape(y)}"
            raise ValueError(msg)
        y_batches.append(jnp.shape(y)[: jnp.ndim(y) - n])
    return jnp.broadcast_shapes(jnp.shape(t0), jnp.shape(t1), *y_batches)


def resolve(
    strategy: type[lstrat.AbstractLoopStrategy], /, *, times_batched: bool
) -> type[lstrat.AbstractLoopStrategy]:
    """`Determine` solves per element only when one solve is impossible."""
    if strategy is lstrat.Determine and not times_batched:
        # mypy reads the tag's `__new__ -> NoReturn` as making it a function.
        return lstrat.NoLoop  # type: ignore[return-value]
    return strategy


def solve_batched(  # pylint: disable=R0913,R0914,R0917
    solver: Any,
    terms: PyTree[dfx.AbstractTerm],
    t0: Any,
    t1: Any,
    dt0: Any,
    y0: PyTree[Any],
    args: PyTree[Any],
    /,
    *,
    y0_core_ndim: int | PyTree[int] | None,
    **kwargs: Any,
) -> dfx.Solution:
    """Solve with ``solver.loop_strategy``, returning a batch-first solution."""
    times_batched = jnp.ndim(t0) > 0 or jnp.ndim(t1) > 0
    strategy = resolve(solver.loop_strategy, times_batched=times_batched)
    if y0_core_ndim is None:
        msg = (
            f"loop_strategy={strategy.__name__} needs the batch declared: pass "
            "y0_core_ndim, the number of trailing dims of each y0 leaf that "
            "belong to one element. Batched t0 or t1 need it too."
        )
        raise ValueError(msg)
    if strategy is lstrat.NoLoop and times_batched:
        msg = (
            "loop_strategy=NoLoop solves the batch as one system, which needs "
            "scalar t0 and t1. Use VMap, Vectorize or Scan to solve each "
            "element on its own, or Determine to choose."
        )
        raise ValueError(msg)

    core = core_ndims(y0, y0_core_ndim)
    batch = batch_shape(t0, t1, y0, core)
    state = {
        k: kwargs.pop(k) for k in ("solver_state", "controller_state", "made_jump")
    }
    solve = ft.partial(
        dfx.diffeqsolve,
        terms,
        solver.solver,
        dt0=dt0,
        args=args,
        stepsize_controller=solver.stepsize_controller,
        adjoint=solver.adjoint,
        **kwargs,
    )

    if strategy is lstrat.NoLoop:
        return _one_system(solve, t0, t1, y0, core, batch, state)

    # Every element saves at the same times unless the times, an event or the
    # adaptive steps differ between them.
    saves_steps = any(
        sub.steps
        for sub in jax.tree.leaves(
            kwargs["saveat"].subs, is_leaf=lambda x: isinstance(x, dfx.SubSaveAt)
        )
    )
    shared_times = not times_batched and kwargs["event"] is None and not saves_steps
    return _per_element(strategy, solve, t0, t1, y0, core, batch, state, shared_times)


def _one_system(  # pylint: disable=R0913,R0917
    solve: Callable[..., dfx.Solution],
    t0: Any,
    t1: Any,
    y0: PyTree[Any],
    core: PyTree[int],
    batch: tuple[int, ...],
    state: dict[str, Any],
    /,
) -> dfx.Solution:
    """Solve the whole batch as one system, then lay it out batch-first."""
    # Give every leaf the full batch, so every leaf comes back with it.
    y0 = jax.tree.map(
        lambda y, n: jnp.broadcast_to(y, batch + jnp.shape(y)[jnp.ndim(y) - n :]),
        y0,
        core,
    )
    soln = solve(t0=t0, t1=t1, y0=y0, **state)
    # Move the batch in front of the save times, and give each element the
    # (shared) result and stats.
    soln = dataclasses.replace(
        soln,
        ys=jax.tree.map(lambda y: jnp.moveaxis(y, 0, len(batch)), soln.ys),
        result=jax.tree.map(lambda x: jnp.broadcast_to(x, batch), soln.result),
        stats=jax.tree.map(lambda x: jnp.broadcast_to(x, batch), soln.stats),
    )
    return VectorizedDenseInterpolation.apply_to_solution(soln, y_batch_ndim=len(batch))


def _per_element(  # pylint: disable=R0913,R0914,R0917
    strategy: type[lstrat.AbstractLoopStrategy],
    solve: Callable[..., dfx.Solution],
    t0: Any,
    t1: Any,
    y0: PyTree[Any],
    core: PyTree[int],
    batch: tuple[int, ...],
    state: dict[str, Any],
    shared_times: bool,  # noqa: FBT001
    /,
) -> dfx.Solution:
    """Solve each element on its own through `jaxmore.loop`."""
    # Each leaf of y0, and each state leaf that has the batch in front, is its
    # own mapped argument with its own core dims; the rest of the state is
    # shared.
    y_leaves, y_def = jax.tree.flatten(y0)
    s_leaves, s_def = jax.tree.flatten(state)
    s_mapped = [_has_batch(x, batch) for x in s_leaves]
    mapped = y_leaves + [x for x, m in zip(s_leaves, s_mapped, strict=True) if m]
    ncore = jax.tree.leaves(core) + [
        jnp.ndim(x) - len(batch) for x in mapped[len(y_leaves) :]
    ]

    def solve_one(t0: Any, t1: Any, *leaves: Any) -> dfx.Solution:
        it = iter(leaves[len(y_leaves) :])
        one_state = jax.tree.unflatten(
            s_def,
            [next(it) if m else x for x, m in zip(s_leaves, s_mapped, strict=True)],
        )
        y0 = jax.tree.unflatten(y_def, leaves[: len(y_leaves)])
        return solve(t0=t0, t1=t1, y0=y0, **one_state)

    signature = ",".join(
        ["()", "()"]
        + [f"({','.join(f'c{i}_{j}' for j in range(n))})" for i, n in enumerate(ncore)]
    )
    soln: dfx.Solution = jaxmore.loop(strategy, solve_one, signature=signature)(
        t0, t1, *mapped
    )

    if shared_times:  # keep one copy of the save times
        first = (0,) * len(batch)
        soln = dataclasses.replace(
            soln,
            t0=jnp.asarray(soln.t0)[first],
            t1=jnp.asarray(soln.t1)[first],
            ts=jax.tree.map(lambda t: t[first], soln.ts),
        )
    return VectorizedDenseInterpolation.apply_to_solution(soln)


def _has_batch(x: Any, batch: tuple[int, ...], /) -> bool:
    """Whether a state leaf has the batch in front; a partial match raises."""
    shape = jnp.shape(x)
    if shape[: len(batch)] == batch:
        return True
    if shape and batch and shape[0] == batch[0]:
        msg = (
            f"a state leaf of shape {shape} matches only part of the batch "
            f"{batch}: give it the whole batch in front, or none of it."
        )
        raise ValueError(msg)
    return False

"""Solve a declared batch with a loop strategy.

This module is private. See `diffraxtra` for the public API.

"""

__all__ = ["solve_batched"]

import dataclasses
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
    msg = (
        "y0_core_ndim must be a Python int, or a pytree of Python ints whose "
        f"structure is a prefix of y0's; got {y0_core_ndim!r}"
    )
    try:
        core = jax.tree.broadcast(y0_core_ndim, y0)
    except ValueError as e:
        raise TypeError(msg) from e
    if not all(isinstance(n, int) for n in jax.tree.leaves(core)):
        raise TypeError(msg)
    return core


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


def solve_batched(  # pylint: disable=R0913,R0914,R0917
    strategy: type[lstrat.AbstractLoopStrategy],
    solve: Callable[..., dfx.Solution],
    t0: Any,
    t1: Any,
    y0: PyTree[Any],
    state: dict[str, Any],
    /,
    *,
    y0_core_ndim: int | PyTree[int] | None,
    saveat: dfx.SaveAt,
    event: dfx.Event | None,
    throw: bool,
) -> dfx.Solution:
    """Solve ``solve(t0=, t1=, y0=, **state)`` with ``strategy``, batch-first."""
    times_batched = jnp.ndim(t0) > 0 or jnp.ndim(t1) > 0
    # `Determine` solves per element only when one solve is impossible.
    if strategy is lstrat.Determine and not times_batched:
        strategy = lstrat.NoLoop  # type: ignore[assignment]
    if strategy is lstrat.NoLoop and times_batched:
        msg = (
            "loop_strategy=NoLoop solves the batch as one system, which needs "
            "scalar t0 and t1. Use VMap, Vectorize or Scan to solve each "
            "element on its own, or Determine to choose."
        )
        raise ValueError(msg)
    if y0_core_ndim is None:
        msg = (
            f"loop_strategy={strategy.__name__} needs the batch declared: pass "
            "y0_core_ndim, the number of trailing dims of each y0 leaf that "
            "belong to one element. Batched t0 or t1 need it too."
        )
        raise ValueError(msg)

    core = core_ndims(y0, y0_core_ndim)
    batch = batch_shape(t0, t1, y0, core)
    # `jax.vmap` of an adaptive solve can't reduce over zero elements.
    if 0 in batch and strategy is not lstrat.NoLoop:
        strategy = lstrat.Scan  # type: ignore[assignment]

    if strategy is lstrat.NoLoop:
        # Give every leaf the full batch, so every leaf comes back with it.
        y0 = jax.tree.map(
            lambda y, n: jnp.broadcast_to(y, batch + jnp.shape(y)[jnp.ndim(y) - n :]),
            y0,
            core,
        )
        soln: dfx.Solution = solve(t0=t0, t1=t1, y0=y0, **state)
        # Move the batch in front of the save times, in ys and in dense output,
        # and give each element the (shared) result and stats.
        return dataclasses.replace(
            soln,
            ys=jax.tree.map(lambda y: jnp.moveaxis(y, 0, len(batch)), soln.ys),
            result=jax.tree.map(lambda x: jnp.broadcast_to(x, batch), soln.result),
            stats=jax.tree.map(lambda x: jnp.broadcast_to(x, batch), soln.stats),
            # diffrax types this field as its own DenseInterpolation.
            interpolation=None  # type: ignore[arg-type]
            if soln.interpolation is None
            else VectorizedDenseInterpolation(
                soln.interpolation, y_batch_ndim=len(batch)
            ),
        )

    # One solve per element. Every leaf of y0 and of the state is its own
    # argument with its own core dims. A state leaf whose shape starts with the
    # batch is split between the elements; any other is passed whole to each.
    leaves, treedef = jax.tree.flatten((y0, state))
    ncore = jax.tree.leaves(core) + [
        jnp.ndim(x) - len(batch) * (jnp.shape(x)[: len(batch)] == batch)
        for x in jax.tree.leaves(state)
    ]

    def solve_one(t0: Any, t1: Any, *leaves: Any) -> dfx.Solution:
        y0, state = jax.tree.unflatten(treedef, leaves)
        return solve(t0=t0, t1=t1, y0=y0, **state)

    signature = ",".join(
        ["()", "()"]
        + [f"({','.join(f'c{i}_{j}' for j in range(n))})" for i, n in enumerate(ncore)]
    )
    soln = jaxmore.loop(strategy, solve_one, signature=signature)(t0, t1, *leaves)

    # Keep one copy of the save times when every element saves at the same
    # times. They differ with batched times, an event, the adaptive steps, or a
    # failed solve that `throw=False` lets through. An empty batch has no copy.
    saves_steps = any(
        sub.steps
        for sub in jax.tree.leaves(
            saveat.subs, is_leaf=lambda x: isinstance(x, dfx.SubSaveAt)
        )
    )
    if (
        not times_batched
        and event is None
        and not saves_steps
        and throw
        and 0 not in batch
    ):
        first = (0,) * len(batch)
        soln = dataclasses.replace(
            soln,
            t0=soln.t0[first],  # type: ignore[index]
            t1=soln.t1[first],  # type: ignore[index]
            ts=jax.tree.map(lambda t: t[first], soln.ts),
        )
    return VectorizedDenseInterpolation.apply_to_solution(soln)

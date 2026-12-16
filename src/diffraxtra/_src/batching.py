"""Solve a declared batch with a loop strategy.

This module is private. See `diffraxtra` for the public API.

"""

__all__ = ["batch_shape", "core_ndims", "resolve", "solve_batched"]

import dataclasses
import functools as ft
from typing import Any

import diffrax as dfx
import jax
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
from jaxtyping import PyTree


def core_ndims(y0: PyTree[Any], y0_core_ndim: int | PyTree[int], /) -> PyTree[int]:
    """Give the core ndim of each leaf of ``y0``; one int applies to every leaf."""
    if isinstance(y0_core_ndim, int):
        return jax.tree.map(lambda _: y0_core_ndim, y0)
    return y0_core_ndim


def batch_shape(
    t0: Any, t1: Any, y0: PyTree[Any], core: PyTree[int], /
) -> tuple[int, ...]:
    """Broadcast the batch shapes of the times and of each leaf of ``y0``."""
    y_batches = (
        jnp.shape(y)[: jnp.ndim(y) - n]
        for y, n in zip(jax.tree.leaves(y0), jax.tree.leaves(core), strict=True)
    )
    return jnp.broadcast_shapes(jnp.shape(t0), jnp.shape(t1), *y_batches)


def resolve(
    strategy: type[lstrat.AbstractLoopStrategy], /, *, times_batched: bool
) -> type[lstrat.AbstractLoopStrategy]:
    """`Determine` solves per element only when one solve is impossible."""
    if strategy is lstrat.Determine and not times_batched:
        return lstrat.NoLoop
    return strategy


def solve_batched(  # pylint: disable=too-many-arguments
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
            f"loop_strategy={strategy.__name__} and batched t0/t1 need the batch "
            "declared: pass y0_core_ndim, the number of trailing dims of each "
            "y0 leaf that belong to one element."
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
        # One solve over the whole batch, with every leaf given the full batch.
        y0 = jax.tree.map(
            lambda y, n: jnp.broadcast_to(y, batch + jnp.shape(y)[jnp.ndim(y) - n :]),
            y0,
            core,
        )
        soln = solve(t0=t0, t1=t1, y0=y0)
        # Move the batch in front of the save times, and give each element the
        # (shared) result and stats.
        return dataclasses.replace(
            soln,
            ys=jax.tree.map(lambda y: jnp.moveaxis(y, 0, len(batch)), soln.ys),
            result=jax.tree.map(lambda x: jnp.broadcast_to(x, batch), soln.result),
            stats=jax.tree.map(lambda x: jnp.broadcast_to(x, batch), soln.stats),
        )

    raise NotImplementedError(strategy)

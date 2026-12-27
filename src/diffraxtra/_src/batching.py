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
    times: tuple[Any, ...], y0: PyTree[Any], core: PyTree[int], /
) -> tuple[int, ...]:
    """Broadcast the shapes of the times and the batch shape of each ``y0`` leaf."""
    y_batches = []
    for y, n in zip(jax.tree.leaves(y0), jax.tree.leaves(core), strict=True):
        if not 0 <= n <= jnp.ndim(y):
            msg = f"y0_core_ndim={n} doesn't fit a y0 leaf of shape {jnp.shape(y)}"
            raise ValueError(msg)
        y_batches.append(jnp.shape(y)[: jnp.ndim(y) - n])
    return jnp.broadcast_shapes(*map(jnp.shape, times), *y_batches)


def state_core_ndim(x: Any, batch: tuple[int, ...], /) -> int:
    """Give the core ndim of a state leaf: split it if it starts with the batch.

    A leaf whose shape starts with the batch shape is split between the
    elements; one that doesn't start with the batch's first dim is passed whole
    to each. A leaf that starts like the batch but doesn't match it raises.
    """
    shape = jnp.shape(x)
    if shape[: len(batch)] == batch:
        return len(shape) - len(batch)
    if shape[:1] == batch[:1]:
        msg = (
            f"a solver_state, controller_state or made_jump leaf of shape {shape} "
            f"starts like the batch shape {batch} but doesn't match it, so it "
            "isn't clear whether it is one element's state or the whole batch's. "
            "Make it for the whole batch: jnp.broadcast_to(leaf, batch + leaf.shape) "
            "for one element's leaf, or jnp.broadcast_to(leaf, batch + "
            "leaf.shape[len(batch):]) for a leaf with size-1 batch dims."
        )
        raise ValueError(msg)
    return len(shape)


def solve_batched(  # pylint: disable=R0913,R0914,R0917
    strategy: type[lstrat.AbstractLoopStrategy],
    solve: Callable[..., dfx.Solution],
    t0: Any,
    t1: Any,
    dt0: Any,
    y0: PyTree[Any],
    state: dict[str, Any],
    /,
    *,
    y0_core_ndim: int | PyTree[int] | None,
) -> dfx.Solution:
    """Solve ``solve(t0=, t1=, dt0=, y0=, **state)`` with ``strategy``, batch-first.

    ``t0``, ``t1`` and ``dt0`` are scalars for each element, so any dims they
    have are batch dims. A ``dt0`` of `None` is passed to every element.
    """
    times = (t0, t1) if dt0 is None else (t0, t1, dt0)
    times_batched = any(jnp.ndim(t) > 0 for t in times)
    # `Determine` solves per element only when one solve is impossible.
    if strategy is lstrat.Determine and not times_batched:
        strategy = lstrat.NoLoop  # type: ignore[assignment]
    if strategy is lstrat.NoLoop and times_batched:
        msg = (
            "loop_strategy=NoLoop solves the batch as one system, which needs "
            "scalar t0, t1 and dt0. Use VMap, Vectorize or Scan to solve each "
            "element on its own, or Determine to choose."
        )
        raise ValueError(msg)
    if y0_core_ndim is None:
        msg = (
            f"loop_strategy={strategy.__name__} needs the batch declared: pass "
            "y0_core_ndim, the number of trailing dims of each y0 leaf that "
            "belong to one element. Batched t0, t1 or dt0 need it too."
        )
        raise ValueError(msg)

    core = core_ndims(y0, y0_core_ndim)
    batch = batch_shape(times, y0, core)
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
        soln: dfx.Solution = solve(t0=t0, t1=t1, dt0=dt0, y0=y0, **state)
        # Move the batch in front of the save times, in ys and in dense output,
        # and give each element the (shared) times, result, stats and event
        # mask. The saved state stays the one solve's, to continue it.
        t0, t1, ts, result, event_mask, stats = jax.tree.map(
            lambda x: jnp.broadcast_to(x, batch + jnp.shape(x)),
            (soln.t0, soln.t1, soln.ts, soln.result, soln.event_mask, soln.stats),
        )
        return dataclasses.replace(
            soln,
            t0=t0,
            t1=t1,
            ts=ts,
            ys=jax.tree.map(lambda y: jnp.moveaxis(y, 0, len(batch)), soln.ys),
            result=result,
            event_mask=event_mask,
            stats=stats,
            # diffrax types this field as its own DenseInterpolation.
            interpolation=None  # type: ignore[arg-type]
            if soln.interpolation is None
            else VectorizedDenseInterpolation(
                soln.interpolation, y_batch_ndim=len(batch)
            ),
        )

    # One solve per element. Every leaf of y0 and of the state is its own
    # argument with its own core dims.
    leaves, treedef = jax.tree.flatten((y0, state))
    ncore = jax.tree.leaves(core) + [
        state_core_ndim(x, batch) for x in jax.tree.leaves(state)
    ]

    def solve_one(t0: Any, t1: Any, dt0: Any, *leaves: Any) -> dfx.Solution:
        y0, state = jax.tree.unflatten(treedef, leaves)
        return solve(t0=t0, t1=t1, dt0=dt0, y0=y0, **state)

    # `jaxmore.loop` passes a `None` dt0 through to every element.
    signature = ",".join(
        ["()"] * 3
        + [f"({','.join(f'c{i}_{j}' for j in range(n))})" for i, n in enumerate(ncore)]
    )
    soln = jaxmore.loop(strategy, solve_one, signature=signature)(t0, t1, dt0, *leaves)

    return VectorizedDenseInterpolation.apply_to_solution(soln)

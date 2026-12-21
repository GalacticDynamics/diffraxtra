"""Fixed-step solves as a `jax.lax.scan`.

This module is private. See `diffraxtra` for the public API.

"""

__all__ = ["ScanAdjoint"]  # exported to Public API

import dataclasses
import functools as ft
import math
from typing import Any

import diffrax as dfx
import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp


def _barrier_int(x: Any) -> Any:
    # Integers have no tangents, so this needs no JVP rule on old jax.
    if jnp.issubdtype(jnp.result_type(x), jnp.integer):
        return jax.lax.optimization_barrier(x)  # type: ignore[no-untyped-call]
    return x


def _write(save_state: Any, rows: Any) -> Any:
    # Write a block's saves at once. Writing them step by step costs a buffer
    # copy per step under autodiff.
    if rows is None:
        return save_state
    pred, t, y = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), rows)
    i = save_state.save_index + jnp.cumsum(pred) - 1
    i = jnp.where(pred, i, len(save_state.ts))  # out of range, so dropped

    def put(buf: jax.Array, x: jax.Array) -> jax.Array:
        return buf.at[i].set(x, mode="drop")

    return eqx.tree_at(
        lambda s: (s.ts, s.ys, s.save_index),
        save_state,
        (
            put(save_state.ts, t),
            jax.tree.map(put, save_state.ys, y),
            save_state.save_index + jnp.sum(pred),
        ),
    )


@jax.custom_jvp
def _tie(x: Any, one: Any) -> Any:
    """Return ``x``, with its tangent multiplied by ``one``.

    The rule ties its primal output too, so a derivative of that output, as in
    ``jax.jvp(jax.value_and_grad(f), ...)``, is multiplied by ``one`` as well.
    """
    del one
    return x


@_tie.defjvp
def _tie_jvp(primals: Any, tangents: Any) -> Any:
    x, one = primals
    dx, _ = tangents
    one = one.astype(dx.real.dtype)
    if jnp.iscomplexobj(dx):  # A complex multiply would turn inf * 0 into NaN.
        return _tie(x, one), jax.lax.complex(dx.real * one, dx.imag * one)
    return _tie(x, one), dx * one


def _fn_if(pred: Any, fn: Any, t: Any, y: Any, args: Any) -> Any:
    # Like diffrax, call fn only when a save is due, so an fn whose gradient is
    # infinite where nothing is saved does not turn the gradient into NaN, and
    # its side effects run only on saved steps.
    shape = eqx.filter_eval_shape(fn, t, y, args)
    return jax.lax.cond(
        eqxi.unvmap_any(pred),
        lambda: fn(t, y, args),
        lambda: jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shape),
    )


class ScanAdjoint(dfx.AbstractAdjoint):  # pylint: disable=too-few-public-methods
    """Run a fixed-step solve as a block-checkpointed `jax.lax.scan`.

    Pass it as ``adjoint=ScanAdjoint()`` to `diffrax.diffeqsolve` or to any
    `diffraxtra.AbstractDiffEqSolver`. It takes exactly ``max_steps`` steps
    and supports both reverse- and forward-mode autodiff, so ``jax.hessian``
    works, like `diffrax.DirectAdjoint`. The saved times and step counts
    equal `diffrax.DirectAdjoint`'s, and the values agree to within a few
    ULPs, since XLA compiles the two loops differently. (diffrax moves the end
    of a step other than the first and the last to ``t1`` when it is within
    100 ULPs of ``t1``. ScanAdjoint takes the steps as given, so it raises an
    error there instead.)

    The step size controller must be `diffrax.StepTo`, with
    ``max_steps = len(ts) - 1``, or `diffrax.ConstantStepSize`, with
    ``max_steps`` the number of steps diffrax takes, which is
    ``(t1 - t0) / dt0`` rounded up unless rounding in ``dt0`` changes it.
    `diffraxtra.fixed_steps` gives a grid with an exact number of steps.
    `diffrax.SaveAt` may ask for ``t0``, ``t1``, ``steps`` and ``ts``, with at
    most two of ``ts`` in each step. ``max_steps=None``, events, dense output,
    progress meters, ``made_jump`` and a passed-in ``controller_state`` raise
    an error.

    A failed step, such as an implicit solver's root find, sets ``result`` as
    in diffrax, so ``throw=True`` raises. Unlike diffrax, the scan keeps
    stepping after it, so with ``throw=False`` the values and ``stats`` after
    the failure are not diffrax's.

    The checks that raise these errors are `equinox.branched_error_if` checks, so
    ``EQX_ON_ERROR=off`` turns them off, as it does diffrax's own. With
    ``EQX_ON_ERROR=nan`` a failed check makes every floating-point output NaN, and
    equinox replaces the integer outputs, including ``stats`` and ``result``, with
    the largest integer.

    Raising an error from compiled code uses a host callback, which
    `jax.export` cannot serialise. Diffrax's own ``throw=True`` has the same
    limit. To export a solve, set ``EQX_ON_ERROR=nan`` in the environment, so
    that a failed check gives NaN and the compiled code has no callback.

    Notes
    -----
    The saves you ask for change how much work each step does.

    - ``t0`` and ``t1`` add no work to the steps.
    - ``SaveAt(steps=k)``, without ``ts``, adds no work to the steps when the
      block size divides ``k``. The save is then made at the end of each
      block that ends on a multiple of ``k``. By default the block size is the
      largest divisor of ``k`` up to ``ceil(sqrt(max_steps))`` if that divisor
      is at least half of it, and ``ceil(sqrt(max_steps))`` otherwise. With
      several ``steps`` saves the default uses the greatest common divisor of
      their ``k``. If you set ``checkpoint_every``, pick a divisor of ``k``
      yourself. When the block size does not divide ``k``, every step
      computes a candidate save, and each block writes the ones that fall due.
    - ``SaveAt(ts=...)`` does the most work per step. Every step evaluates its
      interpolant at the next two save times, whether or not they fall in
      that step.

    So to save at grid points, use ``steps=k``, and keep ``ts`` for times off
    the grid.

    Reverse mode keeps the state at the start of each block, about
    ``sqrt(max_steps)`` copies, and recomputes the steps inside the block.

    Against `diffrax.DirectAdjoint`, reverse mode and ``jax.hessian`` are
    usually faster; a solve that only runs forward can be slower. Against a
    hand-written `jax.lax.scan` over the solver's ``step``, each step also runs
    diffrax's step size controller and state bookkeeping. That shows most when
    the vector field is cheap.

    Examples
    --------
    >>> import jax
    >>> import diffrax as dfx
    >>> from diffraxtra import ScanAdjoint, fixed_steps

    Solve ``dy/dt = -a y`` in 100 steps of Heun's method on a
    `diffrax.StepTo` grid from `diffraxtra.fixed_steps`.

    >>> term = dfx.ODETerm(lambda t, y, a: -a * y)
    >>> t0, t1, stepto, max_steps = fixed_steps(0.0, 0.01, 100)
    >>> def y1(a, adjoint=ScanAdjoint()):
    ...     soln = dfx.diffeqsolve(term, dfx.Heun(), t0, t1, None, 1.0, args=a,
    ...                            stepsize_controller=stepto,
    ...                            max_steps=max_steps, adjoint=adjoint)
    ...     return soln.ys[-1]
    >>> y1(2.0).round(3)
    Array(0.135, dtype=float64)

    ``y(1) = exp(-a)``, so its second derivative in ``a`` is ``exp(-a)`` too.

    >>> jax.hessian(y1)(2.0).round(3)
    Array(0.135, dtype=float64...)

    >>> dfx.diffeqsolve(term, dfx.Heun(), t0, t1, None, 1.0, args=2.0,
    ...                 stepsize_controller=stepto, max_steps=50,
    ...                 adjoint=ScanAdjoint())
    Traceback (most recent call last):
    ...
    ValueError: ScanAdjoint takes exactly max_steps steps, so with diffrax.StepTo
    max_steps must be len(ts) - 1 = 100, got 50.
    ...

    """

    #: Steps per checkpointed block of the scan. ``None`` picks about
    #: ``sqrt(max_steps)``; see Notes.
    checkpoint_every: int | None = eqx.field(default=None, static=True)

    def __check_init__(self) -> None:
        if self.checkpoint_every is not None and self.checkpoint_every < 1:
            raise ValueError(
                f"checkpoint_every must be at least 1, got {self.checkpoint_every}"
            )

    def loop(  # noqa: C901  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
        self,
        *,
        solver: Any,
        stepsize_controller: Any,
        event: dfx.Event | None,
        saveat: dfx.SaveAt,
        t0: Any,
        t1: Any,
        dt0: Any,
        max_steps: int | None,
        terms: Any,
        args: Any,
        init_state: Any,
        throw: bool,
        passed_solver_state: bool,
        passed_controller_state: bool,
        progress_meter: Any,
    ) -> Any:
        """Run the solve. Called by `diffrax.diffeqsolve`."""
        del throw, passed_solver_state
        if type(stepsize_controller) not in (dfx.ConstantStepSize, dfx.StepTo):
            raise TypeError(
                "ScanAdjoint needs fixed steps: diffrax.StepTo or "
                "diffrax.ConstantStepSize, got "
                f"{type(stepsize_controller).__name__}."
            )
        if max_steps is None:
            raise ValueError(
                "ScanAdjoint needs max_steps to be the exact number of steps, not None."
            )
        if (
            isinstance(stepsize_controller, dfx.StepTo)
            and len(stepsize_controller.ts) - 1 != max_steps
        ):
            raise ValueError(
                "ScanAdjoint takes exactly max_steps steps, so with diffrax.StepTo "
                f"max_steps must be len(ts) - 1 = {len(stepsize_controller.ts) - 1}, "
                f"got {max_steps}."
            )
        if event is not None:
            raise ValueError("ScanAdjoint does not support events.")
        if saveat.dense:
            raise ValueError("ScanAdjoint does not support SaveAt(dense=True).")
        if not isinstance(progress_meter, dfx.NoProgressMeter):
            raise TypeError("ScanAdjoint does not support progress meters.")
        if init_state.made_jump is not False:
            raise ValueError("ScanAdjoint does not support made_jump.")
        if passed_controller_state:
            raise ValueError("ScanAdjoint does not support passing controller_state.")

        if isinstance(stepsize_controller, dfx.ConstantStepSize):
            # diffrax counts the steps of ConstantStepSize like this.
            n = jnp.ceil((t1 - t0) / eqxi.nextafter(dt0))
            # diffrax ends the first step at min(t0 + dt0, t1) and does not snap
            # it to t1, so rounding in t0 + dt0 can change the count by one.
            # (Here the times and dt0 already point forward.)
            off = (n > 0) & ((n == 1) != (t0 + dt0 >= t1))
            bad_count = (n != max_steps) | off
        else:
            bad_count = jnp.asarray(False)  # noqa: FBT003
        # diffrax snaps a step end above this to t1 and stops there.
        t1_clip_floor = ft.reduce(lambda t, _: eqxi.prevbefore(t), range(100), t1)

        # Runge-Kutta stages run in a loop of their own. Make it differentiable
        # in both modes, as `diffrax.DirectAdjoint` does.
        if (
            isinstance(solver, dfx.AbstractRungeKutta | dfx.AbstractSRK)
            and solver.scan_kind is None
        ):
            solver = eqx.tree_at(
                lambda s: s.scan_kind, solver, "bounded", is_leaf=lambda x: x is None
            )

        n_steps = max_steps
        block_size = self.checkpoint_every or math.isqrt(max(n_steps - 1, 0)) + 1

        subs_def: Any
        subs, subs_def = jax.tree.flatten(
            saveat.subs, is_leaf=lambda x: isinstance(x, dfx.SubSaveAt)
        )
        # Saves every k steps fall on block ends when the block size divides k.
        # Then a block saves once, instead of every step offering a save.
        every = [int(sub.steps) if sub.ts is None else 0 for sub in subs]
        k = math.gcd(*every)
        if k and self.checkpoint_every is None:
            d = max(d for d in range(1, min(k, block_size) + 1) if k % d == 0)
            block_size = d if 2 * d >= block_size else block_size
        at_end = [e > 0 and e % block_size == 0 for e in every]

        def step(  # pylint: disable=too-many-locals
            carry: tuple[Any, ...], k: jax.Array
        ) -> tuple[tuple[Any, ...], list[Any]]:
            y0, tprev, tnext, solver_state, controller_state, result, ts_index, errs = (
                carry
            )
            bad, early = errs
            # diffrax clips the last step's end to the t1 argument, so its
            # derivative in t1 comes from t1 even when StepTo.ts[-1] is a
            # separate input. A single step is not clipped: diffrax starts it
            # at min(tnext, t1) instead, which carries over from `state`.
            if n_steps > 1:
                tnext = jnp.where(k == n_steps - 1, t1, tnext)
            y1, _, dense_info, solver_state, solver_result = solver.step(
                terms, tprev, tnext, y0, args, solver_state, made_jump=False
            )
            # The barrier on the step counts stops XLA rewriting the
            # controller's time arithmetic differently from diffrax's loop.
            controller_state = jax.tree.map(_barrier_int, controller_state)
            _, tprev_new, tnext_new, _, controller_state, _ = (
                stepsize_controller.adapt_step_size(
                    tprev, tnext, y0, y1, args, None, None, controller_state
                )
            )
            # diffrax's time dtype, which an integer `StepTo` grid does not have.
            tprev_new, tnext_new = (
                t.astype(tprev.dtype) for t in (tprev_new, tnext_new)
            )
            # As in diffrax's loop. It changes no value, only how the tangent
            # splits between the grid and t1 where a step ends at t1.
            tprev_new = jnp.minimum(tprev_new, t1)
            early = early | ((k + 2 < n_steps) & (tnext_new > t1_clip_floor))
            result = dfx.RESULTS.where(dfx.is_okay(result), solver_result, result)
            interp = solver.interpolation_cls(t0=tprev, t1=tnext, **dense_info)
            # This step's candidate saves, as (pred, t, y), for `_write`.
            ts_index, rows = list(ts_index), []
            for j, sub in enumerate(subs):
                cands = []
                if sub.ts is not None:
                    last = len(sub.ts) - 1
                    # Two, so that `ts=stepto.ts` saves t0 and the first step.
                    for _ in range(2):
                        i = ts_index[j]
                        t = sub.ts[jnp.minimum(i, last)]
                        pred = (i <= last) & (t <= tnext)
                        y_t = interp.evaluate(t)
                        cands.append((pred, t, _fn_if(pred, sub.fn, t, y_t, args)))
                        ts_index[j] = i + pred
                    # A third save time in this step would be saved late.
                    i = ts_index[j]
                    bad = bad | ((i <= last) & (sub.ts[jnp.minimum(i, last)] <= tnext))
                if sub.steps and not at_end[j]:
                    pred = (k + 1) % sub.steps == 0
                    t = tprev_new
                    cands.append((pred, t, _fn_if(pred, sub.fn, t, y1, args)))
                rows.append(
                    jax.tree.map(lambda *x: jnp.stack(x), *cands) if cands else None
                )
            carry = (y1, tprev_new, tnext_new, solver_state, controller_state, result)
            return (*carry, ts_index, (bad, early)), rows

        @ft.partial(jax.checkpoint, prevent_cse=False)
        def block(carry: Any, ks: jax.Array) -> tuple[Any, list[Any]]:
            inner, saves = carry
            inner, rows = jax.lax.scan(step, inner, ks)
            y, t, k = inner[0], inner[1], ks[-1]

            def end(sub: Any) -> tuple[Any, ...]:
                pred = (k + 1) % sub.steps == 0
                return pred, t, _fn_if(pred, sub.fn, t, y, args)

            ends = [
                end(sub) if e else None for sub, e in zip(subs, at_end, strict=True)
            ]
            return (inner, list(map(_write, saves, rows))), ends

        def scan(cond_fun: Any, body_fun: Any, state: Any, **_: Any) -> Any:
            # Replaces diffrax's outer while loop. diffrax has already saved t0
            # into `state`; its cond and body are not used.
            del cond_fun, body_fun
            saves = subs_def.flatten_up_to(state.save_state)
            inner = (
                state.y,
                state.tprev,
                state.tnext,
                state.solver_state,
                state.controller_state,
                state.result,
                [ss.saveat_ts_index for ss in saves],
                (jnp.asarray(False), jnp.asarray(False)),  # noqa: FBT003
            )
            carry = (inner, saves)
            ks = jnp.arange(n_steps)
            n_blocks, remainder = divmod(n_steps, block_size)
            split = n_blocks * block_size
            carry, ends = jax.lax.scan(
                block, carry, ks[:split].reshape(n_blocks, block_size)
            )
            if remainder:
                carry, last = block(carry, ks[split:])
                ends = jax.tree.map(lambda a, b: jnp.concat([a, b[None]]), ends, last)
            inner, saves = carry
            y, tprev, tnext, solver_state, controller_state, result, ts_index, errs = (
                inner
            )
            bad, early = errs
            saves = [
                dataclasses.replace(
                    _write(ss, jax.tree.map(lambda x: x[:, None], e)),
                    saveat_ts_index=i,
                )
                for ss, e, i in zip(saves, ends, ts_index, strict=True)
            ]
            # The check goes on every output, because jit drops an error check on
            # an unused value.
            errors = jnp.stack([bad_count, early, bad])
            out, one = eqx.branched_error_if(
                (
                    dataclasses.replace(
                        state,
                        y=y,
                        tprev=tprev,
                        tnext=tnext,
                        solver_state=solver_state,
                        controller_state=controller_state,
                        result=result,
                        save_state=subs_def.unflatten(saves),
                        num_steps=jnp.asarray(n_steps),
                        num_accepted_steps=jnp.asarray(n_steps),
                        num_rejected_steps=jnp.asarray(0),
                    ),
                    jnp.ones((), tprev.dtype),
                ),
                errors.any(),
                jnp.argmax(errors),
                [
                    "ScanAdjoint with diffrax.ConstantStepSize needs max_steps to "
                    "be the number of steps diffrax takes, (t1 - t0) / dt0 rounded "
                    "up, and a dt0 for which rounding does not change that count. "
                    "diffraxtra.fixed_steps makes a diffrax.StepTo grid for an "
                    "exact number of steps.",
                    "ScanAdjoint takes exactly max_steps steps, but a step other "
                    "than the first and the last ends within 100 ULPs of t1, which "
                    "diffrax would move to t1. Take fewer, larger steps near t1.",
                    "ScanAdjoint saves at most two of SaveAt(ts=...) in each step. "
                    "Take more steps or save at fewer times.",
                ],
            )
            # error_if passes tangents and cotangents through unchecked, so under
            # jit a derivative alone would skip it. Multiplying tangents by the
            # checked 1 makes them depend on it, and makes those that depend on
            # the values NaN under EQX_ON_ERROR=nan. Derivatives JAX knows to be
            # zero never reach the rule and stay 0. The values pass through
            # untouched.
            return jax.tree.map(
                lambda x: _tie(x, one) if eqx.is_inexact_array(x) else x, out
            )

        return self._loop(
            solver=solver,
            stepsize_controller=stepsize_controller,
            event=event,
            saveat=saveat,
            t0=t0,
            t1=t1,
            dt0=dt0,
            max_steps=max_steps,
            terms=terms,
            args=args,
            init_state=init_state,
            inner_while_loop=ft.partial(eqxi.while_loop, kind="lax"),
            outer_while_loop=scan,
            progress_meter=progress_meter,
        )

"""General wrapper around `diffrax.diffeqsolve`.

This module is private. See `diffraxtra` for the public API.

"""

__all__ = [
    "AbstractDiffEqSolver",  # exported to Public API
    "MaxSteps",  # exported to Public API
    "params",
    "default_max_steps",
]

import enum
import functools as ft
import inspect
from collections.abc import Mapping
from dataclasses import KW_ONLY, MISSING
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
import numpy as np
from jaxtyping import Array, ArrayLike, Bool, PyTree, Real
from plum import dispatch

from .batching import solve_batched
from .interp import VectorizedDenseInterpolation

if TYPE_CHECKING:
    from dataclasses import _MISSING_TYPE
else:
    # Python 3.15 removed `dataclasses._MISSING_TYPE` and made `MISSING` a
    # `sentinel`; plum needs a real class here to dispatch on.
    _MISSING_TYPE = type(MISSING)  # pylint: disable=invalid-name

RealLike: TypeAlias = Real[int | float | Array | np.ndarray[Any, Any], "..."]
BoolLike: TypeAlias = Bool[ArrayLike, "..."]


# Get the signature of `dfx.diffeqsolve`, first unwrapping the
# `equinox.filter_jit`
params = inspect.signature(dfx.diffeqsolve.__wrapped__).parameters  # type: ignore[attr-defined]
default_saveat = params["saveat"].default
default_progress_meter = params["progress_meter"].default
default_event = params["event"].default
default_throw = params["throw"].default
default_max_steps = params["max_steps"].default


class MaxSteps(enum.StrEnum):
    """Named values for ``max_steps``.

    ``MaxSteps.AUTO`` equals the string ``"auto"``, so the two can be used
    interchangeably. At solve time it becomes ``len(ts) - 1`` with a
    `diffrax.StepTo` controller, and `diffrax.diffeqsolve`'s default otherwise.

    Examples
    --------
    >>> import diffrax as dfx
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from diffraxtra import DiffEqSolver, MaxSteps

    >>> MaxSteps.AUTO == "auto"
    True

    With a `diffrax.StepTo` grid of 11 points the solve takes 10 steps. Saving
    every step shows the bound, because diffrax pads the saved steps out to
    ``max_steps``.

    >>> term = dfx.ODETerm(lambda t, y, args: -y)
    >>> stepto = dfx.StepTo(jnp.linspace(0, 1, 11))
    >>> solver = DiffEqSolver(dfx.Euler(), stepsize_controller=stepto,
    ...                       max_steps=MaxSteps.AUTO)
    >>> solver(term, t0=0, t1=1, y0=1, saveat=dfx.SaveAt(steps=True)).ys.shape
    (10,)

    Solvers built with either spelling have the same tree structure, so they
    share a `jax.jit` cache entry.

    >>> a = DiffEqSolver(dfx.Euler(), max_steps="auto")
    >>> b = DiffEqSolver(dfx.Euler(), max_steps=MaxSteps.AUTO)
    >>> jax.tree.structure(a) == jax.tree.structure(b)
    True

    """

    AUTO = "auto"


#: What ``max_steps`` accepts.
MaxStepsLike: TypeAlias = int | None | MaxSteps | Literal["auto"]


class AbstractDiffEqSolver(eqx.Module):
    """Class-based interface for solving differential equations.

    This is a convenience wrapper around `diffrax.diffeqsolve`, allowing for
    pre-configuration of a `diffrax.AbstractSolver`,
    `diffrax.AbstractStepSizeController`, `diffrax.AbstractAdjoint`, and
    ``max_steps``. Pre-configuring these objects can be useful when you want to:

    - repeatedly solve similar differential equations and can reuse the same
       solver and associated settings.
    - pass the differential equation solver as an argument to a function.

    Note that for some `diffrax.SaveAt` options, `max_steps=None` can be
    incompatible. In such cases, you can override the `max_steps` argument when
    calling the `DiffEqSolver` object.

    """

    #: The solver for the differential equation.
    #: See the diffrax guide on how to choose a solver.
    solver: eqx.AbstractVar[dfx.AbstractSolver[Any]]

    _: KW_ONLY

    #: How to change the step size as the integration progresses.
    #: See diffrax's list of stepsize controllers.
    stepsize_controller: eqx.AbstractVar[dfx.AbstractStepSizeController[Any, Any]]

    #: How to differentiate `diffeqsolve`.
    #: See `diffrax` for options.
    adjoint: eqx.AbstractVar[dfx.AbstractAdjoint]

    #: Event. Can override the `event` argument when calling `DiffEqSolver`
    event: eqx.AbstractVar[dfx.Event | None]

    #: The maximum number of steps to take before quitting.
    #: `MaxSteps.AUTO` (or ``"auto"``) means ``len(ts) - 1`` with a
    #: `diffrax.StepTo` controller, and `diffrax.diffeqsolve`'s default
    #: otherwise.
    #: Some `diffrax.SaveAt` options can be incompatible with `max_steps=None`,
    #: so you can override the `max_steps` argument when calling `DiffEqSolver`
    max_steps: eqx.AbstractVar[MaxStepsLike]

    #: How a batch declared with ``y0_core_ndim`` is solved, as a
    #: `jaxmore.loop_strategies` tag. See `DiffEqSolver` for the choices.
    loop_strategy: type[lstrat.AbstractLoopStrategy] = eqx.field(
        default=lstrat.NoLoop, static=True
    )

    # -------------------------------------------

    # @ft.partial(quax.quaxify)  # TODO: so don't need to strip units
    @dispatch
    @ft.partial(eqx.filter_jit)
    def __call__(  # pylint: disable=R0913,R0914,R0917
        self: "AbstractDiffEqSolver",
        terms: PyTree[dfx.AbstractTerm],
        /,
        t0: RealLike,
        t1: RealLike,
        dt0: RealLike | None,
        y0: PyTree[ArrayLike],
        args: PyTree[Any] = None,
        *,
        # Diffrax options
        saveat: dfx.SaveAt = default_saveat,
        event: dfx.Event | None | _MISSING_TYPE = MISSING,
        max_steps: MaxStepsLike | _MISSING_TYPE = MISSING,
        throw: bool = default_throw,
        progress_meter: dfx.AbstractProgressMeter[Any] = default_progress_meter,
        solver_state: PyTree[ArrayLike] | None = None,
        controller_state: PyTree[ArrayLike] | None = None,
        made_jump: BoolLike | None = None,
        # Extra options
        vectorize_interpolation: bool = False,
        y0_core_ndim: int | PyTree[int] | None = None,
    ) -> dfx.Solution:
        """Solve a differential equation.

        For all arguments, see `diffrax.diffeqsolve`.

        Args:
            terms : the terms of the differential equation.
            t0: the start of the region of integration. With
                ``y0_core_ndim`` and a per-element ``loop_strategy`` (or
                ``Determine``) it may be batched.
            t1: the end of the region of integration. Batched as ``t0`` may
                be.
            dt0: the step size to use for the first step. Batched as ``t0``
                may be, to give each element its own.
            y0: the initial value. This can be any PyTree of JAX arrays.
            args: any additional arguments to pass to the vector field.
            saveat: what times to save the solution of the differential equation.
            adjoint: how to differentiate diffeqsolve.
            event: an event at which to terminate the solve early.
            max_steps: the maximum number of steps to take before quitting.
                Omit it to use the field. `MaxSteps.AUTO` (or ``"auto"``)
                means ``len(ts) - 1`` with a `diffrax.StepTo` controller, and
                diffrax's default otherwise.
            throw: whether to raise an exception if the integration fails.
            progress_meter: a progress meter.
            solver_state: some initial state for the solver.
            controller_state: some initial state for the step size controller.
            made_jump: whether a jump has just been made at t0. Solved per
                element, a ``solver_state``, ``controller_state`` or
                ``made_jump`` leaf whose shape starts with the batch shape is
                split between the elements, one that doesn't start with the
                batch's first dim is passed whole to each, and any other
                raises.

            vectorize_interpolation: whether to vectorize the interpolation
                using `VectorizedDenseInterpolation`. A solve with
                ``y0_core_ndim`` always does.
            y0_core_ndim: the number of trailing dims of each ``y0`` leaf that
                belong to one element (an int for every leaf, or a pytree of
                ints like ``y0`` or a prefix of it). The leading dims,
                broadcast with the shapes of ``t0``, ``t1`` and ``dt0``, are
                the batch.
                Giving it solves with ``loop_strategy`` and returns the
                solution batch-first.

        """
        # Parse `max_steps`, allowing for it to be overridden.
        max_steps = self.max_steps if max_steps is MISSING else max_steps
        # A `StepTo` grid takes exactly `len(ts) - 1` steps. An exact bound
        # matters because `RecursiveCheckpointAdjoint` sizes its checkpoints
        # from it. `len(ts)` is a shape, so it is static even under `jit`.
        if max_steps == MaxSteps.AUTO:
            max_steps = (
                len(self.stepsize_controller.ts) - 1
                if isinstance(self.stepsize_controller, dfx.StepTo)
                else default_max_steps
            )
        # Parse `event`, allowing for it to be overridden.
        event = self.event if event is MISSING else event

        # Solve with `diffrax.diffeqsolve`, using the `DiffEqSolver`'s `solver`,
        # `stepsize_controller` and `adjoint`.
        solve = ft.partial(
            dfx.diffeqsolve,
            terms,
            self.solver,
            args=args,
            saveat=saveat,
            stepsize_controller=self.stepsize_controller,
            adjoint=self.adjoint,
            event=event,
            max_steps=max_steps,
            throw=throw,
            progress_meter=progress_meter,
        )
        state = {
            "solver_state": solver_state,
            "controller_state": controller_state,
            "made_jump": made_jump,
        }

        # A declared batch, a per-element strategy or batched times go through
        # the loop strategy.
        if (
            y0_core_ndim is not None
            or self.loop_strategy not in (lstrat.NoLoop, lstrat.Determine)
            or jnp.ndim(t0) > 0
            or jnp.ndim(t1) > 0
            or (dt0 is not None and jnp.ndim(dt0) > 0)
        ):
            return solve_batched(
                self.loop_strategy,
                solve,
                t0,
                t1,
                dt0,
                y0,
                state,
                y0_core_ndim=y0_core_ndim,
            )

        soln: dfx.Solution = solve(t0=t0, t1=t1, dt0=dt0, y0=y0, **state)
        # Optionally vectorize the interpolation.
        if vectorize_interpolation and soln.interpolation is not None:
            soln = VectorizedDenseInterpolation.apply_to_solution(soln)

        return soln

    # -------------------------------------------

    # TODO: a contextmanager for producing a temporary DiffEqSolver with
    # different field values.

    @classmethod
    @dispatch.abstract
    def from_(
        cls: "type[AbstractDiffEqSolver]", *args: Any, **kwargs: Any
    ) -> "AbstractDiffEqSolver":
        """Construct an `AbstractDiffEqSolver` from arguments."""
        raise NotImplementedError  # pragma: no cover


# ==========================================================


@AbstractDiffEqSolver.__call__.dispatch  # type: ignore[attr-defined,untyped-decorator]
@ft.partial(eqx.filter_jit)
def call(self: "AbstractDiffEqSolver", terms: Any, /, **kwargs: Any) -> dfx.Solution:
    """Solve a differential equation, with keyword arguments."""
    t0 = kwargs.pop("t0")
    t1 = kwargs.pop("t1")
    dt0 = kwargs.pop("dt0", None)
    y0 = kwargs.pop("y0")
    args = kwargs.pop("args", None)
    out: dfx.Solution = self(terms, t0, t1, dt0, y0, args, **kwargs)  # type: ignore[assignment, call-arg]
    return out


# ==========================================================


@AbstractDiffEqSolver.from_.dispatch
def from_(
    cls: type[AbstractDiffEqSolver], obj: AbstractDiffEqSolver, /
) -> AbstractDiffEqSolver:
    """Construct a `DiffEqSolver` from another `DiffEqSolver`.

    The class types must match exactly.

    Examples
    --------
    >>> import diffrax as dfx
    >>> from diffraxtra import DiffEqSolver

    >>> solver = DiffEqSolver(dfx.Dopri5())
    >>> DiffEqSolver.from_(solver) is solver
    True

    """
    if type(obj) is not cls:  # pylint: disable=unidiomatic-typecheck
        raise TypeError(f"Cannot convert {type(obj)} to {cls}")
    return obj


@AbstractDiffEqSolver.from_.dispatch  # type: ignore[no-redef]
def from_(
    cls: type[AbstractDiffEqSolver],
    scheme: dfx.AbstractSolver,  # type: ignore[type-arg]
    /,
    **kwargs: Any,
) -> AbstractDiffEqSolver:
    """Construct a `DiffEqSolver` from a `diffrax.AbstractSolver`.

    Examples
    --------
    >>> import diffrax as dfx
    >>> from diffraxtra import DiffEqSolver

    >>> solver = DiffEqSolver.from_(dfx.Dopri5())

    >>> solver
    DiffEqSolver(...solver=Dopri5(...)...)

    """
    return cls(scheme, **kwargs)


@AbstractDiffEqSolver.from_.dispatch  # type: ignore[no-redef]
def from_(
    cls: type[AbstractDiffEqSolver], obj: Mapping[str, Any], /
) -> AbstractDiffEqSolver:
    """Construct a `DiffEqSolver` from a mapping.

    Examples
    --------
    >>> import diffrax as dfx
    >>> from diffraxtra import DiffEqSolver

    >>> solver = DiffEqSolver.from_({"solver": dfx.Dopri5(),
    ...       "stepsize_controller": dfx.PIDController(rtol=1e-5, atol=1e-5)})

    >>> solver
    DiffEqSolver(...solver=Dopri5(...)...
                 stepsize_controller=PIDController(...rtol=1e-05, atol=1e-05...)...)

    """
    return cls(**obj)


# TODO: fix `equinox.Partial` mypy type-arg error below
@AbstractDiffEqSolver.from_.dispatch  # type: ignore[no-redef]
def from_(
    cls: type[AbstractDiffEqSolver],
    obj: eqx.Partial,  # type: ignore[type-arg]
    /,
) -> AbstractDiffEqSolver:
    """Construct a `DiffEqSolver` from an `equinox.Partial`.

    Examples
    --------
    >>> import equinox as eqx
    >>> import diffrax as dfx
    >>> from diffraxtra import DiffEqSolver

    >>> partial = eqx.Partial(dfx.diffeqsolve, solver=dfx.Dopri5())

    >>> solver = DiffEqSolver.from_(partial)

    >>> solver
    DiffEqSolver(...solver=Dopri5(...)...)

    """
    obj = eqx.error_if(
        obj, obj.func is not dfx.diffeqsolve, "must be a partial of diffeqsolve"
    )
    return cls(**obj.keywords)  # TODO: what about obj.args?

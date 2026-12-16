"""vectorized wrapper around `diffrax.DenseInterpolation`.

This is private API.

"""

__all__ = ["AbstractVectorizedDenseInterpolation", "VectorizedDenseInterpolation"]

import functools as ft
import math
from collections.abc import Callable, Mapping
from typing import Any, TypeAlias, cast, final
from typing_extensions import override

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, Int, PyTree, Real, Shaped
from plum import dispatch

BatchedRealTimes: TypeAlias = Real[Array, "{self.batch_shape} times"]
BatchedRealScalar: TypeAlias = Real[Array, "{self.batch_shape}"]
BatchedIntScalar: TypeAlias = Int[Array, "{self.batch_shape}"]
RealScalarLike: TypeAlias = Float[ArrayLike, ""] | Int[ArrayLike, ""]
VecDenseInfos: TypeAlias = dict[
    str, PyTree[Shaped[Array, "{self.batch_shape} times-1 ..."]]
]
Shape: TypeAlias = tuple[int, ...]


class AbstractVectorizedDenseInterpolation(dfx.AbstractPath[Any]):
    """ABC for vectorized wrapper around a `diffrax.DenseInterpolation`."""

    #: Dense interpolation with flattened batch dimensions.
    scalar_interpolation: eqx.AbstractVar[dfx.DenseInterpolation]

    #: The batch shape of the interpolation without vectorization over the
    #: solver that produced this interpolation. E.g.
    batch_shape: eqx.AbstractVar[Shape]

    #: The number of leading dims of each interpolated ``y`` that are a batch
    #: solved as one system. `evaluate` puts them in front of the time dims.
    y_batch_ndim: int = eqx.field(default=0, static=True, kw_only=True)

    @property
    def batch_ndim(self) -> int:
        """The number of batch dimensions."""
        return len(self.batch_shape)

    @eqx.filter_jit
    def __call__(
        self,
        t0: Real[Array, "time"],
        t1: Real[Array, "time"] | None = None,
        left: bool = True,  # noqa: FBT001, FBT002
    ) -> PyTree[Shaped[Array, "?*shape"], "Y"]:  # type: ignore[name-defined]
        """Evaluate the interpolation."""
        return self.evaluate(t0, t1, left=left)

    # =======================
    # DenseInterpolation API
    # modified to have batch dimensions.

    @override
    @eqx.filter_jit
    def evaluate(
        self,
        t0: Real[ArrayLike, "*#time"],
        t1: Real[ArrayLike, "*#time"] | None = None,
        left: bool = True,
    ) -> PyTree[Shaped[Array, "?*shape"], "Y"]:  # type: ignore[name-defined]
        """Evaluate the interpolation at any point in the region of integration.

        Args:
            t0: The point to evaluate the solution at.
            t1: If passed, then the increment from `t0` to `t1` is returned.
                (``=evaluate(t1) - evaluate(t0)``)
            left: When evaluating at a jump in the solution, whether to return
                the left-limit or the right-limit at that point.

        Return:
            The solution at the given time, of shape
            ``(*batch, *y0.shape[:k], *time, *y0.shape[k:])`` with
            ``k = y_batch_ndim``.

        """
        # If t1, then return the difference
        if t1 is not None:
            t0, t1 = jnp.broadcast_arrays(t0, t1)
            return self.evaluate(t1, left=left) - self.evaluate(t0, left=left)

        # Prepare t0 for evaluation
        t0 = jnp.asarray(t0)  # ensure array
        t0shape = t0.shape  # store shape for unpacking
        t0 = jnp.atleast_1d(t0).flatten().astype(float)  # ensure >= 1D for vmap

        # Evaluate the scalar interpolation over the batch dimension of the
        # interpolator and an array of times.
        ys = jax.vmap(  # vmap over the batch dimension of the interpolator
            lambda interp: jax.vmap(ft.partial(interp.evaluate, left=left))(t0)
        )(self.scalar_interpolation)

        # Reshape the result to match the input shape in the time axes.
        # Since the interp is flattened, this is always the 1st index.
        ys = jax.tree.map(lambda x: x.reshape(x.shape[0], *t0shape, *x.shape[2:]), ys)

        # Reshape the 0th dimension back to the original batch shape.
        ys = jax.tree.map(lambda x: x.reshape(*self.batch_shape, *x.shape[1:]), ys)

        # Put the batch dims of y in front of the time dims.
        nb, nt, k = self.batch_ndim, len(t0shape), self.y_batch_ndim
        return jax.tree.map(
            lambda x: jnp.moveaxis(x, range(nb + nt, nb + nt + k), range(nb, nb + k)),
            ys,
        )

    @override
    @property
    def t0(self) -> BatchedRealScalar:  # type: ignore[override]
        """The start time of the interpolation."""
        flatt0 = jax.vmap(lambda x: x.t0)(self.scalar_interpolation)
        return cast("BatchedRealScalar", flatt0.reshape(*self.batch_shape))

    @override
    @property
    def t1(self) -> BatchedRealScalar:  # type: ignore[override]
        """The end time of the interpolation."""
        flatt1 = jax.vmap(lambda x: x.t1)(self.scalar_interpolation)
        return cast("BatchedRealScalar", flatt1.reshape(*self.batch_shape))

    @property
    def ts(self) -> BatchedRealTimes:
        """The times of the interpolation."""
        return self.scalar_interpolation.ts

    @property
    def ts_size(self) -> Int[Array, "..."]:  # TODO: shape
        """The number of times in the interpolation."""
        return cast("Array", self.scalar_interpolation.ts_size)

    @property
    def infos(self) -> VecDenseInfos:
        """The infos of the interpolation."""
        return self.scalar_interpolation.infos

    @property
    def interpolation_cls(self) -> Callable[..., dfx.AbstractLocalInterpolation]:
        """The interpolation class of the interpolation."""
        return self.scalar_interpolation.interpolation_cls

    @property
    def direction(self) -> BatchedIntScalar:
        """Direction vector."""
        return cast("BatchedIntScalar", self.scalar_interpolation.direction)

    @property
    def t0_if_trivial(self) -> BatchedRealScalar:
        """The start time of the interpolation if scalar input."""
        return cast("BatchedRealScalar", self.scalar_interpolation.t0_if_trivial)

    @property  # TODO: get the shape correct
    def y0_if_trivial(self) -> PyTree[RealScalarLike, "Y"]:  # type: ignore[name-defined]
        """The start value of the interpolation if scalar input."""
        return self.scalar_interpolation.y0_if_trivial


# =============================================================================


@final
class VectorizedDenseInterpolation(AbstractVectorizedDenseInterpolation):
    """Vectorized wrapper around a `diffrax.DenseInterpolation`.

    This also works on non-batched interpolations.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import diffrax as dfx

    We'll start with a non-batched interpolation:

    >>> vector_field = lambda t, y, args: -y
    >>> term = dfx.ODETerm(vector_field)
    >>> solver = dfx.Dopri5()
    >>> ts = jnp.array([0.0, 1, 2, 3])
    >>> saveat = dfx.SaveAt(ts=ts, dense=True)
    >>> stepsize_controller = dfx.PIDController(rtol=1e-5, atol=1e-5)

    >>> sol = dfx.diffeqsolve(
    ...     term, solver, t0=0, t1=3, dt0=0.1, y0=1, saveat=saveat,
    ...     stepsize_controller=stepsize_controller)
    >>> interp = VectorizedDenseInterpolation(sol.interpolation)

    >>> interp
    VectorizedDenseInterpolation(
      scalar_interpolation=DenseInterpolation(
        ts=f64[1,4097],
        ts_size=...i64[1],
        infos={'k': f64[1,4096,7], 'y0': f64[1,4096], 'y1': f64[1,4096]},
        interpolation_cls=..._Dopri5Interpolation...,
        direction=...i64[1],
        t0_if_trivial=f64[1],
        y0_if_trivial=f64[1]
      ),
      batch_shape=()
    )

    This can be evaluated by the normal means:

    >>> interp.evaluate(ts[-1])  # scalar evaluation
    Array(0.04978961, dtype=float64)

    It also works on arrays, without needed to manually apply `jax.vmap`:

    >>> interp.evaluate(ts)  # It works on arrays!
    Array([1. , 0.36788338, 0.13533922, 0.04978961], dtype=float64)

    >>> interp.evaluate(ts, ts[0])  # t1 - t0 mixed scalar and array
    Array([0. , 0.63211662, 0.86466078, 0.95021039], dtype=float64)

    Better yet, the time array may be arbitrarily shaped:

    >>> interp.evaluate(ts.reshape(2, 2)).round(3)
    Array([[1.   , 0.368],
           [0.135, 0.05 ]], dtype=float64)

    As a convenience, we can also apply the `VectorizedDenseInterpolation` to
    the solution to modify the interpolation "in-place" (when in a jitted
    context, otherwise out-of-place, returning a copy):

    >>> sol = VectorizedDenseInterpolation.apply_to_solution(sol)
    >>> isinstance(sol, dfx.Solution)
    True
    >>> isinstance(sol.interpolation, VectorizedDenseInterpolation)
    True

    Now we'll batch the interpolation:

    >>> @jax.vmap
    ... def solve(y0):
    ...     sol = dfx.diffeqsolve(
    ...         term, solver, t0=0, t1=3, dt0=0.1, y0=y0, saveat=saveat,
    ...         stepsize_controller=stepsize_controller)
    ...     return sol
    >>> sol = solve(jnp.array([1, 2, 3]))
    >>> interp = VectorizedDenseInterpolation(sol.interpolation)

    >>> interp.evaluate(ts[-1]).round(3)  # scalar eval of batched interp
    Array([0.05 , 0.1  , 0.149], dtype=float64)

    >>> interp.evaluate(ts).round(3)  # array eval of batched interp
    Array([[1.   , 0.368, 0.135, 0.05 ],
           [2.   , 0.736, 0.271, 0.1  ],
           [3.   , 1.104, 0.406, 0.149]], dtype=float64)

    >>> interp.evaluate(ts, ts[0]).round(3)  # mixed scalar and array eval
    Array([[0.   , 0.632, 0.865, 0.95 ],
           [0.   , 1.264, 1.729, 1.9  ],
           [0.   , 1.896, 2.594, 2.851]], dtype=float64)

    >>> ys = interp.evaluate(ts.reshape(2, 2)).round(3)  # arbitrary shape eval
    >>> ys
    Array([[[1.   , 0.368],
            [0.135, 0.05 ]],
           [[2.   , 0.736],
            [0.271, 0.1  ]],
           [[3.   , 1.104],
            [0.406, 0.149]]], dtype=float64)
    >>> ys.shape  # (batch, *times)
    (3, 2, 2)

    Let's inspect the rest of the API. First, the flattened) original
    interpolation

    >>> interp.scalar_interpolation
    DenseInterpolation(
      ts=f64[3,4097],
      ts_size=...i64[3],
      infos={'k': f64[3,4096,7], 'y0': f64[3,4096], 'y1': f64[3,4096]},
      interpolation_cls=..._Dopri5Interpolation...,
      direction=...i64[3],
      t0_if_trivial=f64[3],
      y0_if_trivial=f64[3]
    )

    >>> interp.batch_shape  # batch shape of the interpolation
    (3,)

    >>> interp.t0  # start time of the interpolation
    Array([0., 0., 0.], dtype=float64)

    >>> interp.t1  # end time of the interpolation
    Array([3., 3., 3.], dtype=float64)

    >>> interp.ts.shape  # times of the interpolation
    (3, 4097)

    >>> interp.ts_size
    Array([8, 9, 9], dtype=int64, weak_type=True)

    >>> jax.tree.map(lambda x: x.shape, interp.infos)
    {'k': (3, 4096, 7), 'y0': (3, 4096), 'y1': (3, 4096)}

    >>> interp.interpolation_cls
    <class 'diffrax..._Dopri5Interpolation'>

    >>> interp.direction
    Array([1, 1, 1], dtype=int64, weak_type=True)

    >>> interp.t0_if_trivial
    Array([0., 0., 0.], dtype=float64)

    >>> interp.y0_if_trivial
    Array([1., 2., 3.], dtype=float64)

    """

    #: Dense interpolation with flattened batch dimensions.
    scalar_interpolation: dfx.DenseInterpolation

    #: The batch shape of the interpolation without vectorization over the
    #: solver that produced this interpolation. E.g.
    batch_shape: Shape = eqx.field(converter=tuple)

    def __init__(
        self,
        scalar_interpolation: dfx.DenseInterpolation,
        batch_shape: Shape | None = None,
        *,
        y_batch_ndim: int = 0,
    ) -> None:
        self.y_batch_ndim = y_batch_ndim
        # Store the batch shape
        self.batch_shape = (
            jnp.shape(scalar_interpolation.t0_if_trivial)
            if batch_shape is None
            else batch_shape
        )

        # Flatten the batch shape of the interpolation
        self.scalar_interpolation = jax.tree.map(
            lambda x: x.reshape(
                math.prod(x.shape[: self.batch_ndim]), *x.shape[self.batch_ndim :]
            ),
            scalar_interpolation,
            is_leaf=eqx.is_array,
        )

    @classmethod
    @dispatch.abstract
    def from_(
        cls: "type[VectorizedDenseInterpolation]", *args: Any, **kw: Any
    ) -> "VectorizedDenseInterpolation":
        """Construct a `VectorizedDenseInterpolation` from arguments.

        Examples
        --------
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import diffrax as dfx

        >>> vector_field = lambda t, y, args: -y
        >>> term = dfx.ODETerm(vector_field)
        >>> solver = dfx.Dopri5()
        >>> ts = jnp.array([0.0, 1, 2, 3])
        >>> saveat = dfx.SaveAt(ts=ts, dense=True)
        >>> stepsize_controller = dfx.PIDController(rtol=1e-5, atol=1e-5)

        >>> soln = dfx.diffeqsolve(
        ...     term, solver, t0=0, t1=3, dt0=0.1, y0=1, saveat=saveat,
        ...     stepsize_controller=stepsize_controller)

        This can be constructed from a `diffrax.DenseInterpolation`:

        >>> interp = VectorizedDenseInterpolation.from_(soln.interpolation)
        >>> interp
        VectorizedDenseInterpolation(
            scalar_interpolation=DenseInterpolation( ... ),
            batch_shape=()
        )

        Or from a `VectorizedDenseInterpolation`, returning the same object:

        >>> VectorizedDenseInterpolation.from_(interp) is interp
        True

        The `batch_shape` can be specified manually:

        >>> interp = VectorizedDenseInterpolation.from_(
        ...     soln.interpolation, ())
        >>> interp
        VectorizedDenseInterpolation(
            scalar_interpolation=DenseInterpolation( ... ),
            batch_shape=()
        )

        Everything can be packaged in a `Mapping`:

        >>> interp = VectorizedDenseInterpolation.from_(
        ...     {"scalar_interpolation": soln.interpolation})
        >>> interp
        VectorizedDenseInterpolation(
            scalar_interpolation=DenseInterpolation( ... ),
            batch_shape=()
        )

        """
        raise NotImplementedError  # pragma: no cover

    # =======================
    # Convenience methods

    @classmethod
    def apply_to_solution(
        cls, soln: dfx.Solution, /, *, y_batch_ndim: int = 0
    ) -> dfx.Solution:
        """Make a `diffrax.Solution` interpolation vectorized.

        This does an out-of-place transformation, wrapping the interpolation
        in a `VectorizedDenseInterpolation` with the given ``y_batch_ndim``.

        Examples
        --------
        >>> import diffrax as dfx
        >>> import jax.numpy as jnp
        >>> from diffraxtra import VectorizedDenseInterpolation

        One solve of a batch of 3 two-vectors puts the batch after the times.
        ``y_batch_ndim=1`` moves it in front.

        >>> term = dfx.ODETerm(lambda t, y, args: -y)
        >>> sol = dfx.diffeqsolve(term, dfx.Dopri5(), 0, 1, 0.1, jnp.ones((3, 2)),
        ...                       saveat=dfx.SaveAt(dense=True))
        >>> t = jnp.array([0.25, 0.5, 0.75, 1.0])
        >>> VectorizedDenseInterpolation.apply_to_solution(sol).evaluate(t).shape
        (4, 3, 2)
        >>> vec = VectorizedDenseInterpolation.apply_to_solution(sol, y_batch_ndim=1)
        >>> vec.evaluate(t).shape
        (3, 4, 2)

        An already vectorized solution is returned as is, if its
        ``y_batch_ndim`` matches.

        >>> VectorizedDenseInterpolation.apply_to_solution(vec, y_batch_ndim=1) is vec
        True
        >>> VectorizedDenseInterpolation.apply_to_solution(vec)
        Traceback (most recent call last):
        ...
        ValueError: the solution is already vectorized with y_batch_ndim=1; got 0

        """
        if soln.interpolation is None:
            return soln
        if isinstance(soln.interpolation, cls):  # type: ignore[unreachable]
            if soln.interpolation.y_batch_ndim != y_batch_ndim:  # type: ignore[unreachable]
                msg = (
                    "the solution is already vectorized with y_batch_ndim="
                    f"{soln.interpolation.y_batch_ndim}; got {y_batch_ndim}"
                )
                raise ValueError(msg)
            return soln

        vec_soln: dfx.Solution = eqx.tree_at(
            lambda tree: tree.interpolation,
            soln,
            cls(soln.interpolation, y_batch_ndim=y_batch_ndim),
        )
        return vec_soln


# ===================================================================


@VectorizedDenseInterpolation.from_.dispatch
def from_(
    _: type[VectorizedDenseInterpolation], obj: VectorizedDenseInterpolation, /
) -> VectorizedDenseInterpolation:
    """Construct from a `VectorizedDenseInterpolation`.

    This is a no-op.

    """
    return obj


@VectorizedDenseInterpolation.from_.dispatch  # type: ignore[no-redef]
def from_(
    cls: type[VectorizedDenseInterpolation], obj: Mapping[str, Any], /
) -> VectorizedDenseInterpolation:
    """Construct from a `Mapping`."""
    return cls(**obj)


@VectorizedDenseInterpolation.from_.dispatch  # type: ignore[no-redef]
def from_(
    cls: type[VectorizedDenseInterpolation],
    obj: dfx.DenseInterpolation,
    batch_shape: Any | None = None,
    /,
) -> VectorizedDenseInterpolation:
    """Construct from a `diffrax.DenseInterpolation`."""
    return cls(obj, batch_shape)

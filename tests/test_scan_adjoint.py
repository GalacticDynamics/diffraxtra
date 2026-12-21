"""`ScanAdjoint` must match `DirectAdjoint`."""

import functools as ft
import os
import subprocess
import sys

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffraxtra import ScanAdjoint, fixed_steps

N, DT = 7, 0.1


def decay(t, y, a):
    """Relax towards a sine at rate ``a``."""
    return -a * y + jnp.sin(t)


def problem(solver, y0):
    """Make the terms and initial state: an oscillator for the two-term solver."""
    if isinstance(solver, dfx.SemiImplicitEuler):
        terms = (dfx.ODETerm(lambda _t, p, _a: p), dfx.ODETerm(lambda _t, q, a: -a * q))
        return terms, (y0, 0.5 * y0)
    return dfx.ODETerm(decay), y0


def grid(controller, backward, n):
    """``(t0, t1, dt0, stepsize_controller, ts)``, ``ts`` being the grid."""
    t0, dt = (n * DT, -DT) if backward else (0.0, DT)
    if controller == "stepto":
        t0, t1, stepto, _ = fixed_steps(t0, dt, n)
        return t0, t1, None, stepto, stepto.ts
    ts = t0 + dt * jnp.arange(n + 1)
    return t0, ts[-1], dt, dfx.ConstantStepSize(), ts


def make_saveat(kind, ts):
    """Make each `diffrax.SaveAt` variant, with ``ts`` the step grid."""
    on_grid = ts[jnp.array([0, 2, 3, N])]
    off_grid = ts[0] + (ts[1] - ts[0]) * jnp.array([0.5, 2.25, 6.9])
    square = lambda _t, y, _a: jax.tree.map(jnp.square, y)  # noqa: E731
    return {
        "ts_grid": dfx.SaveAt(ts=ts),  # two saves in the first step
        "all": dfx.SaveAt(t0=True, t1=True, ts=off_grid),
        "steps_3": dfx.SaveAt(t0=True, t1=True, steps=3),  # saved at block ends
        "fn": dfx.SaveAt(ts=on_grid, fn=square),
        "subs": dfx.SaveAt(
            subs=[
                dfx.SubSaveAt(t1=True),
                dfx.SubSaveAt(ts=off_grid, fn=square),
                dfx.SubSaveAt(steps=True),
            ]
        ),
    }[kind]


def solve(
    adjoint,
    a=1.3,
    y0=1.0,
    *,
    solver=None,
    controller="stepto",
    saveat="all",
    backward=False,
    n=N,
):
    """Solve on a grid of ``n`` fixed steps."""
    solver = solver or dfx.Euler()
    t0, t1, dt0, stepsize_controller, ts = grid(controller, backward, n)
    terms, y0 = problem(solver, jnp.asarray(y0))
    return dfx.diffeqsolve(
        terms,
        solver,
        t0,
        t1,
        dt0,
        y0,
        args=a,
        stepsize_controller=stepsize_controller,
        max_steps=n,
        saveat=make_saveat(saveat, ts),
        adjoint=adjoint,
    )


def assert_same(a, b):
    """Check two solutions take the same steps and agree to rounding."""
    jax.tree.map(np.testing.assert_array_equal, a.ts, b.ts)
    # XLA compiles the scan and the while loop differently, so ys can differ
    # in the last bit (seen with Heun on Linux, jax 0.4.38).
    jax.tree.map(ft.partial(np.testing.assert_array_max_ulp, maxulp=4), a.ys, b.ys)
    for k in ("num_steps", "num_accepted_steps", "num_rejected_steps", "max_steps"):
        x, y = a.stats[k], b.stats[k]
        np.testing.assert_array_equal(x, y)
        assert (type(x), jnp.result_type(x)) == (type(y), jnp.result_type(y))
    assert jnp.all(a.result == b.result)


SOLVERS = [dfx.Euler(), dfx.Heun(), dfx.Tsit5(), dfx.SemiImplicitEuler()]


@pytest.mark.parametrize("solver", SOLVERS, ids=lambda s: type(s).__name__)
@pytest.mark.parametrize("controller", ["stepto", "constant"])
@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_matches_direct(solver, controller, backward):
    """Values, times and stats equal DirectAdjoint's for every solver."""
    kw = {"solver": solver, "controller": controller, "backward": backward}
    assert_same(solve(ScanAdjoint(), **kw), solve(dfx.DirectAdjoint(), **kw))


@pytest.mark.parametrize("saveat", ["ts_grid", "steps_3", "fn", "subs"])
@pytest.mark.parametrize("controller", ["stepto", "constant"])
@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_saveat(saveat, controller, backward):
    """Every supported `diffrax.SaveAt` saves what DirectAdjoint saves."""
    kw = {"saveat": saveat, "controller": controller, "backward": backward}
    assert_same(solve(ScanAdjoint(), **kw), solve(dfx.DirectAdjoint(), **kw))


def loss(adjoint, solver, controller="stepto"):
    """Make a scalar of the saved states, as a function of ``(a, y0)``."""

    def f(w):
        soln = solve(adjoint, *w, solver=solver, controller=controller)
        return sum(jnp.sum(jnp.sin(y)) for y in jax.tree.leaves(soln.ys))

    return f


@pytest.mark.parametrize("solver", SOLVERS, ids=lambda s: type(s).__name__)
def test_derivatives(solver):
    """``grad``, ``jvp`` and ``jacfwd(jacrev)`` agree with DirectAdjoint."""
    w = jnp.array([1.3, 0.8])
    f, g = loss(ScanAdjoint(), solver), loss(dfx.DirectAdjoint(), solver)
    close = lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-14)  # noqa: E731
    close(jax.grad(f)(w), jax.grad(g)(w))
    v = jnp.array([0.3, -1.0])
    jax.tree.map(close, jax.jvp(f, (w,), (v,)), jax.jvp(g, (w,), (v,)))
    close(jax.jacfwd(jax.jacrev(f))(w), jax.jacfwd(jax.jacrev(g))(w))


@pytest.mark.parametrize("every", [None, 1, 50])
def test_block_sizes(every):
    """Any block size, divisible or not, gives the same values and gradients."""
    kw = {"saveat": "steps_3", "n": 20}
    assert_same(solve(ScanAdjoint(every), **kw), solve(dfx.DirectAdjoint(), **kw))
    grad = lambda adj: jax.grad(lambda a: solve(adj, a, **kw).ys[-1])(1.3)  # noqa: E731
    np.testing.assert_allclose(
        grad(ScanAdjoint(every)), grad(dfx.DirectAdjoint()), rtol=1e-13
    )


def test_vmap():
    """Batched initial states and batched grids, as with ``jax.vmap``."""

    def f(adjoint, t0, y0):
        t0, t1, stepto, n = fixed_steps(t0, DT, N)
        saveat = dfx.SaveAt(t1=True, ts=stepto.ts[jnp.array([2, 5])])
        return dfx.diffeqsolve(
            dfx.ODETerm(decay), dfx.Tsit5(), t0, t1, None, y0, args=1.3,
            stepsize_controller=stepto, max_steps=n, saveat=saveat, adjoint=adjoint,
        )  # fmt: skip

    t0s, y0s = jnp.array([0.0, 0.5, 1.0]), jnp.array([1.0, 2.0, 3.0])
    for t0, y0 in [(0.0, y0s), (t0s, 1.0), (t0s, y0s)]:
        in_axes = (None, *(0 if jnp.ndim(x) else None for x in (t0, y0)))
        batched = jax.vmap(f, in_axes=in_axes)
        assert_same(
            batched(ScanAdjoint(), t0, y0), batched(dfx.DirectAdjoint(), t0, y0)
        )


def test_constant_step_size_times():
    """Constant step times match diffrax's bit for bit, not just to an ULP."""
    n, t1 = 77, 0.77

    def f(adjoint):
        return dfx.diffeqsolve(
            dfx.ODETerm(decay), dfx.Euler(), 0.0, t1, t1 / n, 1.0, args=1.3,
            max_steps=n, saveat=dfx.SaveAt(steps=True), adjoint=adjoint,
        )  # fmt: skip

    assert_same(f(ScanAdjoint()), f(dfx.DirectAdjoint()))


def test_constant_step_size_hessian_in_t1():
    """Second derivatives through the controller's times agree."""

    def hess(adjoint):
        def y1(t1):
            return dfx.diffeqsolve(
                dfx.ODETerm(decay), dfx.Heun(), 0.0, t1, t1 / N, 1.0, args=1.3,
                max_steps=N, adjoint=adjoint,
            ).ys[-1]  # fmt: skip

        return jax.hessian(y1)(1.0)

    np.testing.assert_allclose(hess(ScanAdjoint()), hess(dfx.DirectAdjoint()))


def test_sde():
    """An SDE on a `diffrax.VirtualBrownianTree` matches DirectAdjoint."""
    t0, t1, stepto, n = fixed_steps(0.0, DT, N)
    bm = dfx.VirtualBrownianTree(t0, t1, tol=1e-3, shape=(), key=jax.random.key(0))

    def f(adjoint, a):
        terms = dfx.MultiTerm(
            dfx.ODETerm(decay), dfx.ControlTerm(lambda _t, y, _a: 0.1 * y, bm)
        )
        return dfx.diffeqsolve(
            terms, dfx.Euler(), t0, t1, None, 1.0, args=a, stepsize_controller=stepto,
            max_steps=n, saveat=dfx.SaveAt(t0=True, t1=True), adjoint=adjoint,
        )  # fmt: skip

    assert_same(f(ScanAdjoint(), 1.3), f(dfx.DirectAdjoint(), 1.3))
    grad = lambda adj: jax.grad(lambda a: f(adj, a).ys[-1])(1.3)  # noqa: E731
    np.testing.assert_allclose(grad(ScanAdjoint()), grad(dfx.DirectAdjoint()))


class _StepTo(dfx.StepTo):
    """A subclass may reject steps, which the scan would ignore."""


@pytest.mark.parametrize(
    ("kw", "error", "match"),
    [
        (
            {"stepsize_controller": dfx.PIDController(rtol=1e-3, atol=1e-3), "dt0": DT},
            TypeError,
            "needs fixed steps",
        ),
        ({"max_steps": None}, ValueError, "not None"),
        ({"max_steps": N + 1}, ValueError, "len\\(ts\\) - 1 = 7, got 8"),
        (
            {"event": dfx.Event(lambda t, _y, _a, **_kw: t > 0.3)},
            ValueError,
            "events",
        ),
        ({"saveat": dfx.SaveAt(dense=True)}, ValueError, "dense"),
        ({"progress_meter": dfx.TextProgressMeter()}, TypeError, "progress meters"),
        ({"made_jump": True}, ValueError, "made_jump"),
        ({"controller_state": jnp.array(0)}, ValueError, "controller_state"),
        (
            {"stepsize_controller": _StepTo(ts=DT * jnp.arange(N + 1))},
            TypeError,
            "needs fixed steps",
        ),
    ],
    ids=[
        "adaptive",
        "max_steps_none",
        "stepto_length",
        "event",
        "dense",
        "meter",
        "jump",
        "controller_state",
        "controller_subclass",
    ],
)
def test_raises(kw, error, match):
    """Unsupported requests raise, when ``diffeqsolve`` arguments are overridden."""
    t0, t1, stepto, n = fixed_steps(0.0, DT, N)
    kw = {
        "stepsize_controller": stepto,
        "max_steps": n,
        "dt0": None,
        "t1": t1,
        "adjoint": ScanAdjoint(),
    } | kw
    with pytest.raises(error, match=match):
        dfx.diffeqsolve(dfx.ODETerm(decay), dfx.Euler(), t0, y0=1.0, args=1.3, **kw)


def test_checkpoint_every_positive():
    """A block needs at least one step."""
    with pytest.raises(ValueError, match="at least 1, got 0"):
        ScanAdjoint(0)


def test_solver_failure_propagates():
    """A failed root find sets ``result``, so ``throw=True`` raises."""
    solver = dfx.ImplicitEuler(
        root_finder=dfx.VeryChord(rtol=1e-12, atol=1e-12), root_find_max_steps=1
    )
    stiff = dfx.ODETerm(lambda _t, y, _a: -1e3 * y**3)
    t0, t1, stepto, n = fixed_steps(0.0, DT, N)

    def f(adjoint, throw=False):  # noqa: FBT002
        return dfx.diffeqsolve(
            stiff, solver, t0, t1, None, 1.0, stepsize_controller=stepto,
            max_steps=n, adjoint=adjoint, throw=throw,
        )  # fmt: skip

    expected = f(dfx.DirectAdjoint())
    assert expected.result != dfx.RESULTS.successful
    assert f(ScanAdjoint()).result == expected.result
    with pytest.raises(Exception, match=r"(?i)nonlinear solve"):
        f(ScanAdjoint(), throw=True)


# Block size 2 saves `steps=True` every step rather than at block ends.
@pytest.mark.parametrize("every", [None, 2])
@pytest.mark.parametrize("n", [1, 10])
@pytest.mark.parametrize(
    "saveat", [dfx.SaveAt(t1=True), dfx.SaveAt(steps=True)], ids=["t1", "steps"]
)
def test_t1_derivative_with_separate_grid(saveat, n, every):
    """Derivatives in ``t1`` and the grid's end split as diffrax splits them."""

    def f(t1, end, adjoint):
        ts = jnp.linspace(0.0, 1.0, n + 1).at[-1].set(end)
        soln = dfx.diffeqsolve(
            dfx.ODETerm(decay), dfx.Heun(), 0.0, t1, None, 1.0, args=1.3,
            saveat=saveat, stepsize_controller=dfx.StepTo(ts), max_steps=n,
            adjoint=adjoint,
        )  # fmt: skip
        return jnp.sum(soln.ys) + jnp.sum(soln.ts)

    grad = jax.grad(f, argnums=(0, 1))
    expected = grad(1.0, 1.0, dfx.DirectAdjoint())
    assert expected[0] != 0
    np.testing.assert_allclose(grad(1.0, 1.0, ScanAdjoint(every)), expected, rtol=1e-12)


# Block size 2 (the default here) saves at block ends; 3 saves every step.
@pytest.mark.parametrize("every", [None, 3])
def test_fn_runs_only_when_saving(every):
    """``fn`` with an infinite gradient where nothing is saved, as in diffrax."""

    # y is 0 after 2 steps, where sqrt(y**2) has no gradient; it saves after 4.
    def f(y0, adjoint):
        soln = dfx.diffeqsolve(
            dfx.ODETerm(lambda _t, y, a: -a * jnp.ones_like(y)), dfx.Euler(),
            0.0, 2.0, 0.25, y0, args=1.0, max_steps=8, adjoint=adjoint,
            saveat=dfx.SaveAt(steps=4, fn=lambda _t, y, _a: jnp.sqrt(y**2)),
        )  # fmt: skip
        return jnp.sum(soln.ys)

    expected = jax.grad(f)(0.5, dfx.DirectAdjoint())
    assert jnp.isfinite(expected)
    assert jax.grad(f)(0.5, ScanAdjoint(every)) == expected


def test_ts_fn_runs_only_when_saving():
    """``SaveAt(ts=..., fn=...)`` skips save times that are not due yet."""
    # The first step's interpolant reaches y < 0 at t=10, where sqrt has no
    # gradient.
    saveat = dfx.SaveAt(ts=jnp.array([0.0, 10.0]), fn=lambda _t, y, _a: jnp.sqrt(y))

    def f(y0, adjoint):
        soln = dfx.diffeqsolve(
            dfx.ODETerm(decay), dfx.Euler(), 0.0, 10.0, None, y0, args=1.0,
            stepsize_controller=dfx.StepTo(jnp.linspace(0.0, 10.0, 21)),
            saveat=saveat,
            max_steps=20, adjoint=adjoint,
        )  # fmt: skip
        return jnp.sum(soln.ys)

    expected = jax.grad(f)(1.0, dfx.DirectAdjoint())
    assert jnp.isfinite(expected)
    assert jax.grad(f)(1.0, ScanAdjoint()) == expected


# diffrax takes 2 steps where the count is 1, and 1 where it is 2.
@pytest.mark.parametrize(
    ("t0", "t1", "dt0"),
    [(0.0, 1.0, float(np.nextafter(1.0, 0.0))), (1e6, 1e6 + 1.0, 1.0 - 1e-11)],
    ids=["short", "rounds-onto-t1"],
)
@pytest.mark.parametrize("max_steps", [1, 2])
def test_constant_step_count_changed_by_rounding_raises(t0, t1, dt0, max_steps):
    """The first step's end rounding across ``t1`` changes diffrax's count."""
    with pytest.raises(Exception, match="ConstantStepSize"):
        dfx.diffeqsolve(
            dfx.ODETerm(decay), dfx.Euler(), t0, t1, dt0, 1.0, args=1.0,
            max_steps=max_steps, adjoint=ScanAdjoint(), throw=False,
        )  # fmt: skip


# Solves where diffrax and ScanAdjoint differ: the keyword arguments, and the
# message ScanAdjoint raises.
_NEAR_T1 = ft.reduce(lambda t, _: np.nextafter(t, 0.0), range(50), 1.0)
RUNTIME_ERRORS = {
    # diffrax takes 4 steps here.
    "count": ({"dt0": 1 / 3 - 1e-9, "max_steps": 3}, "ConstantStepSize"),
    # diffrax moves the second step's end to t1.
    "near-t1": (
        {
            "stepsize_controller": dfx.StepTo(jnp.array([0.0, 0.5, _NEAR_T1, 1.0])),
            "max_steps": 3,
        },
        "100 ULPs",
    ),
    "three-ts": (
        {
            "dt0": 0.5,
            "max_steps": 2,
            "saveat": dfx.SaveAt(ts=jnp.array([0.1, 0.2, 0.3, 1.0])),
        },
        "two of SaveAt",
    ),
}
TRANSFORMS = {
    "primal": lambda f: f,
    "grad": jax.grad,
    "jvp": lambda f: lambda p: jax.jvp(f, (p,), (1.0,))[1],
    "vjp": lambda f: lambda p: jax.vjp(f, p)[1](1.0),
    "hessian": jax.hessian,
    "vmap-grad": lambda f: lambda p: jax.vmap(jax.grad(f))(jnp.stack([p, p])),
    "jvp-of-value": lambda f: lambda p: jax.jvp(jax.value_and_grad(f), (p,), (1.0,))[1][
        0
    ],
}


@pytest.mark.parametrize("case", RUNTIME_ERRORS)
@pytest.mark.parametrize("transform", TRANSFORMS)
@pytest.mark.parametrize("loss", ["linear", "square"])
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_runtime_errors_under_every_transform(case, transform, loss, jit):
    """Each transform raises or agrees with DirectAdjoint.

    A transform that needs no values at all, such as the Hessian of a loss
    linear in y0, gives the same answer as DirectAdjoint without the check.
    """
    kw, match = RUNTIME_ERRORS[case]

    def run(adjoint, max_steps):
        def f(y0):
            soln = dfx.diffeqsolve(
                dfx.ODETerm(decay), dfx.Euler(), 0.0, 1.0, y0=y0, args=1.3,
                adjoint=adjoint, throw=False,
                **{"dt0": None, **kw, "max_steps": max_steps},
            )  # fmt: skip
            return jnp.sum(soln.ys if loss == "linear" else soln.ys**2)

        g = TRANSFORMS[transform](f)
        return (jax.jit(g) if jit else g)(1.0)

    try:
        out = run(ScanAdjoint(), kw["max_steps"])
    except Exception as e:  # noqa: BLE001
        assert match in str(e)  # noqa: PT017
        return
    np.testing.assert_allclose(out, run(dfx.DirectAdjoint(), 16), rtol=1e-12)


@pytest.mark.parametrize(
    "y0", [complex(np.inf, 0), complex(1, -0.0), 1e-310], ids=["inf", "-0", "subnormal"]
)
@pytest.mark.filterwarnings("ignore:Complex dtype support in Diffrax")
def test_values_kept_bit_for_bit(y0):
    """The error check changes no saved value, not even its bits."""

    def f(adjoint):
        return dfx.diffeqsolve(
            dfx.ODETerm(lambda _t, y, _a: jnp.zeros_like(y)), dfx.Euler(),
            0.0, 1.0, 0.25, jnp.asarray(y0), max_steps=4, adjoint=adjoint,
            saveat=dfx.SaveAt(t0=True, steps=True),
        ).ys  # fmt: skip

    np.testing.assert_array_equal(
        *(np.asarray(f(a)).view(np.uint8) for a in (ScanAdjoint(), dfx.DirectAdjoint()))
    )


def test_nan_mode_derivatives_are_nan():
    """Under EQX_ON_ERROR=nan, a failed check makes nonzero derivatives NaN."""
    code = """
import diffrax as dfx, jax, jax.numpy as jnp
from diffraxtra import ScanAdjoint
jax.config.update("jax_enable_x64", True)
def f(a):
    return dfx.diffeqsolve(
        dfx.ODETerm(lambda t, y, a: -a * y), dfx.Euler(), 0.0, 1.0, 0.34, 1.0,
        args=a, max_steps=4, throw=False, adjoint=ScanAdjoint()).ys[-1]
g = jax.grad(f)
print(f(1.3), g(1.3), jax.jit(g)(1.3), jax.jvp(f, (1.3,), (1.0,))[1])
"""
    env = {**os.environ, "EQX_ON_ERROR": "nan"}
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == ["nan"] * 4, out


@pytest.mark.parametrize("controller", ["stepto", "constant"])
def test_export_under_nan_mode(controller):
    """Under EQX_ON_ERROR=nan a solve exports, with no host callback."""
    pytest.importorskip("jax.export")  # Needs absl on old jax.
    code = f"""
import diffrax as dfx, jax, jax.numpy as jnp
from jax import export
from diffraxtra import ScanAdjoint
jax.config.update("jax_enable_x64", True)
ts = jnp.linspace(0.0, 1.0, 11)
if "{controller}" == "stepto":
    ctrl, dt0 = dfx.StepTo(ts=ts), None
else:
    ctrl, dt0 = dfx.ConstantStepSize(), 0.1
def f(adjoint, a):
    return dfx.diffeqsolve(
        dfx.ODETerm(lambda t, y, a: -a * y), dfx.Euler(), 0.0, 1.0, dt0, 1.0,
        args=a, stepsize_controller=ctrl, max_steps=10, adjoint=adjoint).ys[-1]
exp = export.export(jax.jit(lambda a: f(ScanAdjoint(), a)))(jnp.float64(1.3))
print("callback" in exp.mlir_module(), exp.call(1.3), f(dfx.DirectAdjoint(), 1.3))
"""
    env = {**os.environ, "EQX_ON_ERROR": "nan"}
    callback, ours, theirs = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert callback == "False"
    np.testing.assert_allclose(float(ours), float(theirs), rtol=1e-12)


def test_integer_grid():
    """An integer `diffrax.StepTo` grid steps in diffrax's float time."""

    def f(adjoint):
        return dfx.diffeqsolve(
            dfx.ODETerm(decay), dfx.Euler(), 0, N, None, 1.0, args=1.3,
            stepsize_controller=dfx.StepTo(ts=jnp.arange(N + 1)), max_steps=N,
            saveat=dfx.SaveAt(ts=jnp.arange(N + 1)), adjoint=adjoint,
        )  # fmt: skip

    assert_same(f(ScanAdjoint()), f(dfx.DirectAdjoint()))


def test_t0_equals_t1():
    """With ``t0 == t1`` there are no steps, and saves still match."""

    def f(adjoint):
        return dfx.diffeqsolve(
            dfx.ODETerm(decay), dfx.Euler(), 0.5, 0.5, DT, 1.0, args=1.3,
            max_steps=0, saveat=dfx.SaveAt(t0=True, t1=True, ts=jnp.array([0.5])),
            adjoint=adjoint,
        )  # fmt: skip

    assert_same(f(ScanAdjoint()), f(dfx.DirectAdjoint()))

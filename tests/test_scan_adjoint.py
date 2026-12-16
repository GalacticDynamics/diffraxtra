"""`ScanAdjoint` must match `DirectAdjoint`."""

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np

from diffraxtra import ScanAdjoint, fixed_steps


def decay(t, y, _args):
    """Relax towards a sine."""
    return -y + jnp.sin(t)


def solve(adjoint, y0=1.0, *, saveat=None, solver=None, n=7):
    """Solve `decay` on a `fixed_steps` grid."""
    t0, t1, stepto, max_steps = fixed_steps(0.0, 0.1, n)
    return dfx.diffeqsolve(
        dfx.ODETerm(decay),
        solver or dfx.Euler(),
        t0,
        t1,
        None,
        y0,
        stepsize_controller=stepto,
        max_steps=max_steps,
        saveat=saveat or dfx.SaveAt(t1=True),
        adjoint=adjoint,
    )


def assert_same(a, b):
    """Check two solutions are identical."""
    np.testing.assert_array_equal(a.ts, b.ts)
    jax.tree.map(np.testing.assert_array_equal, a.ys, b.ys)
    for k in ("num_steps", "num_accepted_steps", "num_rejected_steps", "max_steps"):
        np.testing.assert_array_equal(a.stats[k], b.stats[k])
    assert a.result == b.result


def test_matches_direct():
    """Values, times and stats equal DirectAdjoint's."""
    assert_same(solve(ScanAdjoint()), solve(dfx.DirectAdjoint()))

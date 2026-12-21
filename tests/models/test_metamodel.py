"""MetaModel bookkeeping and the interpolation that projects grid models onto map pixels."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from witch import utils as wu
from witch.containers import MetaModel
from witch.utils import NullComm


def test_bookkeeping_properties_without_models():
    """
    The bookkeeping properties work and keep their types.
    Regression test for a global np -> jnp replace that broke all of them while every
    other test still passed. `to_fit_idx` has to stay numpy so it is concrete inside jit,
    and `par_names` holds strings, which JAX arrays can't.
    """
    metamodel = MetaModel(
        NullComm(),
        (),
        (),
        (),
        (),
        (),
        jnp.zeros(3),
        jnp.zeros(3),
        jnp.zeros((3, 3)),
        jnp.asarray(0.0),
    )

    assert len(metamodel.par_names) == 3
    assert isinstance(metamodel.to_fit_idx, np.ndarray)
    assert len(metamodel.to_fit_idx) == 0
    assert not np.any(np.asarray(metamodel.to_fit))
    assert not np.any(np.asarray(metamodel.to_fit_ever))
    low, high = metamodel.priors
    assert low.shape == high.shape == (3,)


@pytest.mark.parametrize("warp", [0.0, 0.4])
def test_bilinear_interp(warp):
    """
    `bilinear_interp`, which projects the grid models onto map pixels, finds the right cell on
    grids that are uniform to within one cell (like a projected WCS): it returns the node values
    at the nodes, the bilinear blend of a cell's corners inside it, and 0 outside the grid.
    """
    n = 40
    u = np.linspace(-1, 1, n)
    # With warp the nodes are up to 0.2 cells from uniform
    xp = 50 * u + warp * 50 / n * np.sin(3 * u)
    yp = 40 * u - 0.3 + warp * 40 / n * u**2
    fp = np.random.default_rng(0).normal(size=(n, n))
    interp = jax.jit(
        lambda x, y, f: wu.bilinear_interp(x, y, jnp.array(xp), jnp.array(yp), f)
    )

    # At every node, edges included, the value is the node's
    xx, yy = np.meshgrid(xp, yp, indexing="ij")
    np.testing.assert_allclose(interp(xx, yy, fp), fp, atol=1e-12)

    # A fraction (t, s) into every cell the value is that cell's bilinear blend
    # (1 - t)(1 - s) f00 + t (1 - s) f10 + (1 - t) s f01 + t s f11. With random node values a
    # wrong cell extrapolates from other nodes and misses it; points 5% from an edge are where
    # a cell search that assumes a uniform grid goes wrong
    for t, s in ((0.5, 0.0), (0.0, 0.5), (0.5, 0.5), (0.05, 0.95), (0.95, 0.05)):
        xx, yy = np.meshgrid(
            xp[:-1] + t * np.diff(xp), yp[:-1] + s * np.diff(yp), indexing="ij"
        )
        blend = (
            (1 - t) * (1 - s) * fp[:-1, :-1]
            + t * (1 - s) * fp[1:, :-1]
            + (1 - t) * s * fp[:-1, 1:]
            + t * s * fp[1:, 1:]
        )
        np.testing.assert_allclose(interp(xx, yy, fp), blend, atol=1e-12)

    # Outside the grid on any side it is 0
    x_out = np.array([xp[0] - 1.0, xp[-1] + 1.0, 0.0, 0.0])
    y_out = np.array([0.0, 0.0, yp[0] - 1.0, yp[-1] + 1.0])
    np.testing.assert_array_equal(interp(x_out, y_out, fp), 0.0)

    # It is linear in the node values, so the gradient of the sum of the interpolated values
    # with respect to them, dotted with them, gives that sum back
    rng = np.random.default_rng(1)
    x = rng.uniform(xp[0], xp[-1], 500)
    y = rng.uniform(yp[0], yp[-1], 500)
    grad = jax.grad(lambda f: interp(x, y, f).sum())(jnp.array(fp))
    np.testing.assert_allclose(jnp.sum(grad * fp), interp(x, y, fp).sum(), rtol=1e-12)

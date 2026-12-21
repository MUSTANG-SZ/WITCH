"""
The model containers: MetaModel bookkeeping, saving and loading a Model and checking a
checkpointed one matches the config, and the interpolation that projects grid models onto map pixels.
"""

from copy import deepcopy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from witch import utils as wu
from witch.containers import MetaModel, Model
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


# An elliptical cluster with a point source, fit over two rounds
MODEL_CFG = {
    "n_rounds": 2,
    "coords": {
        "r_map": 30.0,
        "dr": 2.0,
        "x0": 0.0,
        "y0": 0.0,
    },
    "model": {
        "structures": {
            "cluster": {
                "structure": "isobeta",
                "parameters": {
                    "dx": {"value": 1.0, "to_fit": [True, False]},
                    "dy": {"value": -1.0, "to_fit": [True, False]},
                    "dz": {"value": 0.0},
                    "r_1": {"value": 12.0, "to_fit": True, "priors": [1.0, 50.0]},
                    "r_2": {"value": 9.0, "to_fit": True, "priors": [1.0, 50.0]},
                    "r_3": {"value": 10.0},
                    "theta": {"value": 0.3},
                    "beta": {"value": 0.7, "to_fit": [False, True]},
                    "amp": {"value": 2.0, "to_fit": True},
                },
            },
            "ps": {
                "structure": "gaussian",
                "parameters": {
                    "dx": {"value": 5.0},
                    "dy": {"value": 4.0},
                    "sigma": {"value": 4.0},
                    "amp": {"value": 0.5, "to_fit": True},
                },
            },
        }
    },
}


def test_model_save_load(tmp_path: Path):
    """A saved model loads with its parameters, errors, priors, rounds, fit results and model map."""
    model = Model.from_cfg(MODEL_CFG)
    n = len(model.pars)
    rng = np.random.default_rng(0)
    model = model.update(
        model.pars * 1.1,
        jnp.asarray(rng.uniform(0.1, 1.0, n)),
        jnp.eye(n) * 0.5,
        jnp.asarray(123.0),
    )
    model.cur_round = 1
    path = str(tmp_path / "model.dill")
    model.save(path)
    loaded = Model.load(path)

    # The parameter bookkeeping and the fit results
    assert loaded.name == model.name
    assert loaded.par_names == model.par_names
    np.testing.assert_array_equal(loaded.pars, model.pars)
    np.testing.assert_array_equal(loaded.errs, model.errs)
    for a, b in zip(loaded.priors, model.priors, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(loaded.cov, model.cov)
    assert float(loaded.chisq) == 123.0

    # The rounds: the current one and what is free in each
    assert loaded.cur_round == 1
    for r in range(2):
        loaded.cur_round = model.cur_round = r
        assert loaded.to_fit == model.to_fit

    # The model it evaluates
    np.testing.assert_array_equal(loaded.model, model.model)


def test_check_compatibility(tmp_path: Path, capsys: pytest.CaptureFixture):
    """
    A checkpointed model is compatible only with the same structures, parameters in the same
    order and grid; each mismatch is refused with its reason.
    """
    model = Model.from_cfg(MODEL_CFG)

    # The same config, and a saved and reloaded fit of it, are compatible
    assert model.check_compatibility(Model.from_cfg(MODEL_CFG))
    fitted = Model.from_cfg(MODEL_CFG)
    fitted = fitted.update(fitted.pars * 1.1, fitted.errs, fitted.cov, fitted.chisq)
    fitted.save(str(tmp_path / "model.dill"))
    assert model.check_compatibility(Model.load(str(tmp_path / "model.dill")))

    # A structure left out is not
    cfg = deepcopy(MODEL_CFG)
    del cfg["model"]["structures"]["ps"]
    capsys.readouterr()
    assert not model.check_compatibility(Model.from_cfg(cfg))
    assert "structure mismatch" in capsys.readouterr().out

    # A structure with another number of parameters, from a checkpoint made by another version
    # of it, is not (the config can't give a structure the wrong number of parameters)
    other_version = Model.from_cfg(MODEL_CFG)
    other_version.structures[1].parameters = other_version.structures[1].parameters[:3]
    assert not model.check_compatibility(other_version)
    assert "Parameter count mismatch" in capsys.readouterr().out

    # The same parameters in another order are not: the values would go to the wrong ones
    cfg = deepcopy(MODEL_CFG)
    pars = cfg["model"]["structures"]["ps"]["parameters"]
    cfg["model"]["structures"]["ps"]["parameters"] = {
        "dy": pars["dy"],
        "dx": pars["dx"],
        "sigma": pars["sigma"],
        "amp": pars["amp"],
    }
    assert not model.check_compatibility(Model.from_cfg(cfg))
    assert "Parameter ordering mismatch" in capsys.readouterr().out

    # A grid of another size is not
    cfg = deepcopy(MODEL_CFG)
    cfg["coords"]["r_map"] = 40.0
    assert not model.check_compatibility(Model.from_cfg(cfg))
    assert "shape mismatch" in capsys.readouterr().out

    # Another line of sight step is not, even with as many points along the line of sight
    # (2 int(30 / 1.95) = 30, as with the default dz = dr = 2)
    cfg = deepcopy(MODEL_CFG)
    cfg["coords"]["dz"] = 1.95
    assert not model.check_compatibility(Model.from_cfg(cfg))
    assert "dz value mismatch" in capsys.readouterr().out

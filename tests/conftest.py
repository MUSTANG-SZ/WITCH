"""Shared fixtures for the WITCH tests."""

import jax.numpy as jnp
import jitkasi.noise as jn
import numpy as np
import pytest
from jitkasi.group import Group
from jitkasi.tod import TOD, TODVec
from mpi4py import MPI

from witch.containers import MetaModel
from witch.dataset import DataSetData
from witch.objective import chisq_objective
from witch.utils import NullComm, rad_to_arcsec


def correlated_noise(rng, ndet, nsamp):
    """Common mode and per detector random walks plus white noise."""
    common = np.cumsum(rng.standard_normal(nsamp))
    drift = np.cumsum(rng.standard_normal((ndet, nsamp)), axis=-1) * 0.1
    gains = 1 + 0.1 * rng.standard_normal((ndet, 1))
    return gains * common + drift + 0.05 * rng.standard_normal((ndet, nsamp))


def _tod_metamodel(ntod=2, comm=None, n_rounds=1, r_map=60.0):
    """
    Small gaussian model and TODs with correlated noise, of odd and even lengths,
    with `jitkasi.noise.NoiseSmoothedSVD` noise and `chisq_objective`.
    The same parameters are free in each of the `n_rounds` rounds.
    """
    rng = np.random.default_rng(3)
    cfg = {
        "n_rounds": n_rounds,
        "coords": {"r_map": r_map, "dr": 2.0, "dz": 2.0, "x0": 0.0, "y0": 0.0},
        "model": {
            "structures": {
                "ps": {
                    "structure": "gaussian",
                    "parameters": {
                        "dx": {"value": 3.0, "to_fit": True},
                        "dy": {"value": -2.0},
                        "sigma": {"value": 8.0, "to_fit": True},
                        "amp": {"value": 1.0, "to_fit": True},
                    },
                }
            }
        },
    }
    tods = []
    for i in range(ntod):
        ndet, nsamp = 10, 301 - i
        t = np.linspace(0, 6 * np.pi, nsamp)
        offs = rng.uniform(-20, 20, (ndet, 2))
        x = (40 * np.sin(t)[None, :] + offs[:, :1]) / rad_to_arcsec
        y = (40 * np.sin(1.3 * t)[None, :] + offs[:, 1:]) / rad_to_arcsec
        dat = correlated_noise(rng, ndet, nsamp)
        tod = TOD(jnp.asarray(dat), jnp.asarray(x), jnp.asarray(y))
        group = Group([tod])
        group.compute_noise(jn.NoiseSmoothedSVD, None, fwhm=10.0)
        tods.append(group)
    dataset = DataSetData(
        "test",
        "tod",
        chisq_objective,
        TODVec(tods, MPI.COMM_WORLD),
        (),
        jn.NoiseSmoothedSVD,
        (),
        {"fwhm": 10.0},
    )
    return MetaModel.from_config(NullComm() if comm is None else comm, cfg, (dataset,))


@pytest.fixture
def tod_metamodel():
    """
    Factory for a small real `MetaModel` on synthetic TODs with correlated noise,
    call as `tod_metamodel(ntod=2, comm=None, n_rounds=1, r_map=60.0)`.
    """
    return _tod_metamodel

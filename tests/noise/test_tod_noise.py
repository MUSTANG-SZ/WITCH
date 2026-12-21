"""
Tests for the square-root form of `chisq_objective`: TODs whose noise model has a square root `L`
(`N = LᵀL`) carry `L d` as `jitkasi.tod.TOD.ldata`, and the chi-squared, gradient and curvature
computed from it must match the full noise filter.
The noise models here are strongly correlated across detectors and in time.
The square root itself is tested in jitkasi.
"""

import numpy as np

from witch.fitting import _tod_chunked_objective
from witch.objective import chisq_objective


def _drop_ldata(metamodel):
    """Remove `ldata` from every TOD in place, so `chisq_objective` uses the full filter."""
    for dataset in metamodel.datasets:
        for tod in dataset.datavec:
            tod.ldata = None


def _assert_objectives_match(full, sqrt):
    """Assert that the chi-squared, gradient and curvature of `sqrt` are those of `full`."""
    chisq, grad, curve = full
    np.testing.assert_allclose(sqrt[0], chisq, rtol=1e-11)
    np.testing.assert_allclose(sqrt[1], grad, rtol=0, atol=1e-10 * abs(grad).max())
    np.testing.assert_allclose(sqrt[2], curve, rtol=1e-11)


def test_objective_matches_full_filter(tod_metamodel):
    """The chi-squared, gradient and curvature from `L d` equal those of the full filter, in every mode."""
    mm = tod_metamodel()

    # compute_noise stored `L d`, otherwise the comparison below would be full against full
    for tod in mm.datasets[0].datavec:
        assert tod.ldata is not None
        np.testing.assert_allclose(tod.ldata, tod.noise.apply_sqrt(tod.data))

    # LM (everything), MH (loglike only) and HMC (no curvature) modes against the full filter
    sqrt = chisq_objective(mm, 0, True, True, True)
    sqrt_mh = chisq_objective(mm, 0, True, False, False)[0]
    sqrt_hmc = chisq_objective(mm, 0, False, True, False)[1]
    _drop_ldata(mm)
    full = chisq_objective(mm, 0, True, True, True)
    _assert_objectives_match(full, sqrt)
    np.testing.assert_allclose(sqrt_mh, full[0], rtol=1e-11)
    np.testing.assert_allclose(
        sqrt_hmc, full[1], rtol=0, atol=1e-10 * abs(full[1]).max()
    )


def test_chunked_objective_uses_each_tods_ldata(tod_metamodel):
    """The chunked LM path splits datasets into one TOD each, and `L d` follows its TOD."""
    mm = tod_metamodel(ntod=3)
    sqrt = _tod_chunked_objective(mm)
    _drop_ldata(mm)
    _assert_objectives_match(_tod_chunked_objective(mm), sqrt)

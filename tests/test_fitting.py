from types import SimpleNamespace

import jax.numpy as jnp
import jitkasi.noise as jn
import numpy as np
import pytest
from jax.tree_util import register_pytree_node_class
from jitkasi.group import Group
from jitkasi.tod import TOD, TODVec
from mpi4py import MPI

from witch import core, fitter, fitting
from witch.containers import MetaModel
from witch.dataset import DataSetData
from witch.fitting import (
    _run_lmfit_tod_chunks,
    _tod_chunked_objective,
    run_lmfit,
)
from witch.utils import NullComm


class _DataVec:
    """
    Stand-in for a `TODVec`: `tods` holds groups (here lists of one value each),
    iterating gives the groups and `iter_data` the values in them.
    """

    def __init__(self, tods):
        self.tods = [t if isinstance(t, list) else [t] for t in tods]

    def __iter__(self):
        return iter(self.tods)

    def iter_data(self):
        return (tod for group in self.tods for tod in group)

    def copy(self):
        return _DataVec(self.tods)


class _Dataset:
    mode = "tod"

    def __init__(self, tods):
        self.datavec = _DataVec(tods)

    def objective(self, metamodel, dataset_ind, do_loglike, do_grad, do_curve):
        del dataset_ind, do_loglike, do_grad, do_curve
        tods = list(metamodel.datasets[0].datavec.iter_data())
        assert len(tods) == 1
        value = tods[0]
        return (
            jnp.asarray(value),
            jnp.asarray([value, 2 * value]),
            jnp.asarray([[value, 0], [0, value]]),
        )


class _MetaModel:
    def __init__(self, tods):
        self.parameters = jnp.zeros(1)
        self.errs = jnp.zeros(1)
        self.cov = jnp.zeros((1, 1))
        self.chisq = jnp.asarray(0.0)
        self.priors = (jnp.asarray([-jnp.inf]), jnp.asarray([jnp.inf]))
        self.to_fit = jnp.asarray([True])
        self.datasets = (_Dataset(tods),)
        self.global_comm = NullComm()

    def update(self, pars, errs, cov, chisq):
        self.parameters = pars
        self.errs = errs
        self.cov = cov
        self.chisq = chisq
        return self


class _QuadraticDataset(_Dataset):
    def objective(self, metamodel, dataset_ind, do_loglike, do_grad, do_curve):
        del dataset_ind, do_loglike, do_grad, do_curve
        target = metamodel.datasets[0].datavec.tods[0][0]
        residual = target - metamodel.parameters[0]
        return (
            0.5 * residual**2,
            jnp.asarray([residual]),
            jnp.ones((1, 1)),
        )


def test_tod_chunked_objective_sums_individual_tods():
    metamodel = _MetaModel([1.0, 2.0, 3.0])
    metamodel.parameters = jnp.zeros(2)
    chisq, grad, curve = _tod_chunked_objective(metamodel)

    assert float(chisq) == 6.0
    np.testing.assert_array_equal(grad, [6.0, 12.0])
    np.testing.assert_array_equal(curve, [[6.0, 0.0], [0.0, 6.0]])


def test_chunked_lm_fit_converges_across_multiple_tods():
    metamodel = _MetaModel([1.0, 2.0, 3.0])
    metamodel.datasets = (_QuadraticDataset([1.0, 2.0, 3.0]),)

    fitted, _, delta_chisq, _ = _run_lmfit_tod_chunks(metamodel, 5, 1e-5)

    np.testing.assert_allclose(fitted.parameters, [2.0], atol=1e-6)
    assert np.isfinite(delta_chisq)


def _mean_objective(metamodel, dataset_ind, do_loglike, do_grad, do_curve):
    """Quadratic objective that pulls the one parameter to the mean TOD value."""
    del do_loglike, do_grad, do_curve
    chisq, grad = 0.0, 0.0
    for tod in metamodel.datasets[dataset_ind].datavec.iter_data():
        residual = tod.data.mean() - metamodel.parameters[0]
        chisq += 0.5 * residual**2
        grad += residual
    return jnp.asarray(chisq), jnp.asarray([grad]), jnp.ones((1, 1))


def _real_metamodel(values):
    """
    A real (jitted code path) `MetaModel` with no models and one TOD per value.
    Each TOD carries a different array in `meta`, like real datasets do.
    """
    tods = [
        TOD(
            jnp.full((2, 3), v),
            jnp.zeros((2, 3)),
            jnp.zeros((2, 3)),
            meta={"calibration": np.array([v, 2 * v])},
        )
        for v in values
    ]
    dataset = DataSetData(
        "test",
        "tod",
        _mean_objective,
        TODVec([Group([tod]) for tod in tods], MPI.COMM_WORLD),
        (),
        None,
        (),
        {},
    )
    return MetaModel(
        NullComm(),
        (),
        (dataset,),
        (),
        (),
        ((),),
        jnp.zeros(1),
        jnp.zeros(1),
        jnp.zeros((1, 1)),
        jnp.asarray(0.0),
    )


def test_chunked_objective_with_array_metadata_in_tods():
    """
    Regression test: jax compares the aux data (TOD.meta) of pytrees when looking up
    compiled functions, which raises for arrays if different TODs share a compiled function.
    Keep this the only test that builds a real `MetaModel` with array metadata: a second
    one built in the same process (distinct but equal TOD objects) trips jax's pytree
    comparison in the same way, independent of the code under test.
    """
    metamodel = _real_metamodel([1.0, 2.0, 3.0])
    assert isinstance(metamodel, MetaModel)

    chisq, grad, curve = _tod_chunked_objective(metamodel)

    np.testing.assert_allclose(chisq, 0.5 * (1 + 4 + 9))
    np.testing.assert_allclose(grad, [6.0])
    np.testing.assert_allclose(curve, [[3.0]])


def test_chunked_objective_shares_model_evaluation(tod_metamodel, monkeypatch):
    """
    The TOD chunks share one evaluation of each model and its gradient per objective,
    which gives the same objective as evaluating them in every chunk.
    """
    metamodel = tod_metamodel(ntod=3)
    model_grad = core.model_grad
    calls = []

    def counted(*args):
        calls.append(1)
        return model_grad(*args)

    def objective():
        for model in metamodel.models:
            model.__dict__.pop("model", None)
            model.__dict__.pop("model_grad", None)
        calls.clear()
        out = _tod_chunked_objective(metamodel)
        return out, len(calls)

    monkeypatch.setattr(core, "model_grad", counted)
    shared, n_shared = objective()
    monkeypatch.setattr(fitting, "_eval_models", lambda metamodel: None)
    per_chunk, n_per_chunk = objective()

    assert (n_shared, n_per_chunk) == (1, 3)
    for s, p in zip(shared, per_chunk):
        np.testing.assert_allclose(s, p, rtol=1e-12)


@register_pytree_node_class
class _Exponential:
    """Metamodel stand-in: an exponential whose amplitude and decay rate are strongly correlated."""

    datasets = ()
    global_comm = NullComm()
    to_fit = np.array([True, True])
    priors = (jnp.full(2, -jnp.inf), jnp.full(2, jnp.inf))

    def __init__(self, parameters, errs, cov, chisq):
        self.update(parameters, errs, cov, chisq)

    def update(self, pars, errs, cov, chisq):
        self.parameters, self.errs, self.cov, self.chisq = pars, errs, cov, chisq
        return self

    def tree_flatten(self):
        return (self.parameters, self.errs, self.cov, self.chisq), None

    @classmethod
    def tree_unflatten(cls, _, children):
        return cls(*children)


def _exponential_objective(metamodel, *_):
    """chi2, -1/2 grad(chi2) and the curvature of `amp * exp(-rate * x)` fit to noiseless data."""
    x = jnp.linspace(1.0, 2.0, 20)
    amp, rate = metamodel.parameters
    model = amp * jnp.exp(-rate * x)
    jac = jnp.stack([model / amp, -x * model])
    resid = 3 * jnp.exp(-2 * x) - model
    return jnp.sum(resid**2), jac @ resid, jac @ jac.T


@pytest.mark.parametrize("chunked", [False, True])
def test_errors_are_from_the_undamped_curvature(monkeypatch, chunked):
    """
    The errors are those of the curvature at the best fit, also if the last step was damped.
    That happens from this start: the undamped step overshoots and the damped ones converge. The
    errors of the last step would be 3.4 times too small.
    """
    monkeypatch.setattr(fitting, "joint_objective", _exponential_objective)
    monkeypatch.setattr(fitting, "_tod_chunked_objective", _exponential_objective)
    monkeypatch.setattr(fitting, "_make_tod_objectives", lambda metamodel: None)
    start = _Exponential(
        jnp.array([2.0, 2.4]), jnp.zeros(2), jnp.zeros((2, 2)), jnp.array(0.0)
    )
    run = _run_lmfit_tod_chunks if chunked else run_lmfit
    fitted, _, _, lmd = run(start, 100, 1e-5)
    assert lmd == 0
    np.testing.assert_allclose(fitted.parameters, [3.0, 2.0], rtol=0.05)
    cov = np.linalg.inv(_exponential_objective(fitted)[2])
    np.testing.assert_allclose(fitted.cov, cov, rtol=1e-6)
    np.testing.assert_allclose(fitted.errs, np.sqrt(np.diag(cov)), rtol=1e-6)


def test_white_noise_sim_has_the_noise_of_the_data():
    """With `wnoise` the simulated TODs have the white noise level of each detector's data."""
    rng = np.random.default_rng(0)
    sigma = np.geomspace(0.1, 10, 10)[:, None]
    data = sigma * rng.standard_normal((10, 2000))
    tod = TOD(jnp.asarray(data), jnp.zeros_like(data), jnp.zeros_like(data))
    dataset = SimpleNamespace(
        name="test",
        datavec=TODVec([Group([tod])], MPI.COMM_WORLD),
        info={},
        noise_class=jn.NoiseSmoothedSVD,
        noise_args=(),
        noise_kwargs={"fwhm": 10.0},
    )
    metamodel = SimpleNamespace(
        get_dataset_ind=lambda name: 0,
        model_proj=lambda ind, i: jnp.zeros_like(data),
    )

    todvec = fitter.process_tods({"sim": True, "wnoise": True}, dataset, metamodel)

    sim = np.asarray(next(todvec.iter_data()).data)
    assert not np.allclose(sim, data)
    np.testing.assert_allclose(np.std(sim / sigma), 1, rtol=0.05)

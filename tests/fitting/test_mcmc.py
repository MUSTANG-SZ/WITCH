"""The MCMC samplers: Metropolis-Hastings (proposals, likelihood, chain runners) and the HMC kernel."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mpi4py import MPI

from witch import metropolis_hastings as mh
from witch.fitting import hmc


class _Dataset:
    """Dataset stand-in whose objective is the sum of the squared parameters."""

    def objective(self, metamodel, dataset_ind, **kwargs):
        chisq = jnp.sum(metamodel.parameters**2)
        return chisq, jnp.zeros(1), jnp.zeros((1, 1))


class _MetaModel:
    """MetaModel stand-in with unit errors, priors of +-10, every parameter free and one `_Dataset`."""

    def __init__(self, parameters):
        self.parameters = jnp.asarray(parameters)
        self.errs = jnp.ones_like(self.parameters)
        self.priors = (
            jnp.full_like(self.parameters, -10),
            jnp.full_like(self.parameters, 10),
        )
        self.cov = jnp.zeros((len(parameters), len(parameters)))
        self.chisq = jnp.array(0.0)
        self.to_fit = jnp.ones_like(self.parameters, dtype=bool)
        self.datasets = [_Dataset()]

    def update(self, pars, errs, cov, chisq):
        self.parameters = pars
        self.errs = errs
        self.cov = cov
        self.chisq = chisq
        return self


def _with_errs(metamodel, frac=0.01):
    """`metamodel` with errors of `frac` of each free parameter and the matching diagonal covariance."""
    pars = metamodel.parameters
    errs = frac * jnp.abs(pars) * metamodel.to_fit
    return metamodel.update(pars, errs, jnp.diag(errs**2), metamodel.chisq)


def test_loglike_is_minus_half_chisq(monkeypatch):
    """
    Both likelihoods are -chi^2 / 2: a factor of 2 would only change the posterior widths,
    which the e2e tests don't check.
    """
    metamodel = _MetaModel([3.0])

    # Single dataset: chi^2 = 3^2
    loglike = mh.calc_like_dataset.__wrapped__(metamodel, jnp.array([3.0]))
    assert float(loglike) == -4.5

    # Joint: chi^2 = 9 from joint_objective
    monkeypatch.setattr(
        mh,
        "joint_objective",
        lambda **kwargs: (jnp.array(9.0), jnp.zeros(1), jnp.zeros((1, 1))),
    )
    loglike = mh.calc_like_joint.__wrapped__(metamodel, jnp.array([3.0]))
    assert float(loglike) == -4.5


def test_uniform_proposal_widths():
    """The uniform proposal is centred on the current state, and its width doesn't collapse with the error."""
    key = jnp.array([0, 1], dtype=jnp.uint32)
    draw = mh.draw_samp.__wrapped__

    # Within one error of the current state, and moving with it
    first = draw(_MetaModel([0.0]), key, prior_type="uniform")
    second = draw(_MetaModel([3.0]), key, prior_type="uniform")
    assert abs(float(first[0])) <= 1.0
    assert float(second[0] - first[0]) == 3.0

    # A tiny fit error still gives a step of at least 1e-6
    metamodel = _MetaModel([0.0])
    metamodel.errs = jnp.array([1e-12])
    proposal = draw(metamodel, key, prior_type="uniform")
    assert 1e-6 < abs(float(proposal[0])) <= 0.2

    # With no error and no prior bounds the step scales with the parameter's magnitude
    metamodel = _MetaModel([1.5e15, 0.005])
    metamodel.errs = jnp.array([0.0, 0.0])
    metamodel.priors = (
        jnp.array([-jnp.inf, -jnp.inf]),
        jnp.array([jnp.inf, jnp.inf]),
    )
    proposal = draw(metamodel, key, bound=4, prior_type="uniform")
    relative_steps = np.abs(
        np.asarray((proposal - metamodel.parameters) / metamodel.parameters)
    )
    assert np.all(relative_steps > 1e-3)
    assert np.all(relative_steps <= 0.25)


def test_cov_proposal():
    """The covariance proposal is correlated and leaves fixed parameters alone, and falls back without a covariance."""
    # Correlation 0.9 between the two free parameters, the third is fixed
    metamodel = _MetaModel([0.0, 0.0, 5.0])
    metamodel.cov = jnp.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 1.0]])
    metamodel.to_fit = jnp.array([True, True, False])
    draw = jax.jit(
        lambda key: mh.draw_samp.__wrapped__(
            metamodel, key, proposal="cov", prior_type="normal"
        )
    )
    steps = np.array([np.asarray(draw(jax.random.key(i))) for i in range(300)])
    assert np.all(steps[:, 2] == 5.0)
    assert np.corrcoef(steps[:, 0], steps[:, 1])[0, 1] > 0.8

    # An all-zero covariance still gives a finite step that moves
    metamodel = _MetaModel([0.0, 1.0])
    new = mh.draw_samp.__wrapped__(
        metamodel, jax.random.key(0), proposal="cov", prior_type="normal"
    )
    assert np.all(np.isfinite(np.asarray(new)))
    assert not np.allclose(np.asarray(new), [0.0, 1.0])


def test_chain_samples_target_distribution(monkeypatch):
    """A chain on a unit gaussian likelihood has its mean and standard deviation."""
    metamodel = _MetaModel([0.0])
    draw_samp = mh.draw_samp.__wrapped__
    monkeypatch.setattr(mh, "draw_samp", lambda **kwargs: draw_samp(**kwargs))
    monkeypatch.setattr(mh, "tqdm", lambda values, **kwargs: values)

    samples, _ = mh.metropolis_hastings(
        metamodel,
        num_samples=4000,
        seed=3,
        calc_like_func=lambda pars, **kwargs: -0.5 * jnp.sum(pars**2),
    )

    assert abs(np.mean(samples[500:])) < 0.2
    assert abs(np.std(samples[500:]) - 1.0) < 0.2


@pytest.mark.parametrize("joint", [False, True])
def test_scanned_chain_matches_step_loop(tod_metamodel, joint):
    """
    A real MetaModel runs in compiled blocks of steps; wrapping the likelihood in a lambda
    forces the step by step loop. Both give the same chain.
    """
    metamodel = _with_errs(tod_metamodel(ntod=2, comm=MPI.COMM_WORLD))
    like = mh.calc_like_joint if joint else mh.calc_like_dataset
    nsteps = mh.MH_BLOCK + 6  # A full block and a partial one
    kwargs = {"seed": 4, "progress": False, "proposal": "diag"}
    scanned, scanned_acc = mh.metropolis_hastings(
        metamodel, nsteps, calc_like_func=like, **kwargs
    )
    looped, looped_acc = mh.metropolis_hastings(
        metamodel, nsteps, calc_like_func=lambda **kw: like(**kw), **kwargs
    )
    assert scanned.shape == (nsteps, len(metamodel.parameters))
    assert 0 < scanned_acc < 1
    assert scanned_acc == looped_acc
    np.testing.assert_allclose(scanned, looped, rtol=1e-12)


def test_scanned_chain_compiles_once(tod_metamodel):
    """Three blocks of steps reuse one compiled block."""
    metamodel = _with_errs(tod_metamodel(ntod=1))
    mh._mh_block.clear_cache()
    mh.metropolis_hastings(
        metamodel, 3 * mh.MH_BLOCK, calc_like_func=mh.calc_like_dataset, progress=False
    )
    assert mh._mh_block._cache_size() == 1


@pytest.mark.parametrize("proposal", ["diag", "cov"])
def test_vectorized_chains_match_serial(tod_metamodel, proposal):
    """Vectorized chains are the serial ones, and independent of each other."""
    metamodel = _with_errs(tod_metamodel(ntod=2, comm=MPI.COMM_WORLD))
    args = (metamodel, mh.MH_BLOCK + 6, 3)
    kwargs = {"seed": 7, "progress": False, "proposal": proposal}

    # Chain by chain the same samples and acceptance
    serial = mh.run_chains_serial(*args, **kwargs)
    vectorized = mh.run_chains_vectorized(*args, **kwargs)
    for (s_samples, s_acc), (v_samples, v_acc) in zip(serial, vectorized):
        assert v_samples.shape == s_samples.shape
        assert v_acc == s_acc
        np.testing.assert_allclose(v_samples, s_samples, rtol=1e-12)

    # The chains are independent, not copies of one chain
    assert not np.allclose(vectorized[0][0], vectorized[1][0])

    # An unknown chain mode is refused
    with pytest.raises(ValueError):
        mh.run_mh(_MetaModel([0.0]), 10, 2, chain_mode="threads")


def _gauss(sigma):
    """Log prob and gradient of a zero mean gaussian with stds `sigma`."""

    @jax.jit
    def log_prob_and_grad(pars):
        return -0.5 * jnp.sum((pars / sigma) ** 2), -pars / sigma**2

    return log_prob_and_grad


def test_hmc_samples_target_distribution():
    """The HMC kernel samples a gaussian target, and a new target of the same shape gets its own sampler."""
    kwargs = {"num_leaps": 10, "step_size": jnp.array(0.3), "comm": MPI.COMM_WORLD}

    # Mean and standard deviations of a gaussian with stds (1, 3)
    sigma = jnp.array([1.0, 3.0])
    chain, accept = hmc(
        jnp.zeros(2), _gauss(sigma), num_steps=4000, key=jax.random.PRNGKey(1), **kwargs
    )
    chain = np.asarray(chain)[500:]
    assert 0.3 < float(accept.mean()) <= 1.0
    np.testing.assert_allclose(chain.mean(axis=0), 0.0, atol=0.4)
    np.testing.assert_allclose(chain.std(axis=0), np.asarray(sigma), rtol=0.25)

    # Swapping the stds is a new likelihood function of the same shape: a sampler compiled for
    # the first one would keep the first parameter the narrower one
    swapped, _ = hmc(
        jnp.zeros(2),
        _gauss(jnp.array([3.0, 1.0])),
        num_steps=1000,
        key=jax.random.PRNGKey(2),
        **kwargs,
    )
    std = np.asarray(swapped)[200:].std(axis=0)
    assert std[0] > 1.5 * std[1]

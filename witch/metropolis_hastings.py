"""Metropolis-Hastings sampling utilities for WITCH models.

This module provides likelihood evaluators, proposal generation, and two
chain-running modes. The joint likelihood uses MPI collectives and must run
chains serially, while the single-dataset likelihood can run independent
chains concurrently in threads.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import partial

import jax
import jax.numpy as jnp
import mpi4jax
import numpy as np
from mpi4py import MPI
from tqdm import tqdm

from .containers import MetaModel
from .objective import joint_objective, local_objective


def _updated_metamodel(metamodel: MetaModel, pars: np.ndarray):
    """
    Simple helper function which updates a metamodel with new pars.

    Parameters
    ----------
    metamodel : witch.containers.MetaModel
        Metamodel to update
    pars : np.ndarray
        Numpy array containing parameters to update metamodel with.

    Returns
    -------
    copy(metamodel) : witch.containers.MetaModel
        Copy of metamodel with updated parameters.
    """
    cur_pars = copy(metamodel.parameters).at[:].set(pars)
    return copy(metamodel).update(
        pars=cur_pars, errs=metamodel.errs, cov=metamodel.cov, chisq=metamodel.chisq
    )


@jax.jit
def calc_like_joint(metamodel: MetaModel, pars: np.ndarray, dataset_ind: int = 0):
    """
    Calculate the joint likelihood for the metamodel to the parameters pars.
    Note the dummy variable since this function needs to have the same
    signature as calc_like_dataset.

    Parameters
    ----------
    metamodel : witch.containers.MetaModel
        Metamodel to compute likelihood for.
    pars : np.ndarray
        Numpy array containing parameters to update metamodel with.
    dataset_ind : int
        Dummy variable.

    Returns
    -------
    loglike : the log likelihood of the data to the parameters.
    """
    del dataset_ind
    cur_meta = _updated_metamodel(metamodel, pars)
    chisq, _, _ = joint_objective(
        metamodel=cur_meta,
        do_loglike=True,
        do_grad=False,
        do_curve=False,
    )
    return -0.5 * chisq


@partial(jax.jit, static_argnames=("dataset_ind",))
def calc_like_dataset(metamodel, pars, dataset_ind=0):
    """
    Calculate the joint likelihood for one dataset in the metamodel (i.e. M2, X-ray) to the parameters pars.
    Note the dummy variable since this function needs to have the same
    signature as calc_like_dataset.

    Parameters
    ----------
    metamodel : witch.containers.MetaModel
        Metamodel to compute likelihood for.
    pars : np.ndarray
        Numpy array containing parameters to update metamodel with.
    dataset_ind : int
        Which dataset to compute the log like for.

    Returns
    -------
    loglike : the log likelihood of the data to the parameters.
    """
    cur_meta = _updated_metamodel(metamodel, pars)
    chisq, _, _ = cur_meta.datasets[dataset_ind].objective(
        cur_meta,
        dataset_ind,
        do_loglike=True,
        do_grad=False,
        do_curve=False,
    )

    return -0.5 * chisq


@jax.jit
def calc_like_joint_batched(metamodel: MetaModel, pars: jax.Array):
    """
    Joint log likelihood of several parameter vectors at once, for chains run in lockstep.
    The likelihood on this MPI task is vmapped over the rows of ``pars`` and then summed
    over tasks with a single allreduce.

    Parameters
    ----------
    metamodel : witch.containers.MetaModel
        Metamodel to compute likelihoods for.
    pars : jax.Array
        Parameter vectors, ``(nchain, npar)``.

    Returns
    -------
    loglike : jax.Array
        The log likelihood of each parameter vector, ``(nchain,)``.
    """

    def local(p):
        chisq, _, _ = local_objective(
            _updated_metamodel(metamodel, p), True, False, False
        )
        return -0.5 * chisq

    loglike = jax.vmap(local)(pars)
    return mpi4jax.allreduce(loglike, MPI.SUM, comm=metamodel.global_comm)


@jax.jit
def _cov_proposal_factor(cov, mask):
    """Compute a reusable Cholesky factor, or flag an unusable covariance."""
    cov = jnp.asarray(cov)
    mask = jnp.asarray(mask, dtype=bool)
    sub = jnp.where(mask[:, None] & mask[None, :], cov, 0.0)
    diag = jnp.diag(sub)
    sub = sub + jnp.diag(jnp.where(mask, 1e-10 * diag, 1.0))
    # Test definiteness before Cholesky: debug_nans raises if Cholesky
    # is attempted on a singular or indefinite covariance.
    finite = jnp.all(jnp.isfinite(sub))
    safe_sub = jnp.where(finite, sub, jnp.eye(sub.shape[0], dtype=sub.dtype))
    eigenvalues = jnp.linalg.eigvalsh(safe_sub)
    valid = finite & jnp.all(jnp.where(mask, diag > 0, True)) & jnp.all(eigenvalues > 0)
    factor = jax.lax.cond(
        valid,
        lambda a: jnp.linalg.cholesky(a),
        lambda a: jnp.eye(a.shape[0], dtype=a.dtype),
        safe_sub,
    )
    return factor, valid


def _diagonal_proposal(
    metamodel,
    key,
    bound,
    prior_type,
    err_scale,
    parameter_scale,
    pars,
):
    """Draw the existing diagonal proposal without a nested JIT call."""
    if parameter_scale is None:
        errs_for_scale = jnp.abs(jnp.asarray(metamodel.errs))
        parameter_scale = jnp.where(
            pars != 0,
            jnp.abs(pars),
            jnp.where(errs_for_scale > 0, errs_for_scale, jnp.ones_like(pars)),
        )
    else:
        parameter_scale = jnp.asarray(parameter_scale)
    normalized_pars = pars / parameter_scale
    if prior_type == "uniform":
        lower = jnp.asarray(metamodel.priors[0]) / parameter_scale
        upper = jnp.asarray(metamodel.priors[1]) / parameter_scale
        errs = jnp.asarray(metamodel.errs) * err_scale / parameter_scale
        fallback = jnp.where(
            jnp.isfinite(lower) & jnp.isfinite(upper),
            (upper - lower) / 10.0,
            jnp.ones_like(normalized_pars) / bound,
        )
        valid_errs = jnp.isfinite(errs) & (errs > 0)
        step_width = jnp.where(
            valid_errs,
            jnp.clip(errs, fallback * 0.1, fallback),
            fallback,
        )
        normalized_new_pars = normalized_pars + step_width * (
            2 * jax.random.uniform(key, shape=pars.shape) - 1
        )
    elif prior_type == "normal":
        # For normal proposals, sample around current pars using metamodel.errs
        # scaled by `err_scale` (passed from the chain runner/CLI).
        errs = jnp.asarray(metamodel.errs) * err_scale / parameter_scale
        normalized_new_pars = normalized_pars + errs * jax.random.normal(
            key, shape=pars.shape
        )
    else:
        raise ValueError(f"Unknown prior type: {prior_type}")

    new_pars = normalized_new_pars * parameter_scale
    return jnp.where(metamodel.to_fit, new_pars, pars)


@partial(jax.jit, static_argnames=("prior_type", "proposal"))
def draw_samp(
    metamodel,
    key,
    bound=2,
    prior_type="uniform",
    err_scale=1.0,
    parameter_scale=None,
    proposal="diag",
    pars=None,
    cov_factor=None,
):
    """
    Draw a masked proposal from a uniform or normal distribution.

    Uniform and normal proposals are centered on the current parameters and
    use ``metamodel.errs`` to set their step widths. Uniform-prior bounds are
    enforced by the acceptance test. Parameters outside ``metamodel.to_fit``
    remain unchanged.

    Parameters
    ----------
    metamodel : witch.containers.MetaModel
        Model containing parameters, priors, errors, and the fit mask.
    key : jax.Array
        JAX PRNG key used for the proposal.
    bound : float, default=2
        Fallback scale for proposal widths when fitted errors or prior bounds
        cannot provide a finite width.
    prior_type : {"uniform", "normal"}, default="uniform"
        Prior and symmetric proposal distribution to use.
    err_scale : float, default=1.0
        Scale factor for proposal widths derived from ``metamodel.errs``.
    parameter_scale : jax.Array, optional
        Fixed scale for normalized coordinates. If omitted, derive it from the
        current parameters and errors.
    proposal : {"diag", "cov"}, default="diag"
        ``diag`` uses independent per-parameter steps. ``cov`` draws a
        correlated gaussian step from ``metamodel.cov`` restricted to the
        fitted parameters and scaled by ``2.38 / sqrt(n_fit) * err_scale``
        (the optimal random-walk scaling). It falls back to ``diag`` with
        the ``prior_type`` diagonal step if the covariance is not positive definite.
    pars : jax.Array, optional
        Parameters to center the proposal on. Defaults to ``metamodel.parameters``.
        Passing the chain state here avoids building an updated metamodel.
    cov_factor : tuple, optional
        Precomputed covariance Cholesky factor and validity flag, reused
        across proposals in the same chain.

    Returns
    -------
    jax.Array
        Proposed full parameter vector.
    """
    pars = jnp.asarray(metamodel.parameters if pars is None else pars)
    if proposal == "cov":
        mask = jnp.asarray(metamodel.to_fit)
        n_fit = jnp.maximum(jnp.sum(mask), 1)
        chol, ok = (
            _cov_proposal_factor(metamodel.cov, mask)
            if cov_factor is None
            else cov_factor
        )

        def correlated(_):
            step = chol @ jax.random.normal(key, shape=pars.shape)
            step = step * 2.38 / jnp.sqrt(n_fit) * err_scale
            return jnp.where(mask, pars + step, pars)

        def diagonal(_):
            return _diagonal_proposal(
                metamodel,
                key,
                bound,
                prior_type,
                err_scale,
                parameter_scale,
                pars,
            )

        return jax.lax.cond(ok, correlated, diagonal, operand=None)
    return _diagonal_proposal(
        metamodel, key, bound, prior_type, err_scale, parameter_scale, pars
    )


@partial(jax.jit, static_argnames=("prior_type",))
def _log_prior(pars, lower, upper, center, errs, prior_type="uniform"):
    """
    Log prior (up to a constant) of a parameter vector.

    Parameters
    ----------
    pars : jax.Array
        Parameters to evaluate the prior at.
    lower, upper : jax.Array
        Uniform prior bounds, used when ``prior_type`` is "uniform".
    center : jax.Array
        Mean of the gaussian prior, used when ``prior_type`` is "normal".
    errs : jax.Array
        Standard deviations (already scaled) of the gaussian prior.
    prior_type : {"uniform", "normal"}, default="uniform"
        Which prior to use.

    Returns
    -------
    log_prior : jax.Array
        Scalar log prior, ``-inf`` outside uniform bounds.
    """
    if prior_type == "normal":
        errs = jnp.where(errs <= 0, jnp.inf, errs)
        return -0.5 * jnp.sum(((pars - center) / errs) ** 2)
    inside = jnp.logical_and(pars >= lower, pars <= upper)
    return jnp.where(jnp.all(inside), 0.0, -jnp.inf)


@jax.jit
def _accept(key, state, logpost, candidate, candidate_logpost):
    """
    Metropolis accept/reject on device, so the chain never syncs with the host.

    Parameters
    ----------
    key : jax.Array
        PRNG key for the uniform draw.
    state, candidate : jax.Array
        Current and proposed parameters.
    logpost, candidate_logpost : jax.Array
        Log posteriors of ``state`` and ``candidate``.

    Returns
    -------
    state : jax.Array
        New chain state.
    logpost : jax.Array
        Log posterior of the new state.
    accept : jax.Array
        Whether the candidate was accepted.
    """
    valid = jnp.isfinite(candidate_logpost) & ~jnp.isneginf(logpost)
    log_alpha = jnp.minimum(0.0, jnp.where(valid, candidate_logpost - logpost, 0.0))
    accept = valid & (jnp.log(jax.random.uniform(key)) < log_alpha)
    return (
        jnp.where(accept, candidate, state),
        jnp.where(accept, candidate_logpost, logpost),
        accept,
    )


MH_BLOCK = 64  # MH steps per compiled block, see `_mh_block`


def _mh_step(
    metamodel,
    carry,
    calc_like_func,
    dataset_ind,
    prior_args,
    prior_type,
    bound,
    err_scale,
    parameter_scale,
    proposal,
    cov_factor=None,
):
    """
    One Metropolis-Hastings step: propose with ``draw_samp``, evaluate, accept or reject.
    Used both eagerly, one step at a time, and traced inside ``_mh_block``.

    Parameters
    ----------
    metamodel : witch.containers.MetaModel
        Model used to evaluate the likelihood.
    carry : tuple[jax.Array, jax.Array, jax.Array]
        ``(key, state, logpost)`` of the chain.
    calc_like_func : callable
        Function returning the log likelihood for a parameter vector.
    dataset_ind : int
        Dataset index passed to ``calc_like_func``.
    prior_args : tuple[jax.Array, ...]
        ``(lower, upper, center, errs)`` for ``_log_prior``.
    prior_type : {"uniform", "normal"}
        Prior and proposal type.
    bound, err_scale, parameter_scale, proposal
        Passed to ``draw_samp``.

    Returns
    -------
    carry : tuple[jax.Array, jax.Array, jax.Array]
        Updated ``(key, state, logpost)``.
    accept : jax.Array
        Whether the candidate was accepted.
    """
    key, state, logpost = carry
    # Propose a candidate state using a symmetric random walk.
    key, sample_key, accept_key = jax.random.split(key, 3)
    candidate = draw_samp(
        metamodel=metamodel,
        key=sample_key,
        bound=bound,
        prior_type=prior_type,
        err_scale=err_scale,
        parameter_scale=parameter_scale,
        proposal=proposal,
        pars=state,
        cov_factor=cov_factor,
    )
    # Compare log posteriors to avoid exponentiating likelihoods.
    candidate_logpost = calc_like_func(
        metamodel=metamodel,
        pars=candidate,
        dataset_ind=dataset_ind,
    ) + _log_prior(candidate, *prior_args, prior_type=prior_type)
    state, logpost, accept = _accept(
        accept_key, state, logpost, candidate, candidate_logpost
    )
    return (key, state, logpost), accept


@partial(
    jax.jit,
    static_argnames=(
        "nsteps",
        "calc_like_func",
        "dataset_ind",
        "prior_type",
        "proposal",
    ),
)
def _mh_block(metamodel, carry, nsteps, **step_args):
    """
    ``nsteps`` Metropolis-Hastings steps as one compiled ``lax.scan``.
    The steps are the same as ``_mh_step``, but the host dispatches once per block
    instead of several times per step. MPI collectives in the likelihood run once per
    step on every rank, as in the step by step loop.

    Parameters
    ----------
    metamodel : witch.containers.MetaModel
        Model used to evaluate the likelihood.
    carry : tuple[jax.Array, jax.Array, jax.Array]
        ``(key, state, logpost)`` of the chain.
    nsteps : int
        Number of steps.
    **step_args
        Passed to ``_mh_step``.

    Returns
    -------
    carry : tuple[jax.Array, jax.Array, jax.Array]
        ``(key, state, logpost)`` after the block.
    (states, accepted) : tuple[jax.Array, jax.Array]
        The chain state and whether the candidate was accepted at each step,
        with shapes ``(nsteps, npar)`` and ``(nsteps,)``.
    """

    def body(carry, _):
        carry, accept = _mh_step(metamodel, carry, **step_args)
        return carry, (carry[1], accept)

    return jax.lax.scan(body, carry, None, length=nsteps)


def _mh_step_batched(
    metamodel,
    carry,
    prior_args,
    prior_type,
    bound,
    err_scale,
    parameter_scale,
    proposal,
    cov_factor=None,
):
    """
    One Metropolis-Hastings step of several chains in lockstep, with the joint likelihood.
    Each chain does what ``_mh_step`` does with its own key, so a chain gives the same
    samples as when it is run on its own.

    Parameters
    ----------
    metamodel : witch.containers.MetaModel
        Model used to evaluate the likelihood.
    carry : tuple[jax.Array, jax.Array, jax.Array]
        ``(keys, states, logposts)`` of the chains, with a leading chain axis.
    prior_args, prior_type, bound, err_scale, parameter_scale, proposal
        See ``_mh_step``.

    Returns
    -------
    carry : tuple[jax.Array, jax.Array, jax.Array]
        Updated ``(keys, states, logposts)``.
    accept : jax.Array
        Whether each chain accepted its candidate.
    """
    keys, states, logposts = carry
    split = jax.vmap(partial(jax.random.split, num=3))(keys)
    keys, sample_keys, accept_keys = split[:, 0], split[:, 1], split[:, 2]

    def propose(key, pars):
        return draw_samp(
            metamodel=metamodel,
            key=key,
            bound=bound,
            prior_type=prior_type,
            err_scale=err_scale,
            parameter_scale=parameter_scale,
            proposal=proposal,
            pars=pars,
            cov_factor=cov_factor,
        )

    candidates = jax.vmap(propose)(sample_keys, states)
    candidate_logposts = calc_like_joint_batched(metamodel, candidates) + jax.vmap(
        partial(_log_prior, prior_type=prior_type), in_axes=(0, None, None, None, None)
    )(candidates, *prior_args)
    states, logposts, accept = jax.vmap(_accept)(
        accept_keys, states, logposts, candidates, candidate_logposts
    )
    return (keys, states, logposts), accept


@partial(jax.jit, static_argnames=("nsteps", "prior_type", "proposal"))
def _mh_block_batched(metamodel, carry, nsteps, **step_args):
    """
    ``nsteps`` steps of chains in lockstep as one compiled ``lax.scan``,
    see ``_mh_block`` and ``_mh_step_batched``.

    Returns
    -------
    carry : tuple[jax.Array, jax.Array, jax.Array]
        ``(keys, states, logposts)`` after the block.
    (states, accepted) : tuple[jax.Array, jax.Array]
        Chain states and accepts at each step, ``(nsteps, nchain, npar)`` and ``(nsteps, nchain)``.
    """

    def body(carry, _):
        carry, accept = _mh_step_batched(metamodel, carry, **step_args)
        return carry, (carry[1], accept)

    return jax.lax.scan(body, carry, None, length=nsteps)


def _chain_setup(metamodel, prior_err_scale):
    """
    Starting state, proposal scale and prior arguments shared by every chain.

    Returns
    -------
    current_state : jax.Array
        The starting parameters, ``metamodel.parameters``.
    parameter_scale : jax.Array
        Scale of each parameter for ``draw_samp``.
    prior_args : tuple[jax.Array, ...]
        ``(lower, upper, center, errs)`` for ``_log_prior``.
    """
    current_state = jnp.asarray(metamodel.parameters)
    initial_errs = jnp.abs(jnp.asarray(metamodel.errs))
    parameter_scale = jnp.where(
        current_state != 0,
        jnp.abs(current_state),
        jnp.where(initial_errs > 0, initial_errs, jnp.ones_like(current_state)),
    )
    prior_args = (
        jnp.asarray(metamodel.priors[0]),
        jnp.asarray(metamodel.priors[1]),
        current_state,
        jnp.asarray(metamodel.errs) * prior_err_scale,
    )
    return current_state, parameter_scale, prior_args


def metropolis_hastings(
    metamodel,
    num_samples,
    bound=2,
    seed=0,
    chain_id=0,
    calc_like_func=calc_like_dataset,
    dataset_ind=0,
    prior_type="uniform",
    prior_err_scale=1.0,
    progress=True,
    proposal="diag",
):
    """
    Run one Metropolis-Hastings chain using log-likelihoods.

    The likelihood function must return a log likelihood. Proposals are
    symmetric random walks, so their forward and reverse proposal terms cancel
    in the acceptance ratio. The selected prior is included separately.

    Parameters
    ----------
    metamodel : witch.containers.MetaModel
        Model used to evaluate the likelihood.
    num_samples : int
        Number of samples to store.
    bound : float, default=2
        Scale factor for unbounded uniform proposal limits.
    seed : int, default=0
        Seed for this chain's random number generators.
    chain_id : int, default=0
        Identifier displayed by the progress bar.
    calc_like_func : callable, default=calc_like_dataset
        Function returning the log likelihood for a parameter vector.
    dataset_ind : int, default=0
        Dataset index passed to ``calc_like_func``.
    prior_type : {"uniform", "normal"}, default="uniform"
        Prior and symmetric proposal distribution.
    prior_err_scale : float, default=1.0
        Multiplier on ``metamodel.errs`` for proposal width and normal prior.
    progress : bool, default=True
        Whether to show a progress bar.
    proposal : {"diag", "cov"}, default="diag"
        Proposal type, see ``draw_samp``.

    Returns
    -------
    samples : numpy.ndarray
        Samples with shape ``(num_samples, num_parameters)``.
    acceptance_rate : float
        Fraction of proposals accepted.
    """
    current_state, parameter_scale, prior_args = _chain_setup(
        metamodel, prior_err_scale
    )
    key = jax.random.key(seed)
    cov_factor = (
        _cov_proposal_factor(metamodel.cov, metamodel.to_fit)
        if proposal == "cov"
        else None
    )
    step_args = dict(
        calc_like_func=calc_like_func,
        dataset_ind=dataset_ind,
        prior_args=prior_args,
        prior_type=prior_type,
        bound=bound,
        err_scale=prior_err_scale,
        parameter_scale=parameter_scale,
        proposal=proposal,
        cov_factor=cov_factor,
    )

    # Compute current log-posterior (log likelihood + log prior)
    p_current = calc_like_func(
        metamodel=metamodel,
        pars=current_state,
        dataset_ind=dataset_ind,
    ) + _log_prior(current_state, *prior_args, prior_type=prior_type)
    carry = (key, current_state, p_current)
    desc = f"Chain {chain_id + 1}"

    if isinstance(metamodel, MetaModel) and calc_like_func in (
        calc_like_joint,
        calc_like_dataset,
    ):
        # Run blocks of steps as one compiled scan, the host only dispatches once per block.
        # Block outputs are committed to a device, commit the initial carry as well so
        # that every block reuses the same compiled executable.
        carry = jax.device_put(carry, next(iter(current_state.devices())))
        states = []
        accepted = []
        with tqdm(
            total=num_samples, desc=desc, unit="step", disable=not progress
        ) as pbar:
            done = 0
            while done < num_samples:
                nsteps = min(MH_BLOCK, num_samples - done)
                carry, (block_states, block_accepted) = _mh_block(
                    metamodel, carry, nsteps=nsteps, **step_args
                )
                states.append(block_states)
                accepted.append(block_accepted)
                done += nsteps
                if progress:
                    carry[2].block_until_ready()
                pbar.update(nsteps)
        samples = np.asarray(jnp.concatenate(states))
        accepted_count = int(jnp.sum(jnp.concatenate(accepted)))
        return samples, accepted_count / num_samples

    states = []
    accepted = []
    for i in tqdm(
        range(num_samples),
        desc=desc,
        unit="step",
        disable=not progress,
    ):
        carry, accept = _mh_step(metamodel, carry, **step_args)
        states.append(carry[1])
        accepted.append(accept)
        # Dispatch is async, sync now and then so the progress bar is honest
        if i % MH_BLOCK == MH_BLOCK - 1:
            carry[2].block_until_ready()

    samples = np.asarray(jnp.stack(states))
    accepted_count = int(jnp.sum(jnp.stack(accepted)))
    acceptance_rate = accepted_count / num_samples
    return samples, acceptance_rate


def run_chains_serial(
    metamodel,
    num_samples,
    num_chains,
    bound=2,
    seed=0,
    prior_type="uniform",
    prior_err_scale=1.0,
    progress=True,
    proposal="diag",
):
    """
    Run multiple chains serially with the MPI-aware joint likelihood.

    This mode is required for ``joint_objective`` because its MPI collectives
    must be called in the same order by all ranks.
    """
    jax.block_until_ready(calc_like_joint(metamodel, metamodel.parameters))
    jax.block_until_ready(
        draw_samp(
            metamodel,
            jax.random.key(seed),
            bound,
            prior_type,
            prior_err_scale,
            proposal=proposal,
        )
    )

    chains = []
    for chain_id in range(num_chains):
        chains.append(
            metropolis_hastings(
                metamodel,
                num_samples,
                bound,
                seed + chain_id,
                chain_id,
                calc_like_joint,
                0,
                prior_type,
                prior_err_scale,
                progress,
                proposal,
            )
        )
    return chains


def run_chains_parallel(
    metamodel,
    num_samples,
    num_chains,
    bound=2,
    seed=0,
    dataset_ind=0,
    prior_type="uniform",
    prior_err_scale=1.0,
    proposal="diag",
):
    """
    Run independent chains concurrently for one dataset.

    This mode uses threads and ``dataset[dataset_ind].objective``. It avoids
    interleaving MPI collectives and is intended for independent local
    dataset likelihood evaluations.
    """
    # Compile shared JAX kernels before concurrent execution.
    jax.block_until_ready(
        calc_like_dataset(metamodel, metamodel.parameters, dataset_ind)
    )
    jax.block_until_ready(
        draw_samp(
            metamodel,
            jax.random.key(seed),
            bound,
            prior_type,
            prior_err_scale,
            proposal=proposal,
        )
    )

    with ThreadPoolExecutor(max_workers=num_chains) as executor:
        futures = [
            executor.submit(
                metropolis_hastings,
                metamodel,
                num_samples,
                bound,
                seed + chain_id,
                chain_id,
                calc_like_dataset,
                dataset_ind,
                prior_type,
                prior_err_scale,
                False,
                proposal,
            )
            for chain_id in range(num_chains)
        ]
        chains = [future.result() for future in futures]

    return chains


def run_chains_vectorized(
    metamodel,
    num_samples,
    num_chains,
    bound=2,
    seed=0,
    prior_type="uniform",
    prior_err_scale=1.0,
    progress=True,
    proposal="diag",
):
    """
    Run multiple chains in lockstep with the MPI-aware joint likelihood.

    All chains take a step together: the likelihood is vmapped over the chains and
    summed over MPI tasks with one collective per step, so the ranks stay in step as in
    ``run_chains_serial``. Chain ``i`` uses seed ``seed + i`` like there, and gives the
    same samples up to rounding. On a GPU the batched likelihood uses the device better
    than one chain at a time.
    See ``run_chains_serial`` for the parameters.

    Returns
    -------
    chains : list[tuple[numpy.ndarray, float]]
        ``(samples, acceptance_rate)`` of each chain, samples are ``(num_samples, npar)``.
    """
    current_state, parameter_scale, prior_args = _chain_setup(
        metamodel, prior_err_scale
    )
    cov_factor = (
        _cov_proposal_factor(metamodel.cov, metamodel.to_fit)
        if proposal == "cov"
        else None
    )
    step_args = dict(
        prior_args=prior_args,
        prior_type=prior_type,
        bound=bound,
        err_scale=prior_err_scale,
        parameter_scale=parameter_scale,
        proposal=proposal,
        cov_factor=cov_factor,
    )
    states = jnp.tile(current_state, (num_chains, 1))
    keys = jax.vmap(jax.random.key)(seed + jnp.arange(num_chains))
    logposts = calc_like_joint_batched(metamodel, states) + jax.vmap(
        partial(_log_prior, prior_type=prior_type), in_axes=(0, None, None, None, None)
    )(states, *prior_args)
    # Commit the carry like the block outputs so every block reuses one executable
    carry = jax.device_put(
        (keys, states, logposts), next(iter(current_state.devices()))
    )

    block_states = []
    block_accepted = []
    with tqdm(
        total=num_samples,
        desc=f"{num_chains} chains",
        unit="step",
        disable=not progress,
    ) as pbar:
        done = 0
        while done < num_samples:
            nsteps = min(MH_BLOCK, num_samples - done)
            carry, (states, accepted) = _mh_block_batched(
                metamodel, carry, nsteps=nsteps, **step_args
            )
            block_states.append(states)
            block_accepted.append(accepted)
            done += nsteps
            if progress:
                carry[2].block_until_ready()
            pbar.update(nsteps)
    samples = np.asarray(jnp.concatenate(block_states))
    accepted = np.asarray(jnp.concatenate(block_accepted))
    return [(samples[:, i], float(accepted[:, i].mean())) for i in range(num_chains)]


def run_mh(
    metamodel,
    num_samples=10000,
    num_chains=4,
    burn_in=0.1,
    bound=2,
    seed=0,
    prior_type="uniform",
    prior_err_scale=1.0,
    joint=True,
    dataset_ind=0,
    progress=True,
    proposal="cov",
    chain_mode="serial",
):
    """
    Run Metropolis-Hastings chains and summarize them into the metamodel.

    The chains start at the current ``metamodel.parameters`` (e.g. the
    Levenberg-Marquardt best fit) and only parameters with ``to_fit`` set are
    varied. Mirrors the interface of ``witch.fitting.run_mcmc``.

    Parameters
    ----------
    metamodel : witch.containers.MetaModel
        Model to sample.
    num_samples : int, default=10000
        Samples per chain.
    num_chains : int, default=4
        Number of chains.
    burn_in : float, default=0.1
        Fraction of each chain discarded.
    bound : float, default=2
        Scale for unbounded uniform proposals.
    seed : int, default=0
        Base seed; chain ``i`` uses ``seed + i``.
    prior_type : {"uniform", "normal"}, default="uniform"
        Prior and proposal type.
    prior_err_scale : float, default=1.0
        Multiplier on ``metamodel.errs`` for proposal width and normal prior.
    joint : bool, default=True
        Use the MPI-aware joint likelihood (chains run serially). If False
        chains run in threads on a single dataset.
    dataset_ind : int, default=0
        Dataset used when ``joint`` is False.
    progress : bool, default=True
        Show progress bars.
    proposal : {"cov", "diag"}, default="cov"
        ``cov`` proposes steps from the LM covariance in ``metamodel.cov``
        (falls back to ``diag`` with the chosen prior_type if unusable); ``diag`` uses independent steps.
    chain_mode : {"serial", "vmap"}, default="serial"
        How chains run with the joint likelihood: one after the other, or all in
        lockstep with a vmapped likelihood (``run_chains_vectorized``), which gives the
        same chains and is faster on GPUs. Ignored when ``joint`` is False.

    Returns
    -------
    metamodel : witch.containers.MetaModel
        Metamodel with median parameters, std errors, covariance and chisq.
    flat_samples : np.ndarray
        Post burn-in samples of the fitted parameters, ``(nsamp, nfit)``.
    chains : np.ndarray
        All chains, ``(num_chains, num_samples, num_parameters)``.
    acceptance_rates : np.ndarray
        Acceptance rate of each chain.
    """
    if chain_mode not in ("serial", "vmap"):
        raise ValueError(f"Unknown chain_mode {chain_mode}, must be 'serial' or 'vmap'")
    if joint and chain_mode == "vmap":
        results = run_chains_vectorized(
            metamodel,
            num_samples,
            num_chains,
            bound,
            seed,
            prior_type,
            prior_err_scale,
            progress,
            proposal,
        )
    elif joint:
        results = run_chains_serial(
            metamodel,
            num_samples,
            num_chains,
            bound,
            seed,
            prior_type,
            prior_err_scale,
            progress,
            proposal,
        )
    else:
        results = run_chains_parallel(
            metamodel,
            num_samples,
            num_chains,
            bound,
            seed,
            dataset_ind,
            prior_type,
            prior_err_scale,
            proposal,
        )
    chains = np.array([r[0] for r in results])
    acceptance_rates = np.array([r[1] for r in results])

    to_fit = np.array(metamodel.to_fit)
    start = int(burn_in * num_samples)
    flat_samples = chains[:, start:, :][:, :, to_fit].reshape(-1, int(to_fit.sum()))

    pars = np.array(metamodel.parameters)
    errs = np.zeros_like(pars)
    cov = np.zeros((len(pars), len(pars)))
    pars[to_fit] = np.median(flat_samples, axis=0)
    errs[to_fit] = np.std(flat_samples, axis=0)
    cov[np.ix_(to_fit, to_fit)] = np.atleast_2d(np.cov(flat_samples.T))
    chisq = -2 * calc_like_joint(metamodel, jnp.array(pars))
    metamodel = metamodel.update(
        pars=jnp.array(pars), errs=jnp.array(errs), cov=jnp.array(cov), chisq=chisq
    )
    return metamodel, flat_samples, chains, acceptance_rates

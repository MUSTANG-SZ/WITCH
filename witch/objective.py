from functools import partial
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import mpi4jax
from jax.scipy.special import factorial
from mpi4py import MPI

if TYPE_CHECKING:
    from .containers import MetaModel


@partial(jax.jit, static_argnames=("do_loglike", "do_grad", "do_curve"))
def joint_objective(
    metamodel: "MetaModel",
    do_loglike: bool = True,
    do_grad: bool = True,
    do_curve: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Compute the objective for multiple datasets in an MPI aware way.

    Parameters
    ----------
    metamodel : MetaModel
        The `MetaModel` we are trying to fit.
    do_loglike : bool, default: True
        If True then we will compute the log-likelihood between
        the model and the data.
    do_grad : bool, default: True
        If True then compute the gradient of chi-squared with
        respect to the model parameters.
    do_curve : bool, default: True
        If True than compute the curvature of chi-squared with
        respect to the model parameters.
    Returns
    -------
    loglike : jax.Array
        The log-likelihood between the model and data.
        If `do_loglike` is `False` then this is `jnp.array(0)`.
    grad : jax.Array
        The gradient of the parameters at there current values.
        If `do_grad` is `False` then this is an array of zeros.
        This is a `(npar,)` array.
    curve : jax.Array
        The curvature of the parameter space at the current values.
        If `do_curve` is `False` then this is an array of zeros.
        This is a `(npar, npar)` array.
    """
    global_comm = metamodel.global_comm
    loglike, grad, curve = local_objective(metamodel, do_loglike, do_grad, do_curve)
    mpi4jax.barrier(comm=global_comm)
    if do_loglike:
        loglike = mpi4jax.allreduce(loglike, MPI.SUM, comm=global_comm)
    if do_grad:
        grad = mpi4jax.allreduce(grad, MPI.SUM, comm=global_comm)
    if do_curve:
        curve = mpi4jax.allreduce(curve, MPI.SUM, comm=global_comm)

    return loglike, grad, curve


@partial(jax.jit, static_argnames=("do_loglike", "do_grad", "do_curve"))
def local_objective(
    metamodel: "MetaModel",
    do_loglike: bool = True,
    do_grad: bool = True,
    do_curve: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    The objective summed over the datasets on this MPI task only.
    `joint_objective` is this summed over all tasks. Having no MPI calls this can be
    `vmap`ed, for example over the parameters of several MCMC chains.
    See `joint_objective` for the parameters and returns.
    """
    npar = len(metamodel.parameters)
    loglike = jnp.array(0)
    grad = jnp.zeros(npar)
    curve = jnp.zeros((npar, npar))
    for i in range(len(metamodel.datasets)):
        _loglike, _grad, _curve = metamodel.datasets[i].objective(
            metamodel, i, do_loglike, do_grad, do_curve
        )
        loglike += _loglike
        grad = grad.at[:].add(_grad)
        curve = curve.at[:].add(_curve)

    return loglike, grad, curve


@runtime_checkable
class ObjectiveFunc(Protocol):
    def __call__(
        self,
        model: "MetaModel",
        dataset_ind: int,
        do_chisq: bool = ...,
        do_grad: bool = ...,
        do_curve: bool = ...,
        do_loglike: bool = ...,
    ) -> tuple[jax.Array, jax.Array, jax.Array]: ...


@partial(jax.jit, static_argnames=("dataset_ind", "do_loglike", "do_grad", "do_curve"))
def null_objective(
    metamodel: "MetaModel",
    dataset_ind: int,
    do_loglike: bool = True,
    do_grad: bool = True,
    do_curve: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Objective of a dataset left out of the fit (`datasets.<name>.fit: False`): it contributes nothing to the
    likelihood, gradient or curvature, but stays in the metamodel for the post-fit maps.

    Parameters
    ----------
    metamodel : MetaModel
        The `MetaModel` being fit, only used for the number of parameters.
    dataset_ind : int
        Index of the dataset in `metamodel.datasets` (unused).
    do_loglike : bool, default: True
        Unused, the log-likelihood is always zero.
    do_grad : bool, default: True
        Unused, the gradient is always zero.
    do_curve : bool, default: True
        Unused, the curvature is always zero.

    Returns
    -------
    chisq : jax.Array
        `jnp.array(0.0)`.
    grad : jax.Array
        Zeros, shape `(npar,)`.
    curve : jax.Array
        Zeros, shape `(npar, npar)`.
    """
    _ = (dataset_ind, do_loglike, do_grad, do_curve)
    npar = len(metamodel.parameters)
    return jnp.array(0.0), jnp.zeros(npar), jnp.zeros((npar, npar))


@partial(jax.jit, static_argnames=("dataset_ind", "do_loglike", "do_grad", "do_curve"))
def chisq_objective(
    metamodel: "MetaModel",
    dataset_ind: int,
    do_loglike: bool = True,
    do_grad: bool = True,
    do_curve: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Objective function to minimize when fitting a dataset where a Gaussian distribution is reasonible.
    This is not an MPI aware function, use `joint_objective` for MPI aware calculation.

    Data that carries `ldata` (a `jitkasi.tod.TOD` whose noise model has a square root `L`,
    with `N = LᵀL`) uses the square-root form `|L d - L m|²`, which only applies `L` to the model.
    Everything else uses the full noise model on the residual.
    Both give the same values up to rounding.

    Parameters
    ----------
    metamodel : MetaModel
        The metamodel object we are using to fit.
    dataset_ind: int
        The index of the dataset within `metamodel` that we are calculating the objective for.
    do_loglike : bool, default: True
        If True then we will compute the chi-squared between
        the model and the data.
    do_grad : bool, default: True
        If True then compute the gradient of chi-squared with
        respect to the model parameters.
    do_curve : bool, default: True
        If True than compute the curvature of chi-squared with
        respect to the model parameters.

    Returns
    -------
    chisq : jax.Array
        The chi-squared between the model and data.
        If `do_loglike` is `False` then this is `jnp.array(0)`.
    grad : jax.Array
        The gradient of the parameters at there current values.
        If `do_grad` is `False` then this is an array of zeros.
        This is a `(npar,)` array.
    curve : jax.Array
        The curvature of the parameter space at the current values.
        If `do_curve` is `False` then this is an array of zeros.
        This is a `(npar, npar)` array.
    """
    npar = len(metamodel.parameters)
    chisq = jnp.array(0)
    grad = jnp.zeros(npar)
    curve = jnp.zeros((npar, npar))
    only_chisq = not (do_grad or do_curve)
    dataset = metamodel.datasets[dataset_ind]
    if dataset.mode not in ["tod", "map"]:
        raise ValueError("Invalid mode")
    data_index = 0
    for group in dataset.datavec:
        predictions = []
        gradients = []
        for _ in group:
            predictions.append(metamodel.model_proj(dataset_ind, data_index))
            if not only_chisq:
                gradients.append(metamodel.model_grad_proj(dataset_ind, data_index))
            data_index += 1
        pred = tuple(predictions)
        ldata = group.ldata
        if ldata is not None:
            lresid = tuple(d - m for d, m in zip(ldata, group.apply_sqrt(pred)))
            if do_loglike:
                chisq += sum(jnp.sum(r**2) for r in lresid)
            if only_chisq:
                continue
            idx = metamodel.to_fit_idx
            nfit = len(idx)
            selected = tuple(g[idx] for g in gradients)
            lgrad = jax.vmap(lambda *gs: group.apply_sqrt(gs))(*selected)
            lgrad_flat = jnp.concatenate(
                [jnp.reshape(g, (nfit, -1)) for g in lgrad], axis=1
            )
            lresid_flat = jnp.concatenate([r.ravel() for r in lresid])
            if do_grad:
                grad = grad.at[idx].add(lgrad_flat @ lresid_flat)
            if do_curve:
                curve = curve.at[idx[:, None], idx[None, :]].add(
                    lgrad_flat @ lgrad_flat.T
                )
            continue
        resid = tuple(d - p for d, p in zip(group.data, pred))
        if do_loglike:
            filtered = group.apply_noise(resid)
            chisq += sum(jnp.sum(r * f) for r, f in zip(resid, filtered))
        if only_chisq:
            continue

        idx = metamodel.to_fit_idx
        nfit = len(idx)
        grads = tuple(g[idx] for g in gradients)
        filt_grads = jax.vmap(lambda *gs: group.apply_noise(gs))(*grads)
        grad_flat = jnp.concatenate([jnp.reshape(g, (nfit, -1)) for g in grads], axis=1)
        filt_flat = jnp.concatenate(
            [jnp.reshape(g, (nfit, -1)) for g in filt_grads], axis=1
        )
        if do_grad:
            resid_flat = jnp.concatenate([r.ravel() for r in resid])
            grad = grad.at[idx].add(filt_flat @ resid_flat)
        if do_curve:
            curve = curve.at[idx[:, None], idx[None, :]].add(filt_flat @ grad_flat.T)

    return chisq, grad, curve


@partial(jax.jit, static_argnames=("dataset_ind", "do_loglike", "do_grad", "do_curve"))
def poisson_objective(
    metamodel: "MetaModel",
    dataset_ind: int,
    do_loglike: bool = True,
    do_grad: bool = True,
    do_curve: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Objective function to minimize when fitting a dataset where a Poisson distribution is reasonible.
    This is not an MPI aware function, use `joint_objective` for MPI aware calculation.

    Parameters
    ----------
    metamodel : MetaModel
        The metamodel object we are using to fit.
    dataset_ind: int
        The index of the dataset within `metamodel` that we are calculating the objective for.
    do_loglike : bool, default: True
        If True then we will compute the log-likelihood between
        the model and the data.
    do_grad : bool, default: True
        If True then compute the gradient of chi-squared with
        respect to the model parameters.
    do_curve : bool, default: True
        If True than compute the curvature of chi-squared with
        respect to the model parameters.

    Returns
    -------
    loglike : jax.Array
        The log-likelihood between the model and data.
        If `do_loglike` is `False` then this is `jnp.array(0)`.
        Note that there is a factor of -2 here to make it add with chi-squared.
    grad : jax.Array
        The gradient of the parameters at there current values.
        If `do_grad` is `False` then this is an array of zeros.
        This is a `(npar,)` array.
        Note that there is a factor of -2 here to make it add with the gradient of chi-squared.
    curve : jax.Array
        The curvature of the parameter space at the current values.
        If `do_curve` is `False` then this is an array of zeros.
        This is a `(npar, npar)` array.
        Note that there is a factor of -2 here to make it add with the cruvature of chi-squared.
    """
    npar = len(metamodel.parameters)
    loglike = jnp.array(0)
    grad = jnp.zeros(npar)
    curve = jnp.zeros((npar, npar))
    only_loglike = not (do_grad or do_curve)
    dataset = metamodel.datasets[dataset_ind]
    if dataset.mode not in ["tod", "map"]:
        raise ValueError("Invalid mode")
    for i, data in enumerate(dataset.datavec.iter_data()):
        pred_dat = metamodel.model_proj(dataset_ind, i)
        if only_loglike:
            grad_dat = jnp.zeros((1, 1))
        else:
            grad_dat = metamodel.model_grad_proj(dataset_ind, i)
        resid = (data.data / pred_dat) - 1
        if do_loglike:
            loglike += jnp.sum(
                data.data * jnp.log(pred_dat) - pred_dat - jnp.log(factorial(data.data))
            )
        if only_loglike:
            continue
        grad_dat = jnp.reshape(grad_dat, (npar, -1))
        resid = resid.ravel()
        if do_grad:
            grad = grad.at[:].add(jnp.dot(grad_dat, jnp.transpose(resid)))
        if do_curve:
            curve = curve.at[:].add(
                jnp.dot(
                    -1 * grad_dat * (data.data / (pred_dat**2)).ravel(),
                    jnp.transpose(grad_dat),
                )
            )
    print("LOGLIKELIHOOD: ", 2 * loglike)
    return -2 * loglike, -2 * grad, -2 * curve

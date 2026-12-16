import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike


@jax.jit
def broken_power(r: jax.Array, rbins: jax.Array, logp: jax.Array) -> jax.Array:
    """
    Profile that is a power law between neighbouring nodes, evaluated at r.
    `logp[i]` is log10 of the profile at the node radius `rbins[i]`. Between two nodes the
    profile is the power law through both, inside the first node it continues the first
    power law inwards and beyond the last node the last one outwards. This makes it positive
    and continuous, with one parameter per node and no free exponents.
    It only goes to 0 at large radii if the last power law falls, it is NaN otherwise, so a
    fit or sampler rejects any step to a profile that doesn't decay.

    Parameters
    ----------
    r : jax.Array
        Radii at which to compute the profile, any shape.
    rbins : jax.Array
        Radii of the nodes, at least two, all > 0 and increasing.
    logp : jax.Array
        log10 of the profile at the nodes.

    Returns
    -------
    profile : jax.Array
        The profile evaluated at `r`, same shape as `r`.
    """
    lr = jnp.log10(rbins)
    slopes = jnp.diff(logp) / jnp.diff(lr)
    # Segment k holds the radii with k nodes at or below them, the first and last segments
    # continue the power laws next to them
    slopes = jnp.concatenate([slopes[:1], slopes, slopes[-1:]])
    seg = jnp.searchsorted(rbins, r, side="right")
    node = jnp.clip(seg - 1, 0, rbins.shape[0] - 1)
    # log10(0) is -inf, a radius of exactly 0 is treated as a tiny one
    lr_r = jnp.log10(jnp.maximum(r, 1e-6 * rbins[0]))
    profile = 10.0 ** (logp[node] + slopes[seg] * (lr_r - lr[node]))
    return jnp.where(slopes[-1] < 0, profile, jnp.nan)


def profile_to_broken_power(
    rs: ArrayLike, ys: ArrayLike, rbins: ArrayLike
) -> np.ndarray:
    """
    The `logp` of a `broken_power` profile that goes through a sampled profile at its nodes,
    interpolating the samples linearly in log-log.
    This is an estimate to start a fit from.

    Parameters
    ----------
    rs : ArrayLike
        Radii of the profile samples, all > 0 and increasing.
    ys : ArrayLike
        Profile values at `rs`, > 0 around the nodes.
    rbins : ArrayLike
        Radii of the nodes, within the range of `rs`.

    Returns
    -------
    logp : np.ndarray
        log10 of the profile at the nodes.

    Raises
    ------
    ValueError
        If the profile is not positive around a node or a node is outside the samples.
    """
    rs, ys, rbins = (np.asarray(a, dtype=float) for a in (rs, ys, rbins))
    if np.any(rbins < rs[0]) or np.any(rbins > rs[-1]):
        raise ValueError(f"Nodes {rbins} outside of the samples [{rs[0]}, {rs[-1]}]")
    near = np.clip(np.searchsorted(rs, rbins), 1, len(rs) - 1)
    if np.any(ys[near] <= 0) or np.any(ys[near - 1] <= 0):
        raise ValueError("The profile has to be positive around every node")
    pos = ys > 0
    return np.interp(np.log10(rbins), np.log10(rs[pos]), np.log10(ys[pos]))

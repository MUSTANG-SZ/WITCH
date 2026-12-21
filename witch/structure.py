"""
Functions for generating structure.
This includes both cluster profiles and substructure.
"""

import inspect

import jax
import jax.numpy as jnp
import numpy as np

from .grid import transform_grid
from .powerlaw import broken_power
from .utils import ap, get_da, get_hz, get_nz, h70, pa_to_kevcm3


def _get_nonpara(signature, prefix_list=["nonpara_"]):
    par_names = np.array(list(signature.parameters.keys()), dtype=str)
    static_msk = np.zeros_like(par_names, dtype=bool)
    for prefix in prefix_list:
        static_msk += np.char.startswith(par_names, prefix)
    return int(np.sum(static_msk))


def _inv_gnfw(rsq, scale, gamma, alpha, beta):
    r"""
    Evaluate $1/(r^\gamma (1 + r^\alpha)^{(\beta-\gamma)/\alpha})$ with $r = scale\sqrt{rsq}$.
    Done in log space (one log, one exp, one log1p, one exp per element)
    which is much cheaper than three `pow` calls on large 3D grids.

    Parameters
    ----------
    rsq : jax.Array
        Squared radius (before applying `scale`).
    scale : float
        Factor to multiply the radius by.
    gamma : float
        The central slope.
    alpha : float
        The intermediate slope.
    beta : float
        The outer slope.

    Returns
    -------
    inv_shape : jax.Array
        The inverse of the gNFW denominator.
    """
    lr = jnp.log(scale) + 0.5 * jnp.log(rsq)
    return jnp.exp(
        -gamma * lr - (beta - gamma) / alpha * jnp.log1p(jnp.exp(alpha * lr))
    )


@jax.jit
def gnfw(
    dx: float,
    dy: float,
    dz: float,
    r: float,
    P0: float,
    c500: float,
    m500: float,
    gamma: float,
    alpha: float,
    beta: float,
    z: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""
    Spherical gNFW pressure profile in 3d.
    This function does not include smoothing or declination stretch
    which should be applied at the end.

    Once the grid is transformed the profile is computed as:

    $$
    \dfrac{P_{500} * P_{0}}{r^{\gamma}{\left( 1 + r^{\alpha} \right)}^{\dfrac{\beta - \gamma}{\alpha}}}
    $$

    where:

    $$
    r = c_{500} \sqrt{x^2 + y^2 + z^2} {\frac{3m_{500}}{2000 \pi n_z}}^{-\frac{1}{3}}
    $$

    $$
    P_{500} = 1.65 \times 10^{-3} {\frac{m_{500}*h_{70}}{3 \times 10^{14}}}^{\frac{2}{3} + ap}{h_z}^{\frac{8}{3}}{h_{70}}^2
    $$

    $n_z$ is the critical density at the cluster redshift and $h_z$ is the Hubble constant at the cluster redshift.

    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    r : float
        Angular size of 1 Mpc at the cluster redshift, i.e. `1/utils.get_da(z)`.
        Divides all three axes to convert them to Mpc.
        Passed to `grid.transform_grid`.
        Units: arcsec / Mpc
    P0 : float
        Amplitude of the pressure profile.
        Units: unitless
    c500 : float
        Concentration parameter at a density contrast of 500.
        Units: unitless
    m500 : float
        Mass at a density contrast of 500.
        Units: M_solar
    gamma : float
        The central slope.
        Units: unitless
    alpha : float
        The intermediate slope.
        Units: unitless
    beta : float
        The outer slope.
        Units: unitless
    z : float
        Redshift of cluster.
        Units: redshift
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        The gnfw model evaluated on the grid.
    """
    nz = get_nz(z)
    hz = get_hz(z)

    x, y, z, *_ = transform_grid(dx, dy, dz, r, r, r, 0, xyz)

    r500 = (m500 / (4.00 * jnp.pi / 3.00) / 5.00e02 / nz) ** (1.00 / 3.00)

    inv_shape = _inv_gnfw(x**2 + y**2 + z**2, c500 / r500, gamma, alpha, beta)

    P500 = (
        1.65e-03
        * (m500 / (3.00e14 / h70)) ** (2.00 / 3.00 + ap)
        * hz ** (8.00 / 3.00)
        * h70**2
    )

    return P500 * P0 * inv_shape


@jax.jit
def _gnfw_rs_driver(
    r: jax.Array, P0: float, r_s: float, gamma: float, alpha: float, beta: float
):
    denominator = ((r / r_s) ** gamma) * (1 + (r / r_s) ** alpha) ** (
        (beta - gamma) / alpha
    )
    return P0 / denominator


@jax.jit
def gnfw_rs(
    dx: float,
    dy: float,
    dz: float,
    P0: float,
    r_s: float,
    gamma: float,
    alpha: float,
    beta: float,
    z: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""
    Spherical gNFW pressure profile in 3d. Fits for r_s directly instead of m500.
    This function does not include smoothing or declination stretch
    which should be applied at the end.

    Once the grid is transformed the profile is computed as:

    $$
    \dfrac{P_{0}}{\left(r/r_{s}\right)^{\gamma}{\left( 1 + \left(r/r_{s}\right)^{\alpha} \right)}^{\dfrac{\beta - \gamma}{\alpha}}}
    $$

    where:

    $$
    r = \sqrt{x^2 + y^2 + z^2}
    $$

    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    P0 : float
        Amplitude of the pressure profile.
        Units: unitless
    r_s : float
        Charicteristic scale of the profile.
        Units: arcsec
    gamma : float
        The central slope.
        Units: unitless
    alpha : float
        The intermediate slope.
        Units: unitless
    beta : float
        The outer slope.
        Units: unitless
    z : float
        Redshift of cluster.
        Units: redshift
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        The gnfw model evaluated on the grid.
    """
    x, y, z, *_ = transform_grid(dx, dy, dz, 1, 1, 1, 0, xyz)
    r = jnp.sqrt(x**2 + y**2 + z**2)

    return _gnfw_rs_driver(r, P0, r_s, gamma, alpha, beta)


@jax.jit
def egnfw(
    dx: float,
    dy: float,
    dz: float,
    r_1: float,
    r_2: float,
    r_3: float,
    theta: float,
    P0: float,
    c500: float,
    m500: float,
    gamma: float,
    alpha: float,
    beta: float,
    z: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""
    Elliptical gNFW pressure profile in 3d.
    This function does not include smoothing or declination stretch
    which should be applied at the end.

    Once the grid is transformed the profile is computed as:

    $$
    \dfrac{P_{500} * P_{0}}{r^{\gamma}{\left( 1 + r^{\alpha} \right)}^{\dfrac{\beta - \gamma}{\alpha}}}
    $$

    where:

    $$
    r = c_{500} \sqrt{x^2 + y^2 + z^2} {\frac{3m_{500}}{2000 \pi n_z}}^{-\frac{1}{3}}
    $$

    $$
    P_{500} = 1.65 \times 10^{-3} {\frac{m_{500}*h_{70}}{3 \times 10^{14}}}^{\frac{2}{3} + ap}{h_z}^{\frac{8}{3}}{h_{70}}^2
    $$

    $n_z$ is the critical density at the cluster redshift and $h_z$ is the Hubble constant at the cluster redshift.

    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    r_1 : float
        Amount to scale along x-axis.
        Units are arbitrary, only ratio of r_1/r_2, r_1/r_3, r_2/r_3 matters
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_2 : float
        Amount to scale along y-axis.
        Passed to `grid.transform_grid`.
    r_3 : float
        Amount to scale along z-axis.
        Passed to `grid.transform_grid`.
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    P0 : float
        Amplitude of the pressure profile.
        Units: unitless
    c500 : float
        Concentration parameter at a density contrast of 500.
        Units: unitless
    m500 : float
        Mass at a density contrast of 500.
        Units: M_solar
    gamma : float
        The central slope.
        Units: unitless
    alpha : float
        The intermediate slope.
        Units: unitless
    beta : float
        The outer slope.
        Units: unitless
    z : float
        Redshift of cluster.
        Units: redshift
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        The gnfw model evaluated on the grid.
    """
    nz = get_nz(z)
    hz = get_hz(z)

    x, y, z, *_ = transform_grid(dx, dy, dz, r_1, r_2, r_3, theta, xyz)

    r500 = (m500 / (4.00 * jnp.pi / 3.00) / 5.00e02 / nz) ** (1.00 / 3.00)

    inv_shape = _inv_gnfw(x**2 + y**2 + z**2, c500 / r500, gamma, alpha, beta)

    P500 = (
        1.65e-03
        * (m500 / (3.00e14 / h70)) ** (2.00 / 3.00 + ap)
        * hz ** (8.00 / 3.00)
        * h70**2
    )

    return P500 * P0 * inv_shape


@jax.jit
def a10(
    dx: float,
    dy: float,
    dz: float,
    theta: float,
    P0: float,
    c500: float,
    m500: float,
    gamma: float,
    alpha: float,
    beta: float,
    z: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""
    gNFW pressure profile in 3d based on [Arnaud2010](https://ui.adsabs.harvard.edu/abs/2010A%26A...517A..92A/).
    Compared to the function gnfw, this function fixes r1/r2/r3 to r500.
    This function does not include smoothing or declination stretch
    which should be applied at the end.

    See the docstring for `gnfw` for more details.

    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    P0 : float
        Amplitude of the pressure profile
        Units: unitless
    c500 : float
        Concentration parameter at a density contrast of 500
        Units: unitless
    m500 : float
        Mass at a density contrast of 500
        Units: M_solar
    gamma : float
        The central slope
        Units: unitless
    alpha : float
        The intermediate slope
        Units: unitless
    beta : float
        The outer slope
        Units: unitless
    z : float
        Redshift of cluster
        Units: redshift
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        The gnfw model evaluated on the grid.
    """

    nz = get_nz(z)
    hz = get_hz(z)
    da = get_da(z)  # TODO pass these arguments rather than recompute them everytime???

    r500 = (m500 / (4.00 * jnp.pi / 3.00) / 5.00e02 / nz) ** (1.00 / 3.00)
    r_1, r_2, r_3 = r500 / da, r500 / da, r500 / da

    x, y, z, *_ = transform_grid(dx, dy, dz, r_1, r_2, r_3, theta, xyz)

    inv_shape = _inv_gnfw(x**2 + y**2 + z**2, c500, gamma, alpha, beta)

    P500 = (
        1.65e-03
        * (m500 / (3.00e14 / h70)) ** (2.00 / 3.00 + ap)
        * hz ** (8.00 / 3.00)
        * h70**2
    )

    return P500 * P0 * inv_shape


@jax.jit
def ea10(
    dx: float,
    dy: float,
    dz: float,
    r_1: float,
    r_2: float,
    r_3: float,
    theta: float,
    P0: float,
    c500: float,
    m500: float,
    gamma: float,
    alpha: float,
    beta: float,
    z: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""
    Eliptical gNFW pressure profile in 3d based on Arnaud2010.
    r_ell is computed in the usual way for an a10 profile, then the axes are
    scaled according to r_1, r_2, r_3, with a normalization applied.
    This function does not include smoothing or declination stretch
    which should be applied at the end.

    See the docstring for `gnfw` for more details.

    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    r_1 : float
        Amount to scale along x-axis.
        Units are arbitrary, only ratio of r_1/r_2, r_1/r_3, r_2/r_3 matters
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_2 : float
        Amount to scale along y-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_3 : float
        Amount to scale along z-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    P0 : float
        Amplitude of the pressure profile
        Units: unitless
    c500 : float
        Concentration parameter at a density contrast of 500
        Units: unitless
    m500 : float
        Mass at a density contrast of 500
        Units: M_solar
    gamma : float
        The central slope
        Units: unitless
    alpha : float
        The intermediate slope
        Units: unitless
    beta : float
        The outer slope
        Units: unitless
    z : float
        Redshift of cluster
        Units: redshift
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        The gnfw model evaluated on the grid.
    """
    nz = get_nz(z)
    hz = get_hz(z)
    da = get_da(z)  # TODO pass these arguments rather than recompute them everytime???

    r500 = (m500 / (4.00 * jnp.pi / 3.00) / 5.00e02 / nz) ** (1.00 / 3.00)
    r_ell = r500 / da
    r_norm = (r_1 * r_2 * r_3) ** (1 / 3)

    r_1 *= r_ell / r_norm
    r_2 *= r_ell / r_norm
    r_3 *= r_ell / r_norm

    x, y, z, *_ = transform_grid(dx, dy, dz, r_1, r_2, r_3, theta, xyz)

    inv_shape = _inv_gnfw(x**2 + y**2 + z**2, c500, gamma, alpha, beta)

    P500 = (
        1.65e-03
        * (m500 / (3.00e14 / h70)) ** (2.00 / 3.00 + ap)
        * hz ** (8.00 / 3.00)
        * h70**2
    )

    return P500 * P0 * inv_shape


@jax.jit
def sph_isobeta(
    dx: float,
    dy: float,
    dz: float,
    r: float,
    theta: float,
    beta: float,
    amp: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""
    Spherical isobeta pressure profile in 3d.
    This function does not include smoothing or declination stretch
    which should be applied at the end.

    Once the grid is transformed the profile is computed as:

    $$
    P_{0}\left( 1 + r**2 \right)^{-1.5\beta}
    $$

    where $P_{0}$ is `amp`.

    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    r : float
        Amount to scale along all three axes.
        Passed to `grid.transform_grid`.
        Units: arcsec
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    beta : float
        Beta value of isobeta model.
        Units: unitless
    amp : float
        Amplitude of isobeta model.
        Units: Matches unit conversion implicitly.
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : Array
        The jax.sph_isobeta model evaluated on the grid.
    """
    x, y, z, *_ = transform_grid(dx, dy, dz, r, r, r, theta, xyz)

    rr = 1 + x**2 + y**2 + z**2
    power = -1.5 * beta
    rrpow = rr**power

    return amp * rrpow


@jax.jit
def isobeta(
    dx: float,
    dy: float,
    dz: float,
    r_1: float,
    r_2: float,
    r_3: float,
    theta: float,
    beta: float,
    amp: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""
    Elliptical isobeta pressure profile in 3d.
    This function does not include smoothing or declination stretch
    which should be applied at the end.

    Once the grid is transformed the profile is computed as:

    $$
    P_{0}\left( 1 + x**2 + y**2 + z**2 \right)^{-1.5\beta}
    $$

    where $P_{0}$ is `amp`.

    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    r_1 : float
        Amount to scale along x-axis.
        Units are arbitrary, only ratio of r_1/r_2, r_1/r_3, r_2/r_3 matters
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_2 : float
        Amount to scale along y-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_3 : float
        Amount to scale along z-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    beta : float
        Beta value of isobeta model.
        Units: unitless
    amp : float
        Amplitude of isobeta model.
        Units: Matches unit conversion implicitly.
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : Array
        The jax.isobeta model evaluated on the grid.
    """
    x, y, z, *_ = transform_grid(dx, dy, dz, r_1, r_2, r_3, theta, xyz)

    rr = 1 + x**2 + y**2 + z**2
    power = -1.5 * beta
    rrpow = rr**power

    return amp * rrpow


@jax.jit
def qso(
    dx: float,
    dy: float,
    dz: float,
    z: float,
    age: float,
    Lw12: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
):
    r"""
    QSO model from Kyle Massingill. This is basically a uniform model where the
    amplitude and radius are parameterized by the luminosity, Lw12, which
    is just the luminosity in solar units. The function calculates an amplitude
    and radius from Lw12, and then is simply a constant pressure model with
    that amplitude within that radius and 0 outside. Note unlike add_uniform
    this function does not modify an underlying pressure grid.
    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    age : float
        Age of the outflow.
        Units: yr x $10^8$
    z : float
        Redshift of QSO.
        Units: redshift
    Lw12 : float
        Luminosity of QSO.
        Units: $M_{\odot}$
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        The QSO model evaluated on the 3D grid
    """

    beta = 0.8828
    time = age * 1.0e8 * 365.25 * 24 * 3600
    Omega_b = 0.022 * (1 / 0.7) ** 2
    H0_kpc = 70 / (3.09e19)
    rho_crit = 3 * H0_kpc**2 / (8 * jnp.pi * 6.67e-11)
    bQ = 13
    delta = 180
    Lw12 *= 3.828e26  # Convert from solar luminosity
    r2 = (
        beta
        * (Lw12 * time**3 / Omega_b / rho_crit / (1 + z) ** 2 / (1 + bQ * delta)) ** 0.2
    )  # m
    pbub = 0.4 * 0.75 / jnp.pi * Lw12 * time / r2**3
    pe = pbub / 1.92  # Pascals
    pe *= pa_to_kevcm3  # keV/cm3
    r2 /= 3.09e22  # Mpc
    r2 /= get_da(z=z)

    x, y, z, *_ = transform_grid(dx, dy, dz, 1.0, 1.0, 1.0, 0.0, xyz)
    r = jnp.sqrt(x**2 + y**2 + z**2)
    pressure = jnp.where(r <= r2, pe, 0)

    return pressure


@jax.jit
def cylindrical_beta(
    dx: float,
    dy: float,
    dz: float,
    L: float,
    theta: float,
    P0: float,
    r_c: float,
    beta: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""

    This function does not include smoothing or declination stretch
    which should be applied at the end.

    Once the grid is transformed the profile is computed as:

    $$
    P_{0}\left( 1 + \frac{y^2 + z^2}{{r_c}^2} \right)^{-1.5\beta}
    $$

    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    L : float
        Length of the cylinder.
        Aligned with the x-axis.
        Note that we consider anything where $\left| x \right| \\leq L$
        to be in the profile, so the actual length is $2L$.
        Units: arcsec
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    P0 : float
        Amplitude of the pressure profile.
        Units: unitless
    r_c : float
        The critical radius of the cylindrical profile.
        Units: arcsec
    beta : float
        Beta value of isobeta model.
        Units: unitless
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        The cylindrical beta model evaluated on the grid.
    """
    x, y, z, *_ = transform_grid(dx, dy, dz, 1.0, 1.0, 1.0, theta, xyz)
    r = jnp.sqrt(y**2 + z**2)
    powerlaw = P0 / (1.0 + (r / r_c) ** 2) ** (3.0 / 2.0 * beta)

    pressure = jnp.where(jnp.abs(x) >= L / 2.0, 0, powerlaw)

    return pressure


@jax.jit
def cylindrical_beta_2d(
    dx: float,
    dy: float,
    dz: float,
    L: float,
    theta: float,
    phi: float,
    P0: float,
    r_c: float,
    beta: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""

    Same as cylindrical_beta but compute 2D profile analytically.
    Should be faster than 3D integration. Useful when you are
    not modifying the 3D grid. Also includes the LoS angle phi.

    Once the grid is transformed the profile is computed as:

    $$
    y(R) = \frac{\sqrt{\pi} \Gamma (3\beta/2 - 1/2)}{\Gamma(3\beta /2)} \sec{\phi} P_0 r_c [1+\frac{R^2}{r_c^2}]^{-3\beta /2 + 1/2}
    $$

    Note the missing factor of

    $$
    \frac{\sigma_T}{m_e c^2}
    $$

    is provided by the unit conversion functionality.

    Derivation from Craig Sarazin
    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    L : float
        Length of the cylinder.
        Aligned with the x-axis.
        Note that we consider anything where $\left| x \right| \\leq L$
        to be in the profile, so the actual length is $2L$.
        Units: arcsec
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    phi : float
        Angle to rotate in xz-plane
        Units: radians
    P0 : float
        Amplitude of the pressure profile.
        Units: unitless
    r_c : float
        The critical radius of the cylindrical profile.
        Units: arcsec
    beta : float
        Beta value of isobeta model.
        Units: unitless
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        The cylindrical beta model evaluated on the grid.
    """
    _, y, *_ = transform_grid(dx, dy, dz, 1.0, 1.0, 1.0, theta, xyz)
    # The cylinder axis is x, so the projection along z depends only on the offset in y
    r = y[..., 0]

    gamma_term = (
        jnp.sqrt(jnp.pi) * jax.scipy.special.gamma(3 * beta / 2 - 1 / 2)
    ) / jax.scipy.special.gamma(3 * beta / 2)

    r_term = (1 + (r / r_c) ** 2) ** (-3 * beta / 2 + 1 / 2)

    return gamma_term * 1 / jnp.cos(phi) * (P0 * r_c) * r_term


@jax.jit
def mesa_2d(
    dx: float,
    dy: float,
    l0: float,
    w0: float,
    theta: float,
    amp: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""
    Flat topped "mesa" profile in 2d, added to the line of sight integrated map.
    This function does not include smoothing or declination stretch
    which should be applied at the end.

    Once the grid is transformed the profile is computed as:

    $$
    \frac{A}{1 + (l/l_0)^8 + (w/w_0)^8}
    $$

    where $A$ is `amp`, $l$ is the coordinate along the axis rotated by `theta` and $w$
    the one orthogonal to it (Hincks et al. 2022, Eq. 5).

    Parameters
    ----------
    dx : float
        RA of the mesa centre relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of the mesa centre relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    l0 : float
        Half length of the mesa along the axis.
        Must be > 0.
        Units: arcsec
    w0 : float
        Half width of the mesa orthogonal to the axis.
        Must be > 0.
        Units: arcsec
    theta : float
        Angle of the length axis in the xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    amp : float
        Amplitude of the plateau, in the units of the integrated pressure.
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        The mesa evaluated on the 2D map grid.
    """
    x, y, *_ = transform_grid(dx, dy, 0.0, 1.0, 1.0, 1.0, theta, xyz)
    return amp / (1.0 + (x[..., 0] / l0) ** 8 + (y[..., 0] / w0) ** 8)


@jax.jit
def egaussian(
    dx: float,
    dy: float,
    dz: float,
    r_1: float,
    r_2: float,
    r_3: float,
    theta: float,
    sigma: float,
    amp: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""
    Elliptical gaussian profile in 3d.
    This function does not include smoothing or declination stretch
    which should be applied at the end.

    Once the grid is transformed the profile is computed as:

    $$
    P_{0} e^{-\frac{x^2 + y^2 + z^2}{2\sigma^2}}
    $$

    where $P_{0}$ is `amp`.

    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    r_1 : float
        Amount to scale along x-axis. The absolute value of these is degenerate with sigma.
        Units are arbitrary, only ratio of r_1/r_2, r_1/r_3, r_2/r_3 matters
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_2 : float
        Amount to scale along y-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_3 : float
        Amount to scale along z-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    sigma : float
        Sigma value of gaussian model.
        Units: arcsec
    amp : float
        Amplitude of gaussian model.
        Units: Jy
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        The gaussain model evaluated on the grid.
    """
    x, y, z, *_ = transform_grid(dx, dy, dz, r_1, r_2, r_3, theta, xyz)

    rr = x**2 + y**2 + z**2
    power = -1 * rr / (2 * sigma**2)

    return amp * jnp.exp(power)


@jax.jit
def gaussian(
    dx: float,
    dy: float,
    sigma: float,
    amp: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    r"""
    Standard gaussian profile in 2d.
    This function does not include smoothing or declination stretch
    which should be applied at the end. The transform_grid call is
    awkward and can probably be removed/worked around. Function exists
    to match existing guassian interfaces.

    Once the grid is transformed the profile is computed as:

    $$
    P_{0} e^{-\frac{x^2 + y^2}{2\sigma^2}}
    $$

    where $P_{0}$ is `amp`.

    Parameters
    ----------
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    sigma : float
        Sigma value of gaussian model.
        Units: arcsec
    amp : float
        Amplitude of gaussian model.
        Units: Jy
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        We only care about x and y here.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        The gaussian model evaluated on only the 2d xy grid.
    """
    x, y, *_ = transform_grid(dx, dy, 0, 1, 1, 1, 0, xyz)
    rr = x[..., 0] ** 2 + y[..., 0] ** 2
    power = -1 * rr / (2 * sigma**2)

    return amp * jnp.exp(power)


@jax.jit
def add_uniform(
    pressure: jax.Array,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
    dx: float,
    dy: float,
    dz: float,
    r_1: float,
    r_2: float,
    r_3: float,
    theta: float,
    amp: float,
) -> jax.Array:
    r"""
    Add ellipsoid with uniform structure to 3d pressure profile.

    After transforming the grid the region where $\sqrt{x^2 + y^2 + z^2} \leq 1$
    will be multiplied by a factor of $1 + P_{0}$ where $P_{0}$ is `amp`.

    Parameters
    ----------
    pressure : jax.Array
        The pressure profile to modify with this ellipsoid.
        Should be evaluated on the same grid as `xyz`.
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    r_1 : float
        Amount to scale along x-axis. The absolute value of these is degenerate with sigma.
        Units are arbitrary, only ratio of r_1/r_2, r_1/r_3, r_2/r_3 matters
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_2 : float
        Amount to scale along y-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_3 : float
        Amount to scale along z-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    amp : float
        Factor by which pressure is enhanced within the ellipsoid.
        Units: unitless

    Returns
    -------
    new_pressure : Array
        Pressure profile with ellipsoid added.
    """
    x, y, z, *_ = transform_grid(dx, dy, dz, r_1, r_2, r_3, theta, xyz)

    new_pressure = jnp.where(
        jnp.sqrt(x**2 + y**2 + z**2) > 1, pressure, (1 + amp) * pressure
    )
    return new_pressure


@jax.jit
def add_exponential(
    pressure: jax.Array,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
    dx: float,
    dy: float,
    dz: float,
    r_1: float,
    r_2: float,
    r_3: float,
    theta: float,
    amp: float,
    xk: float,
    x0: float,
    yk: float,
    y0: float,
    zk: float,
    z0: float,
) -> jax.Array:
    r"""
    Add ellipsoid with exponential structure to 3d pressure profile.

    After transforming the grid the region where $\sqrt{x^2 + y^2 + z^2} \leq 1$
    will be multiplied by a factor of $1 + P_{0} e^{x_k(x-x_0) + y_k(y-y_0) + z_k(z-z_0)}$
    where $P_{0}$ is `amp`.

    Parameters
    ----------
    pressure : jax.Array
        The pressure profile to modify with this ellipsoid.
        Should be evaluated on the same grid as `xyz`.
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    r_1 : float
        Amount to scale along x-axis. The absolute value of these is degenerate with sigma.
        Units are arbitrary, only ratio of r_1/r_2, r_1/r_3, r_2/r_3 matters
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_2 : float
        Amount to scale along y-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_3 : float
        Amount to scale along z-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    amp : float
        Factor by which pressure is enhanced at the peak of ellipsoid.
        Units: unitless
    xk : float
        Power of exponential in RA direction
        Units: unitless
    x0 : float
        RA offset of exponential.
        Note that this is in transformed coordinates so x0=1 is at xs + sr_1.
        Units: arcsec
    yk : float
        Power of exponential in Dec direction
        Units: unitless
    y0 : float
        Dec offset of exponential.
        Note that this is in transformed coordinates so y0=1 is at ys + sr_2.
        Units: arcsec
    zk : float
        Power of exponential along the line of sight
        Units: unitless
    z0 : float
        Line of sight offset of exponential.
        Note that this is in transformed coordinates so z0=1 is at zs + sr_3.
        Units: arcsec

    Returns
    -------
    new_pressure : Array
        Pressure profile with ellipsoid added.
    """
    x, y, z, *_ = transform_grid(dx, dy, dz, r_1, r_2, r_3, theta, xyz)

    exponential = amp * jnp.exp(((x - x0) * xk) + ((y - y0) * yk) + ((z - z0) * zk))

    new_pressure = jnp.where(
        jnp.sqrt(x**2 + y**2 + z**2) > 1, pressure, (1 + exponential) * pressure
    )
    return new_pressure


@jax.jit
def add_powerlaw(
    pressure: jax.Array,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
    dx: float,
    dy: float,
    dz: float,
    r_1: float,
    r_2: float,
    r_3: float,
    theta: float,
    amp: float,
    phi0: float,
    k_r: float,
    k_phi: float,
) -> jax.Array:
    r"""
    Add ellipsoid with power law structure to 3d pressure profile.

    After transforming the grid the region where $\sqrt{x^2 + y^2 + z^2} \leq 1$
    will be multiplied by a factor of $1 + P_{0}(1 - {1 + r}^{-k_r})(1 - {1 + \phi}^{-k_{\phi}})$.
    Where $r$ and $\phi$ are the usual polar coordinates and $P_{0}$ is `amp`.

    Parameters
    ----------
    pressure : jax.Array
        The pressure profile to modify with this ellipsoid.
        Should be evaluated on the same grid as `xyz`.
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    r_1 : float
        Amount to scale along x-axis. The absolute value of these is degenerate with sigma.
        Units are arbitrary, only ratio of r_1/r_2, r_1/r_3, r_2/r_3 matters
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_2 : float
        Amount to scale along y-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_3 : float
        Amount to scale along z-axis.
        Passed to `grid.transform_grid`.
        Units: arbitrary
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    amp : float
        Factor by which pressure is enhanced within the ellipsoid.
        Units: unitless
    phi0 : float
        Polar angle of nose of power law. This is CCW from the x-axis,
        after the grid rotation. See arctan2 documentation
        Units: radians
    k_r : float
        Slope of power law in radial direction.
        Units: unitless
    k_phi : float
        Slope of power law in polar direction.
        Units: unitless

    Returns
    -------
    new_pressure : Array
        Pressure profile with ellipsoid added.
    """
    x, y, z, *_ = transform_grid(dx, dy, dz, r_1, r_2, r_3, theta, xyz)
    r = jnp.sqrt(x**2 + y**2 + z**2)
    phi = abs((jnp.arctan2(y, x) - phi0) % (2 * jnp.pi) - jnp.pi) / jnp.pi

    powerlaw = (
        amp
        * (1 - jnp.float_power(1 + r, -1.0 * k_r))
        * (1 - jnp.float_power(1 + phi, -1 * k_phi))
    )
    new_pressure = jnp.where(r > 1, pressure, (1 + powerlaw) * pressure)
    return new_pressure


@jax.jit
def add_powerlaw_cos(
    pressure: jax.Array,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
    dx: float,
    dy: float,
    dz: float,
    r_1: float,
    r_2: float,
    r_3: float,
    theta: float,
    amp: float,
    phi0: float,
    k_r: float,
    omega: float,
) -> jax.Array:
    r"""
    Add ellipsoid with radial power law and angular cosine dependant structure to 3d pressure profile.

    After transforming the grid the region where $\sqrt{x^2 + y^2 + z^2} \leq 1$
    will be multiplied by a factor of $1 + P_{0} ({1 + r}^{-k_r}) \left| cos(\omega\phi) \right|$.
    Where $r$ and $\phi$ are the usual polar coordinates and $P_{0}$ is `amp`.

    Parameters
    ----------
    pressure : jax.Array
        The pressure profile to modify with this ellipsoid.
        Should be evaluated on the same grid as `xyz`.
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    r_1 : float
        Amount to scale along x-axis. The absolute value of these is degenerate with sigma.
        Units are arbitrary, only ratio of r_1/r_2, r_1/r_3, r_2/r_3 matters
        Passed to `grid.transform_grid`.
        Units: arbitrary
    r_2 : float
        Amount to scale along y-axis.
        Passed to `grid.transform_grid`.
        Units: unitless
    r_3 : float
        Amount to scale along z-axis.
        Passed to `grid.transform_grid`.
        Units: unitless
    theta : float
        Angle to rotate in xy-plane.
        Passed to `grid.transform_grid`.
        Units: radians
    amp : float
        Factor by which pressure is enhanced within the ellipsoid.
        Units: unitless
    phi0 : float
         Polar angle of nose of power law. This is CCW from the x-axis,
         after the grid rotation. See arctan2 documentation
         Units: radians
    k_r : float
        Slope of power law in radial direction.
        Units: unitless
    omega : float
        Angular freqency of the cosine term.
        Units: unitless

    Returns
    -------
    new_pressure : Array
        Pressure profile with ellipsoid added.
    """
    x, y, z, *_ = transform_grid(dx, dy, dz, r_1, r_2, r_3, theta, xyz)
    r = jnp.sqrt(x**2 + y**2 + z**2)
    phi = (jnp.arctan2(y, x) - phi0) % (2 * jnp.pi)

    powerlaw = amp * jnp.abs(jnp.cos(omega * phi)) * jnp.float_power(r, k_r)
    new_pressure = jnp.where(r > 1, pressure, (1 + powerlaw) * pressure)
    return new_pressure


@jax.jit
def nonpara_power(
    nonpara_rbins: jax.Array,
    nonpara_logp: jax.Array,
    dx: float,
    dy: float,
    dz: float,
    xyz: tuple[jax.Array, jax.Array, jax.Array, float, float],
) -> jax.Array:
    """
    Function which computes the 3D pressure of a profile that is a power law between nodes.
    See `powerlaw.broken_power` for the form of the profile: it is set by the pressure at the
    nodes, and continues the last power law out to infinity, so it doesn't depend on the grid.

    Parameters:
    -----------
    nonpara_rbins : jax.Array
        Radii of the nodes, at least two, all > 0 and increasing.
        Units: arcsec
    nonpara_logp : jax.Array
        log10 of the pressure at the nodes.
    dx : float
        RA of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dy : float
        Dec of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    dz : float
        Line of sight offset of cluster center relative to grid origin.
        Passed to `grid.transform_grid`.
        Units: arcsec
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    pressure : jax.Array
        The pressure evaluated on the grid.
    """
    x, y, z, *_ = transform_grid(dx, dy, dz, 1.0, 1.0, 1.0, 0.0, xyz)
    r = jnp.sqrt(x**2 + y**2 + z**2)
    return broken_power(r, nonpara_rbins, nonpara_logp)


# Get number of parameters for each structure
# The -1 is because xyz doesn't count
# -2 for Uniform, expo, and power as they also take a pressure arg that doesn't count
# For now a line needs to be added for each new model but this could be more magic down the line
N_PAR_ISOBETA = len(inspect.signature(isobeta).parameters) - 1
N_PAR_SPH_ISOBETA = len(inspect.signature(sph_isobeta).parameters) - 1
N_PAR_GNFW = len(inspect.signature(gnfw).parameters) - 1
N_PAR_GNFW_RS = len(inspect.signature(gnfw_rs).parameters) - 1
N_PAR_EGNFW = len(inspect.signature(egnfw).parameters) - 1
N_PAR_QSO = len(inspect.signature(qso).parameters) - 1
N_PAR_A10 = len(inspect.signature(a10).parameters) - 1
N_PAR_EA10 = len(inspect.signature(ea10).parameters) - 1
N_PAR_CYLINDRICAL = len(inspect.signature(cylindrical_beta).parameters) - 1
N_PAR_CYLINDRICAL_2D = len(inspect.signature(cylindrical_beta_2d).parameters) - 1
N_PAR_MESA_2D = len(inspect.signature(mesa_2d).parameters) - 1
N_PAR_GAUSSIAN = len(inspect.signature(gaussian).parameters) - 1
N_PAR_EGAUSSIAN = len(inspect.signature(egaussian).parameters) - 1
N_PAR_UNIFORM = len(inspect.signature(add_uniform).parameters) - 2
N_PAR_EXPONENTIAL = len(inspect.signature(add_exponential).parameters) - 2
N_PAR_POWERLAW = len(inspect.signature(add_powerlaw).parameters) - 2


@jax.jit
def offset(
    offset: float, xyz: tuple[jax.Array, jax.Array, jax.Array, float, float]
) -> jax.Array:
    """
    Constant offset of a map, in the units of the data (e.g. the mean of a map cutout).

    It is 0 on the grid: `MetaModel.model_proj` adds `offset` to every sample of each
    data item the structure applies to (see `containers.Structure.maps`), after the
    projection and the metadata, so the offset covers the whole map and gets neither
    the beam nor the prefactor.

    Parameters
    ----------
    offset : float
        The offset.
        Units: data units
    xyz : tuple[jax.Array, jax.Array, jax.Array, float, float]
        Coordinte grid to calculate model on.
        See `containers.Model.xyz` for details.

    Returns
    -------
    model : jax.Array
        Zeros with the shape of the integrated grid.
    """
    _ = offset
    return jnp.zeros((xyz[0].shape[0], xyz[1].shape[1]))


N_PAR_NONPARA_POWER = len(inspect.signature(nonpara_power).parameters) - 1
N_PAR_OFFSET = len(inspect.signature(offset).parameters) - 1
N_NONPARA_POWER = _get_nonpara(inspect.signature(nonpara_power))

# Make a convenience mapping
STRUCT_FUNCS = {
    "a10": a10,
    "ea10": ea10,
    "cylindrical_beta": cylindrical_beta,
    "cylindrical_beta_2d": cylindrical_beta_2d,
    "mesa_2d": mesa_2d,
    "exponential": add_exponential,
    "powerlaw": add_powerlaw,
    "powerlaw_cos": add_powerlaw_cos,
    "uniform": add_uniform,
    "egaussian": egaussian,
    "gaussian": gaussian,
    "gnfw": gnfw,
    "gnfw_rs": gnfw_rs,
    "egnfw": egnfw,
    "isobeta": isobeta,
    "qso": qso,
    "sph_isobeta": sph_isobeta,
    "nonpara_power": nonpara_power,
    "offset": offset,
}
STRUCT_N_PAR = {
    "a10": N_PAR_A10,
    "ea10": N_PAR_EA10,
    "cylindrical_beta": N_PAR_CYLINDRICAL,
    "cylindrical_beta_2d": N_PAR_CYLINDRICAL_2D,
    "mesa_2d": N_PAR_MESA_2D,
    "exponential": N_PAR_EXPONENTIAL,
    "powerlaw": N_PAR_POWERLAW,
    "powerlaw_cos": N_PAR_POWERLAW,
    "uniform": N_PAR_UNIFORM,
    "egaussian": N_PAR_EGAUSSIAN,
    "gaussian": N_PAR_GAUSSIAN,
    "gnfw": N_PAR_GNFW,
    "gnfw_rs": N_PAR_GNFW_RS,
    "egnfw": N_PAR_EGNFW,
    "isobeta": N_PAR_ISOBETA,
    "qso": N_PAR_QSO,
    "sph_isobeta": N_PAR_SPH_ISOBETA,
    "nonpara_power": N_PAR_NONPARA_POWER,
    "offset": N_PAR_OFFSET,
}
STRUCT_N_NONPARA = {
    "nonpara_power": N_NONPARA_POWER,
}
STRUCT_STAGE = {
    "a10": 0,
    "ea10": 0,
    "cylindrical_beta": 0,
    "cylindrical_beta_2d": 2,
    "mesa_2d": 2,
    "exponential": 1,
    "powerlaw": 1,
    "powerlaw_cos": 1,
    "uniform": 1,
    "egaussian": 0,
    "gaussian": 2,
    "gnfw": 0,
    "gnfw_rs": 0,
    "egnfw": 0,
    "isobeta": 0,
    "qso": 0,
    "sph_isobeta": 0,
    "nonpara_power": -1,
    "offset": 2,
}

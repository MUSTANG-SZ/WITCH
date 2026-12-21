"""
The 3D structures against closed forms: the profiles integrated along the line of sight, the
gNFW family against Arnaud et al. 2010, the QSO bubble's energy, and the substructures that
modify a pressure profile.
"""

import astropy.units as u
import jax.numpy as jnp
import numpy as np
import pytest
from astropy import constants as const
from astropy.cosmology import Planck15 as cosmo

from tests.helpers.analytical_2d import (
    add_uniform_2d_analytical,
    gaussian_2d_integrated,
    isobeta_2d_analytical,
)
from witch import grid, structure
from witch import utils as wu


@pytest.fixture
def test_grid():
    """Standard grid: 60" half width, 2" pixels."""
    xyz = grid.make_grid(60.0, 2.0, 2.0, 2.0, 0.0, 0.0)
    return xyz, 2.0


@pytest.fixture
def wide_grid():
    """Grid with enough line of sight for slowly decaying profiles: 300" half width, 2" pixels."""
    xyz = grid.make_grid(300.0, 2.0, 2.0, 2.0, 0.0, 0.0)
    return xyz, 2.0


# name: (3D model on the grid, its closed form line of sight integral); core radius 10" << r_map
CLOSED_FORMS = {
    "isobeta": (
        lambda xyz: structure.isobeta(
            0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 0.0, 0.7, 1.0, xyz
        ),
        lambda xyz: isobeta_2d_analytical(0.0, 0.0, 10.0, 0.7, 1.0, xyz),
    ),
    "sph_isobeta": (
        lambda xyz: structure.sph_isobeta(0.0, 0.0, 0.0, 10.0, 0.0, 0.7, 1.0, xyz),
        lambda xyz: isobeta_2d_analytical(0.0, 0.0, 10.0, 0.7, 1.0, xyz),
    ),
    "egaussian": (
        lambda xyz: structure.egaussian(
            0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 10.0, 1.0, xyz
        ),
        lambda xyz: gaussian_2d_integrated(0.0, 0.0, 10.0, 1.0, xyz),
    ),
}


@pytest.mark.parametrize("name", list(CLOSED_FORMS))
def test_profile_matches_closed_form(wide_grid, name):
    """The z-sum of each 3D profile on the grid is its closed form 2D integral to 1%."""
    xyz, dz = wide_grid
    model_3d, closed_form = CLOSED_FORMS[name]

    # Riemann sum along z against the integral over the same z range
    model_2d = jnp.sum(model_3d(xyz), axis=2) * dz
    assert np.allclose(model_2d, closed_form(xyz), rtol=1e-2)


def test_cylindrical_beta_3d_vs_2d(wide_grid):
    """
    cylindrical_beta integrated along z matches cylindrical_beta_2d near the cylinder's axis.
    The cylinder lies along x with no tilt (phi = 0), so both are
    P0 * (1 + (y^2 + z^2) / r_c^2)^(-3 beta / 2) integrated over z.
    """
    xyz, dz = wide_grid
    # L = 700" so the length cutoff never triggers within the 600" grid
    L, theta, phi, P0, r_c = 700.0, 0.0, 0.0, 1.0, 10.0
    beta = 1.5  # Steep enough that the z-grid truncation is negligible
    model_3d = structure.cylindrical_beta(0.0, 0.0, 0.0, L, theta, P0, r_c, beta, xyz)
    model_2d = structure.cylindrical_beta_2d(
        0.0, 0.0, 0.0, L, theta, phi, P0, r_c, beta, xyz
    )

    # Away from the axis the z-integral is cut off by the grid, so compare within 60"
    core = np.abs(np.asarray(xyz[1])[0, :, 0]) < 60.0
    model_2d_from_3d = jnp.sum(model_3d, axis=2) * dz
    assert np.allclose(model_2d_from_3d[:, core], model_2d[:, core], rtol=1e-2)


def test_mesa_2d(test_grid):
    """The mesa matches its closed form, never exceeds `amp`, and its length axis follows `theta`."""
    xyz, _ = test_grid
    l0, w0, amp = 30.0, 12.0, 2.0
    x = np.asarray(xyz[0])[:, :, 0]
    y = np.asarray(xyz[1])[:, :, 0]

    # amp / (1 + (x / l0)^8 + (y / w0)^8) with its maximum at the centre
    model = np.asarray(structure.mesa_2d(0.0, 0.0, l0, w0, 0.0, amp, xyz))
    assert np.allclose(model, amp / (1 + (x / l0) ** 8 + (y / w0) ** 8))
    assert model.max() <= amp

    # Rotating by 90 degrees swaps the axes
    rot = np.asarray(structure.mesa_2d(0.0, 0.0, l0, w0, np.pi / 2, amp, xyz))
    assert np.allclose(rot, model.T, atol=1e-6 * amp)


def test_add_uniform_vs_analytical_2d():
    """
    add_uniform raises the pressure inside a sphere by `amp` times itself, so on a unit pressure the
    added line of sight integral is amp times the chord through the sphere.
    """
    # A fine grid keeps the discretisation error at the sphere's edge small
    dr = 0.5
    xyz = grid.make_grid(60.0, dr, dr, dr, 0.0, 0.0)
    n = xyz[0].shape[0]
    pressure = jnp.ones((n, n, n))
    r, amp = 20.0, 2.0

    model_3d = structure.add_uniform(pressure, xyz, 0.0, 0.0, 0.0, r, r, r, 0.0, amp)
    added_2d = jnp.sum(model_3d - pressure, axis=2) * dr
    expected = add_uniform_2d_analytical(0.0, 0.0, r, amp, xyz)
    assert np.allclose(added_2d, expected, rtol=1e-2, atol=1.0)


def _points(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple:
    """A grid in the `Model.xyz` layout on the given axes in arcsec, with its origin at 0."""
    return (x[:, None, None], y[None, :, None], z[None, None, :], 0.0, 0.0)


def _arnaud2010(r_mpc, z, P0, c500, m500, gamma, alpha, beta):
    """
    The generalised NFW pressure of Arnaud et al. 2010 (eqs. 11-13) in keV / cm^3 at `r_mpc`, with
    the Planck15 cosmology from astropy and the alpha_p = 0.12 mass dependence (without alpha_p').
    """
    h70 = cosmo.H0.value / 70
    # R500 encloses a mean density of 500 times the critical density
    rho_c = cosmo.critical_density(z).to(u.Msun / u.Mpc**3).value
    r500 = (3 * m500 / (4 * np.pi * 500 * rho_c)) ** (1 / 3)
    # P500 = 1.65e-3 E(z)^(8/3) (M500 / 3e14 h70^-1 Msun)^(2/3 + alpha_p) h70^2
    p500 = (
        1.65e-3
        * cosmo.efunc(z) ** (8 / 3)
        * (m500 / (3e14 / h70)) ** (2 / 3 + 0.12)
        * h70**2
    )
    x = c500 * r_mpc / r500
    return p500 * P0 / (x**gamma * (1 + x**alpha) ** ((beta - gamma) / alpha))


# The universal profile of Arnaud et al. 2010 for a 6e14 Msun cluster at a node of the
# cosmology tables, so WITCH's interpolated cosmology is exact there
A10_Z = float(wu.zline[4])
A10_PARS = {
    "P0": 8.403,
    "c500": 1.177,
    "m500": 6.0e14,
    "gamma": 0.3081,
    "alpha": 1.0510,
    "beta": 5.4905,
}
# Mpc per arcsec at A10_Z
A10_DA = (cosmo.angular_diameter_distance(A10_Z) / u.radian).to(u.Mpc / u.arcsec).value

# name: (the profile on a grid, its axis ratios, rotation); the elliptical ones have their
# r_1 : r_2 : r_3 axes at 2 : 1 : 0.5 with r_1 rotated by 0.4 rad from x towards y
GNFW_FAMILY = {
    "a10": (
        lambda xyz: structure.a10(0.0, 0.0, 0.0, 0.0, *A10_PARS.values(), A10_Z, xyz),
        (1.0, 1.0, 1.0),
        0.0,
    ),
    # gnfw's r is in arcsec per Mpc
    "gnfw": (
        lambda xyz: structure.gnfw(
            0.0, 0.0, 0.0, 1 / A10_DA, *A10_PARS.values(), A10_Z, xyz
        ),
        (1.0, 1.0, 1.0),
        0.0,
    ),
    # Only the ratios of ea10's axes matter: (3, 1.5, 0.75) is 1.5 times (2, 1, 0.5)
    "ea10": (
        lambda xyz: structure.ea10(
            0.0, 0.0, 0.0, 3.0, 1.5, 0.75, 0.4, *A10_PARS.values(), A10_Z, xyz
        ),
        (2.0, 1.0, 0.5),
        0.4,
    ),
    "egnfw": (
        lambda xyz: structure.egnfw(
            0.0,
            0.0,
            0.0,
            2.0 / A10_DA,
            1.0 / A10_DA,
            0.5 / A10_DA,
            0.4,
            *A10_PARS.values(),
            A10_Z,
            xyz,
        ),
        (2.0, 1.0, 0.5),
        0.4,
    ),
}


@pytest.mark.parametrize("name", list(GNFW_FAMILY))
def test_gnfw_family_matches_arnaud2010(name):
    """
    The gNFW profiles are the pressure of Arnaud et al. 2010 from 0.3 to 4 R500 (R500 ~ 200"),
    with the axes of the elliptical ones scaled and rotated.
    """
    profile, (a_1, a_2, a_3), theta = GNFW_FAMILY[name]
    axis = np.array([-520.0, -230.0, -70.0, 45.0, 160.0, 480.0])
    xyz = _points(axis, axis, axis)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")

    # Coordinates along the r_1 axis, at (cos theta, sin theta), and the r_2 axis at 90 degrees to it
    along_1 = x * np.cos(theta) + y * np.sin(theta)
    along_2 = -x * np.sin(theta) + y * np.cos(theta)
    # The radius the elliptical profile is a function of, in Mpc
    r_mpc = A10_DA * np.sqrt(
        (along_1 / a_1) ** 2 + (along_2 / a_2) ** 2 + (z / a_3) ** 2
    )

    expected = _arnaud2010(r_mpc, A10_Z, **A10_PARS)
    np.testing.assert_allclose(profile(xyz), expected, rtol=1e-6)


def test_qso():
    """
    The QSO bubble is a uniform electron pressure in a sphere around its centre, holding the energy
    0.4 L t of a quasar of luminosity L shining for a time t (P V = 0.4 L t, with the total
    pressure P = 1.92 P_e), with a radius that grows as (L t^3)^(1/5).
    """
    dx, dy, z, age, lum = 3.0, -2.0, 2.735, 1.0, 2.0e13
    xyz = grid.make_grid(30.0, 0.5)
    pressure = np.asarray(structure.qso(dx, dy, 0.0, z, age, lum, xyz))
    x, y, zz = np.meshgrid(*(np.ravel(c) for c in xyz[:3]), indexing="ij")
    dist = np.sqrt((x - dx) ** 2 + (y - dy) ** 2 + zz**2)

    # One pressure inside, 0 outside, and every point inside closer to the centre than any outside
    inside = pressure > 0
    p_e = pressure.max()
    np.testing.assert_array_equal(pressure[inside], p_e)
    assert dist[inside].max() < dist[~inside].min()

    # P V = 0.4 L t, with V the number of points inside times the volume of a grid cell, converted
    # from arcsec^3 with the angular diameter distance (make_grid's spacing is 60" / 119, not 0.5")
    cell = np.prod([np.diff(np.ravel(axis))[0] for axis in xyz[:3]]) * u.arcsec**3
    m_per_arcsec = (cosmo.angular_diameter_distance(z) / u.radian).to(u.m / u.arcsec)
    volume = inside.sum() * cell * m_per_arcsec**3
    p_tot = 1.92 * p_e * u.keV / u.cm**3
    energy = 0.4 * lum * const.L_sun * age * 1e8 * u.yr
    assert (p_tot * volume).to(u.J).value == pytest.approx(
        energy.to(u.J).value, rel=1e-2
    )

    # 32 times the luminosity doubles the radius, (32 L t^3)^(1/5) = 2 (L t^3)^(1/5), so it has 8
    # times the volume and P ~ L t / r^3 is 32 / 8 = 4 times higher
    brighter = np.asarray(structure.qso(dx, dy, 0.0, z, age, 32 * lum, xyz))
    assert brighter.max() == pytest.approx(4 * p_e, rel=1e-12)
    small = np.asarray(structure.qso(dx, dy, 0.0, z, age, lum / 32, xyz))
    assert inside.sum() / (small > 0).sum() == pytest.approx(8, rel=2e-2)


def _ellipsoid_grid() -> tuple:
    """A 30" grid with 1" pixels, its coordinates and a unit pressure on it."""
    xyz = grid.make_grid(30.0, 1.0)
    x, y, z = np.meshgrid(*(np.ravel(c) for c in xyz[:3]), indexing="ij")
    return xyz, x, y, z, jnp.ones(x.shape)


def test_add_exponential():
    """
    add_exponential multiplies the pressure inside its ellipsoid by 1 + amp exp(k . (s - s0)), in
    coordinates s scaled by the axes so that s0 = (1, 0, 0) is at r_1 along x, and leaves it alone outside.
    """
    xyz, x, y, z, pressure = _ellipsoid_grid()
    r_1, r_2, r_3 = 20.0, 15.0, 10.0
    amp, xk, x0, yk, y0, zk, z0 = 0.5, 1.2, 0.3, -0.7, 0.2, 0.4, -0.1
    model = np.asarray(
        structure.add_exponential(
            pressure,
            xyz,
            0.0,
            0.0,
            0.0,
            r_1,
            r_2,
            r_3,
            0.0,
            amp,
            xk,
            x0,
            yk,
            y0,
            zk,
            z0,
        )
    )
    sx, sy, sz = x / r_1, y / r_2, z / r_3
    inside = sx**2 + sy**2 + sz**2 <= 1

    # Outside the ellipsoid the pressure is unchanged
    np.testing.assert_array_equal(model[~inside], 1.0)

    # Inside it is raised by amp exp(xk (sx - x0) + yk (sy - y0) + zk (sz - z0))
    exponent = xk * (sx - x0) + yk * (sy - y0) + zk * (sz - z0)
    np.testing.assert_allclose(model[inside], 1 + amp * np.exp(exponent[inside]))


def test_add_powerlaw():
    """
    add_powerlaw multiplies the pressure inside its ellipsoid by
    1 + amp (1 - (1 + s)^-k_r)(1 - (1 + phi)^-k_phi), where s is the scaled radius and phi goes
    from 1 in the direction phi0 to 0 opposite it, and leaves it alone outside.
    """
    xyz, x, y, z, pressure = _ellipsoid_grid()
    r_1, r_2, r_3 = 20.0, 15.0, 10.0
    amp, phi0, k_r, k_phi = 1.0, np.pi / 2, 1.0, 2.0
    model = np.asarray(
        structure.add_powerlaw(
            pressure, xyz, 0.0, 0.0, 0.0, r_1, r_2, r_3, 0.0, amp, phi0, k_r, k_phi
        )
    )
    sx, sy, sz = x / r_1, y / r_2, z / r_3
    s = np.sqrt(sx**2 + sy**2 + sz**2)
    inside = s <= 1

    # Outside the ellipsoid the pressure is unchanged
    np.testing.assert_array_equal(model[~inside], 1.0)

    # Inside, phi = 1 - (angle between (sx, sy) and the direction phi0) / pi
    cos_angle = (sx * np.cos(phi0) + sy * np.sin(phi0)) / np.sqrt(sx**2 + sy**2)
    phi = 1 - np.arccos(cos_angle) / np.pi
    enhancement = amp * (1 - (1 + s) ** -k_r) * (1 - (1 + phi) ** -k_phi)
    np.testing.assert_allclose(model[inside], 1 + enhancement[inside])

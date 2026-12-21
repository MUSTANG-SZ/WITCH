"""The 3D structures integrated along the line of sight against closed forms."""

import jax.numpy as jnp
import numpy as np
import pytest

from tests.helpers.analytical_2d import (
    add_uniform_2d_analytical,
    gaussian_2d_integrated,
    isobeta_2d_analytical,
)
from witch import grid, structure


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

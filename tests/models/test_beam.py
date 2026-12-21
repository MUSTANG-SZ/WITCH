"""The multi-gaussian beam kernels, their use with beam_conv, and the Jy/beam unit conversions."""

import jax.numpy as jnp
import numpy as np
import pytest
from astropy import constants as const

import witch.utils as wu

# MUSTANG-2 double gaussian beam: fwhm1, amp1, fwhm2, amp2
M2 = (9.735, 0.9808, 32.627, 0.0192)
# NIKA2 2 mm three gaussian beam (Perotto et al. 2020, Table 5)
NIKA2_FWHMS = [17.4, 42.0, 99.0]
NIKA2_AMPS = [10 ** (-0.24 / 10), 10 ** (-12.8 / 10), 10 ** (-27 / 10)]


def _centroid_shift(beam, n):
    """Shift of the centroid of a delta at the centre of an n x n image after convolving with `beam`."""
    img = jnp.zeros((n, n)).at[n // 2, n // 2].set(1.0)
    out = np.array(wu.beam_conv(img, beam))
    yy, xx = np.mgrid[:n, :n]
    return (out * yy).sum() / out.sum() - n // 2, (out * xx).sum() / out.sum() - n // 2


def test_beam_kernel():
    """
    The kernels cover 1.5 times the widest component, are normalised, peak at the centre and
    have the analytic solid angle; zero amplitude components and bad input are handled.
    """
    # The M2 kernel covers the secondary gaussian, not just the main beam, and sums to 1
    dr = 1.0
    beam = np.array(wu.beam_double_gauss(dr, *M2))
    assert beam.shape[0] >= 2 * 1.5 * M2[2] / dr
    assert beam.sum() == pytest.approx(1.0)

    # Peak normalised solid angle sum(B) / B_peak * dr^2 against
    # 2 pi sum_i(a_i sigma_i^2) / sum_i(a_i), up to the truncation at 1.5 FWHM2
    c = beam.shape[0] // 2
    omega = beam.sum() / beam[c, c] * dr**2
    s1, s2 = np.array([M2[0], M2[2]]) / np.sqrt(8 * np.log(2))
    expected = 2 * np.pi * (M2[1] * s1**2 + M2[3] * s2**2) / (M2[1] + M2[3])
    assert omega == pytest.approx(expected, rel=0.01)

    # The three component NIKA2 kernel has an even shape, peaks at shape // 2 and has the
    # solid angle of gauss_solid_angle
    dr = 2.0
    beam = np.array(wu.beam_multi_gauss(dr, NIKA2_FWHMS, NIKA2_AMPS))
    assert beam.sum() == pytest.approx(1.0)
    half = int(np.ceil(1.5 * 99.0 / dr))
    assert beam.shape == (2 * half, 2 * half)
    c = beam.shape[0] // 2
    assert np.unravel_index(np.argmax(beam), beam.shape) == (c, c)
    omega = beam.sum() / beam[c, c] * dr**2
    assert omega == pytest.approx(
        wu.gauss_solid_angle(NIKA2_FWHMS, NIKA2_AMPS), rel=0.01
    )

    # gauss_solid_angle of one gaussian is 2 pi sigma^2 whatever its amplitude
    sigma = 17.6 / np.sqrt(8 * np.log(2))
    assert wu.gauss_solid_angle([17.6], [1.0]) == pytest.approx(2 * np.pi * sigma**2)
    assert wu.gauss_solid_angle([17.6], [3.0]) == pytest.approx(2 * np.pi * sigma**2)

    # The NIKA2 fit is consistent with the measured Omega_90 = 434 +- 13 arcsec^2 at 2 mm
    # (Perotto et al. 2020, Table 9)
    assert wu.gauss_solid_angle(NIKA2_FWHMS, NIKA2_AMPS) == pytest.approx(434, rel=0.08)

    # A zero amplitude secondary doesn't make the kernel bigger
    a = np.array(wu.beam_double_gauss(10.0, 120.0, 1.0, 1800.0, 0.0))
    b = np.array(wu.beam_multi_gauss(10.0, [120.0], [1.0]))
    np.testing.assert_allclose(a, b)

    # Mismatched lists and all-zero amplitudes are refused
    with pytest.raises(ValueError):
        wu.beam_multi_gauss(1.0, [10.0, 20.0], [1.0])
    with pytest.raises(ValueError):
        wu.beam_multi_gauss(1.0, [10.0], [0.0])


@pytest.mark.parametrize("dr", [1.0, 2.0, 3.0])
def test_beam_conv_no_shift(dr):
    """Convolving with the M2 beam doesn't move a delta at the centre of an even sized grid."""
    n = 2 * int(180 / dr)  # Same sizing as witch.grid.make_grid
    beam = wu.beam_double_gauss(dr, *M2)
    dy, dx = _centroid_shift(beam, n)
    assert dy == pytest.approx(0, abs=0.02)
    assert dx == pytest.approx(0, abs=0.02)


def test_beam_cropped_to_grid(capsys):
    """A kernel larger than the grid is cropped to it, stays normalised and doesn't shift."""
    dr = 2.0
    n = 2 * int(300 / dr)
    beam = np.array(wu.beam_double_gauss(dr, 180.0, 0.9808, 270.0, 0.0192, max_npix=n))
    assert "cropping the beam" in capsys.readouterr().out
    assert beam.shape == (n, n)
    assert beam.sum() == pytest.approx(1.0)
    dy, dx = _centroid_shift(jnp.array(beam), n)
    assert dy == pytest.approx(0, abs=0.02)
    assert dx == pytest.approx(0, abs=0.02)


def test_jy_beam_conversions():
    """K_RJ to Jy/beam and y to Jy/beam against their definitions."""
    freq = 150e9
    omega = wu.gauss_solid_angle([17.6], [1.0])

    # Rayleigh-Jeans: S = 2 k nu^2 / c^2 * Omega * T, in Jy (1e26), ~5.7 Jy/beam/K here
    omega_sr = omega / wu.rad_to_arcsec**2
    expected = 2 * const.k_B.value * freq**2 / const.c.value**2 * omega_sr * 1e26
    assert wu.K_RJ2Jy_beam(freq, omega) == pytest.approx(expected)
    assert wu.K_RJ2Jy_beam(freq, omega) == pytest.approx(5.70, rel=1e-2)

    # y to Jy/beam is y to K_RJ times K_RJ to Jy/beam: an SZ decrement of about
    # -8.25 Jy/beam per unit y at 150 GHz for a 17.6" gaussian
    val = wu.y2Jy_beam(freq, 5.0, omega)
    assert val == pytest.approx(-8.25, rel=1e-2)
    assert val == pytest.approx(
        float(wu.y2K_RJ(freq, 5.0)) * wu.K_RJ2Jy_beam(freq, omega)
    )

    # The colour correction divides
    assert wu.y2Jy_beam(freq, 5.0, omega, 0.972) == pytest.approx(val / 0.972)

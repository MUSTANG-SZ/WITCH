"""Tests for the multi-band Fourier noise model built from a covariance bundle (`NoiseMapCov`)."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from jitkasi.group import Group
from jitkasi.solutions import SolutionSet, maps
from jitkasi.wcs import JAXWCS
from mpi4py import MPI

from witch import fitter
from witch.containers import MetaModel
from witch.dataset import DataSetData
from witch.noise import NoiseMapCov, read_cov_bundle
from witch.objective import chisq_objective
from witch.utils import NullComm

SHAPE = (
    24,
    31,
)  # (ny, nx) of the bundle, as in FITS. Even and odd to cover both rfft cases
CRVAL = (44.6, 13.3)
PIX_DEG = 0.5 / 60


def _window(
    shape: tuple[int, int] = SHAPE, apod: tuple[int, int] = (4, 7)
) -> np.ndarray:
    """
    Cosine taper with a different width on each axis, so a missing transpose shows.

    Parameters
    ----------
    shape : tuple[int, int], default: SHAPE
        `(ny, nx)` of the window.
    apod : tuple[int, int], default: (4, 7)
        Taper width in pixels along y and x.

    Returns
    -------
    window : np.ndarray
        The window, 0 at the outer pixels and 1 inside the tapers.
    """

    def taper(n: int, a: int) -> np.ndarray:
        edge = np.minimum(np.arange(n), np.arange(n)[::-1])
        return np.where(edge < a, 0.5 - 0.5 * np.cos(np.pi * edge / a), 1.0)

    return np.outer(taper(shape[0], apod[0]), taper(shape[1], apod[1]))


def _cov(shape: tuple[int, int] = SHAPE, cross: float = 0.8) -> np.ndarray:
    """
    Anisotropic two-band covariance in uK^2 and the bundle convention, FITS layout.
    A red "sky" shared by both bands with different beams and a sub-pixel shift between them
    (a complex cross term with C(-k) = conj C(k)), white noise, and stripes in band 0 only.

    Parameters
    ----------
    shape : tuple[int, int], default: SHAPE
        `(ny, nx)` of the tile.
    cross : float, default: 0.8
        Correlation of the sky between the bands, 0 for independent bands.

    Returns
    -------
    cov : np.ndarray
        Shape `(2, 2, ny, nx)`, complex.
    """
    ky = np.fft.fftfreq(shape[0])[:, None]
    kx = np.fft.fftfreq(shape[1])[None, :]
    k2 = kx**2 + ky**2
    npix = shape[0] * shape[1]
    sky = 40.0 / (k2 + 0.003) ** 1.2 / 1e3
    beams = [np.exp(-k2 / (2 * s**2)) for s in (0.15, 0.25)]
    noise = [4.0 + 30.0 / (1 + (ky / 0.03) ** 2), 9.0 * np.ones_like(k2)]
    phase = np.exp(2j * np.pi * (0.3 * kx - 0.2 * ky))
    cov = np.zeros((2, 2) + shape, dtype=complex)
    for a in range(2):
        cov[a, a] = sky * beams[a] ** 2 + noise[a]
    cov[0, 1] = cross * sky * beams[0] * beams[1] * phase
    cov[1, 0] = np.conj(cov[0, 1])
    # The shift's phase is not conjugate symmetric on the Nyquist row of an even axis, average
    # with -k there so C(-k) = conj C(k) holds as it does for any real stationary field
    cov_neg = np.roll(np.flip(cov, (-2, -1)), 1, (-2, -1))
    return (cov + np.conj(cov_neg)) / 2 * npix


def _write_bundle(path: Path, cov: np.ndarray, window: np.ndarray) -> Path:
    """
    Write a covariance bundle as `witch.covariance` saves it, in the maps' units.

    Parameters
    ----------
    path : Path
        Directory to write `covariances.npz` to.
    cov : np.ndarray
        Covariance in uK^2, `(n, n, ny, nx)`.
    window : np.ndarray
        The window, `(ny, nx)`.

    Returns
    -------
    bundle : Path
        Path of the bundle.
    """
    names = ["a", "b"][: len(cov)]
    out = path / "covariances.npz"
    np.savez(
        out,
        datasets=np.array(names),
        cov=cov,
        window=window,
        shape=np.array(window.shape),
        map_units=np.array("uK"),
    )
    return out


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """A two-band bundle with correlated bands."""
    return _write_bundle(tmp_path, _cov(), _window())


def _chi2_ref(cov: np.ndarray, window: np.ndarray, resid: np.ndarray) -> float:
    """
    The Fourier sum chi2 = sum_k d^H C^-1 d with d = F(window * resid), in the FITS layout.

    Parameters
    ----------
    cov : np.ndarray
        Covariance in map units, `(n, n, ny, nx)`.
    window : np.ndarray
        The window, `(ny, nx)`.
    resid : np.ndarray
        Residual maps, `(n, ny, nx)`.

    Returns
    -------
    chi2 : float
        The chi-squared.
    """
    d = np.moveaxis(np.fft.fft2(window * resid), 0, -1)
    cinv = np.linalg.inv(np.moveaxis(cov, (0, 1), (-2, -1)))
    return float(np.einsum("...i,...ij,...j", d.conj(), cinv, d).real.sum())


def _chi2(noise: NoiseMapCov, resid: np.ndarray) -> float:
    """
    chi2 = r^T N^-1 r of FITS layout residuals, given to the noise model as (x, y) maps.

    Parameters
    ----------
    noise : NoiseMapCov
        The noise model.
    resid : np.ndarray
        Residual maps, `(n, ny, nx)`.

    Returns
    -------
    chi2 : float
        The chi-squared.
    """
    maps_xy = tuple(jnp.asarray(r.T) for r in resid)
    return float(
        sum(jnp.sum(r * f) for r, f in zip(maps_xy, noise.apply_noise(maps_xy)))
    )


def _maps(n: int = 2) -> tuple[jax.Array, ...]:
    """Zero maps on the tile in WITCH's (x, y) layout."""
    return tuple(jnp.zeros(SHAPE[::-1]) for _ in range(n))


def test_chi2_matches_fourier_sum(bundle: Path) -> None:
    """r^T N^-1 r on transposed maps in uK equals the bundle's Fourier sum in the FITS layout."""
    resid = np.random.default_rng(0).normal(size=(2,) + SHAPE)
    noise = NoiseMapCov.compute(_maps(), str(bundle), mean_sigma=0.0)
    np.testing.assert_allclose(
        _chi2(noise, resid), _chi2_ref(_cov(), _window(), resid), rtol=1e-10
    )


def test_read_cov_bundle(bundle: Path) -> None:
    """The bundle is transposed and selected by band, and one not in map units is refused."""
    cov, window = read_cov_bundle(bundle)
    np.testing.assert_allclose(cov, np.swapaxes(_cov(), -1, -2), rtol=1e-12)
    np.testing.assert_array_equal(window, _window().T)
    cov_b, _ = read_cov_bundle(bundle, ["b"])
    np.testing.assert_allclose(cov_b[0, 0], cov[1, 1], rtol=1e-12)
    cov_ba, _ = read_cov_bundle(bundle, ("b", "a"))
    np.testing.assert_allclose(cov_ba[0, 1], cov[1, 0], rtol=1e-12)
    # Flux factors of 1, as in bundles WITCH wrote before, are fine; Jy/sr ones are refused
    with np.load(bundle) as b:
        arrays = dict(b)
    ones, jy = bundle.with_name("ones.npz"), bundle.with_name("jy.npz")
    np.savez(ones, **arrays, flux_factor=np.ones(2))
    np.testing.assert_array_equal(read_cov_bundle(ones)[0], cov)
    np.savez(jy, **arrays, flux_factor=np.array([230.4, 392.3]))
    with pytest.raises(ValueError, match="not in map units"):
        read_cov_bundle(jy)
    with pytest.raises(KeyError, match="not in"):
        read_cov_bundle(bundle, ["c"])


def test_white_noise_weights(tmp_path: Path) -> None:
    """A white covariance s2 * npix reduces to inverse variance weights times w^2."""
    s2, window = 2.5, _window()
    cov = s2 * np.prod(SHAPE) * np.ones((1, 1) + SHAPE, dtype=complex)
    path = _write_bundle(tmp_path, cov, window)
    (filt,) = NoiseMapCov.compute(_maps(1), str(path), mean_sigma=0.0).apply_noise(
        (jnp.ones(SHAPE[::-1]),)
    )
    want = window.T**2 / s2
    np.testing.assert_allclose(np.asarray(filt), want, rtol=1e-10, atol=1e-14)


def test_block_diagonal_is_sum_of_bands(tmp_path: Path) -> None:
    """With no cross-band covariance the joint chi2 is the sum of the single band chi2s."""
    path = _write_bundle(tmp_path, _cov(cross=0.0), _window())
    resid = np.random.default_rng(1).normal(size=(2,) + SHAPE)
    joint = _chi2(NoiseMapCov.compute(_maps(), str(path), mean_sigma=0.0), resid)
    single = sum(
        _chi2(NoiseMapCov.compute(_maps(1), str(path), [b], mean_sigma=0.0), resid[[i]])
        for i, b in enumerate("ab")
    )
    np.testing.assert_allclose(joint, single, rtol=1e-12)


def test_band_order(bundle: Path) -> None:
    """Reordering the bands together with the maps leaves the chi2 unchanged."""
    resid = np.random.default_rng(2).normal(size=(2,) + SHAPE)
    ab = _chi2(NoiseMapCov.compute(_maps(), str(bundle), mean_sigma=0.0), resid)
    ba = _chi2(
        NoiseMapCov.compute(_maps(), str(bundle), ["b", "a"], mean_sigma=0.0),
        resid[::-1],
    )
    np.testing.assert_allclose(ab, ba, rtol=1e-12)


def _dense(noise: NoiseMapCov, shape: tuple[int, int]) -> np.ndarray:
    """
    The dense N^-1 of a noise model, by applying it to every basis vector.

    Parameters
    ----------
    noise : NoiseMapCov
        The noise model.
    shape : tuple[int, int]
        `(nx, ny)` of the maps.

    Returns
    -------
    ninv : np.ndarray
        `(n * nx * ny, n * nx * ny)`, bands stacked.
    """
    nband = noise.kernel.shape[0]
    size = nband * np.prod(shape)
    basis = jnp.eye(size).reshape((size, nband) + shape)
    cols = jax.vmap(lambda v: jnp.stack(noise.apply_noise(tuple(v))))(basis)
    return np.asarray(cols).reshape(size, size).T


def test_offset_prior_is_woodbury(tmp_path: Path) -> None:
    """`mean_sigma` adds sigma^2 to each band's offset: N^-1 = (N0 + sigma^2 T T^T)^-1."""
    shape = (6, 7)
    path = _write_bundle(tmp_path, _cov(shape), np.ones(shape))
    dims = shape[::-1]
    dat = tuple(jnp.zeros(dims) for _ in range(2))
    n0 = np.linalg.inv(
        _dense(NoiseMapCov.compute(dat, str(path), mean_sigma=0.0), dims)
    )
    sigma = 3.0
    templates = np.kron(np.eye(2), np.ones((np.prod(dims), 1)))
    want = np.linalg.inv(n0 + sigma**2 * templates @ templates.T)
    got = _dense(NoiseMapCov.compute(dat, str(path), mean_sigma=sigma), dims)
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-10 * np.abs(want).max())
    assert np.allclose(got, got.T, atol=1e-12 * np.abs(got).max())


def test_offsets_marginalised(bundle: Path) -> None:
    """The default infinite `mean_sigma` gives a constant per band no weight, also with a taper."""
    noise = NoiseMapCov.compute(_maps(), str(bundle))
    const = (jnp.full(SHAPE[::-1], 5.0), jnp.full(SHAPE[::-1], -2.0))
    resid = np.random.default_rng(3).normal(size=(2,) + SHAPE)
    shifted = resid + np.array([5.0, -2.0])[:, None, None]
    assert float(
        sum(jnp.sum(c * f) for c, f in zip(const, noise.apply_noise(const)))
    ) == (pytest.approx(0.0, abs=1e-9 * _chi2(noise, resid)))
    np.testing.assert_allclose(_chi2(noise, shifted), _chi2(noise, resid), rtol=1e-9)
    # The measured covariance alone does weigh the offsets
    measured = NoiseMapCov.compute(_maps(), str(bundle), mean_sigma=0.0)
    assert _chi2(measured, shifted) > _chi2(measured, resid)


def test_sample_statistics(bundle: Path) -> None:
    """Draws have the bundle's covariance (periodic chi2 = n npix) and chi2 ~ n sum(w^2) with the window."""
    nsim, npix = 200, np.prod(SHAPE)
    cov = _cov()
    cinv = np.linalg.inv(np.moveaxis(cov, (0, 1), (-2, -1)))
    noise = NoiseMapCov.compute(_maps(), str(bundle), mean_sigma=0.0)
    periodic, windowed = [], []
    for i in range(nsim):
        draw = NoiseMapCov.sample(jax.random.key(i), _maps(), str(bundle))
        draw = np.stack([np.asarray(m).T for m in draw])  # back to FITS layout
        ft = np.moveaxis(np.fft.fft2(draw), 0, -1)
        periodic.append(np.einsum("...i,...ij,...j", ft.conj(), cinv, ft).real.sum())
        windowed.append(_chi2(noise, draw))
    dof = 2 * npix
    # k and -k carry the same information, so the scatter is that of dof / 2 complex modes
    assert np.mean(periodic) / dof == pytest.approx(
        1.0, abs=4 * np.sqrt(4 / dof / nsim)
    )
    dof_windowed = 2 * np.sum(_window() ** 2)
    assert np.mean(windowed) / dof_windowed == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("mean_sigma", [0.0, np.inf])
def test_reported_covariance_is_the_scatter(bundle: Path, mean_sigma: float) -> None:
    """
    The parameter covariance from N^-1 is that of the fits to noise with the bundle's covariance.

    A linear fit of three templates, a source in each band and an extended one in both, reports
    F^-1 with F = A^T N^-1 A. Its true covariance for periodic noise with covariance C is
    F^-1 (A^T N^-1 C N^-1 A) F^-1, with C from the test's own covariance so that a bug in reading
    the bundle can't cancel. The taper makes them differ by < 0.01 of the errors; dropping the
    cross-band terms, swapping the bands or the old mean(w^2) normalisation by more than 0.25.
    """
    y, x = np.indices(SHAPE)
    r2 = (y - SHAPE[0] // 2) ** 2 + (x - SHAPE[1] // 2) ** 2
    blob = {s: np.exp(-r2 / (2 * s**2)) for s in (1.5, 2.0, 3.0)}
    zero = np.zeros(SHAPE)
    # (template, band, ny, nx) in the FITS layout
    templates = np.array(
        [[blob[2.0], zero], [zero, blob[1.5]], [blob[3.0], 0.6 * blob[3.0]]]
    )
    noise = NoiseMapCov.compute(_maps(), str(bundle), mean_sigma=mean_sigma)
    filt = np.array(
        [
            [
                np.asarray(f).T
                for f in noise.apply_noise(tuple(jnp.asarray(b.T) for b in t))
            ]
            for t in templates
        ]
    )
    reported = np.linalg.inv(np.einsum("tbyx,sbyx->ts", templates, filt))
    ft = np.fft.fft2(filt) / np.prod(SHAPE)
    ncn = np.einsum("tayx,abyx,sbyx->ts", ft.conj(), _cov(), ft).real
    true = reported @ ncn @ reported
    err = np.sqrt(np.diag(reported))
    np.testing.assert_allclose((true - reported) / np.outer(err, err), 0, atol=0.02)


def _wcs_header() -> fits.Header:
    """CAR header of the test tile, 30 arcsec pixels."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---CAR", "DEC--CAR"]
    w.wcs.crval = CRVAL
    w.wcs.crpix = [SHAPE[1] / 2 + 0.5, SHAPE[0] / 2 + 0.5]
    w.wcs.cdelt = [-PIX_DEG, PIX_DEG]
    w.wcs.cunit = ["deg", "deg"]
    return w.to_header()


def _group(n: int = 2) -> Group:
    """A group of `n` zero maps on the tile, loaded as (x, y) like the ACT loader does."""
    wcs = JAXWCS.from_astropy(WCS(_wcs_header()))
    return Group(
        [
            maps.WCSMap(f"m{i}", jnp.zeros(SHAPE[::-1]), MPI.COMM_WORLD, wcs)
            for i in range(n)
        ]
    )


def _metamodel(bundle: Path, mean_sigma: float = 0.0) -> MetaModel:
    """A gaussian source fit to a two-band group with `NoiseMapCov`."""
    gauss = {"dx": 20.0, "dy": -10.0, "sigma": 90.0, "amp": 3.0}
    cfg = {
        "coords": {
            "r_map": "600.0",
            "dr": "15.0",
            "x0": str(np.deg2rad(CRVAL[0])),
            "y0": str(np.deg2rad(CRVAL[1])),
        },
        "n_rounds": 1,
        "datasets": {"act": {}},
        "metamodel": {"models": ["model"]},
        "model": {
            "structures": {
                "src": {
                    "structure": "gaussian",
                    "parameters": {
                        k: {"value": v, "to_fit": True} for k, v in gauss.items()
                    },
                }
            }
        },
    }
    group = _group()
    kwargs = {"path": str(bundle), "mean_sigma": mean_sigma}
    group.compute_noise(NoiseMapCov, None, **kwargs)
    mapset = SolutionSet([group], MPI.COMM_WORLD)
    dset = DataSetData(
        "act", "map", chisq_objective, mapset, (), NoiseMapCov, (), kwargs
    )
    return MetaModel.from_config(NullComm(), cfg, (dset,))


def _with_pars(mm: MetaModel, pars: np.ndarray) -> MetaModel:
    """A copy of `mm` with its parameters replaced (`update` works in place)."""
    return deepcopy(mm).update(jnp.asarray(pars), mm.errs, mm.cov, mm.chisq)


def test_objective_gradient_and_curvature(bundle: Path) -> None:
    """grad = -1/2 dchi2/dp and curve = 1/2 d2chi2/dp2 (at zero residual) by finite differences."""
    mm = _metamodel(bundle)
    truth = np.asarray(mm.parameters)
    group = mm.datasets[0].datavec[0]
    rng = np.random.default_rng(4)
    for i, imap in enumerate(group):
        imap.data = mm.model_proj(0, i) + jnp.asarray(rng.normal(size=imap.data.shape))
    group.invalidate_cache()
    start = truth * np.array([1.1, 0.9, 1.05, 0.95])

    def chi2(pars: np.ndarray) -> float:
        return float(chisq_objective(_with_pars(mm, pars), 0, True, False, False)[0])

    _, grad, _ = chisq_objective(_with_pars(mm, start), 0)
    for k, h in enumerate((1e-3, 1e-3, 1e-3, 1e-5)):
        step = np.eye(len(start))[k] * h
        fd = (chi2(start + step) - chi2(start - step)) / (2 * h)
        np.testing.assert_allclose(float(grad[k]), -fd / 2, rtol=1e-5)
    # Noiseless data: Gauss-Newton is the exact Hessian at the truth
    for i, imap in enumerate(group):
        imap.data = mm.model_proj(0, i)
    group.invalidate_cache()
    _, _, curve = chisq_objective(_with_pars(mm, truth), 0)
    for k, h in enumerate((1e-2, 1e-2, 1e-2, 1e-3)):
        step = np.eye(len(truth))[k] * h
        fd = (chi2(truth + step) - 2 * chi2(truth) + chi2(truth - step)) / h**2
        np.testing.assert_allclose(float(curve[k, k]), fd / 2, rtol=1e-4)


def test_process_maps_draws_group_together(bundle: Path) -> None:
    """A sim draws the bands of a group together from the bundle, with a key per group."""
    shape = SHAPE[::-1]
    dataset = SimpleNamespace(
        name="act",
        datavec=SolutionSet([_group(), _group()], MPI.COMM_WORLD),
        info={},
        noise_class=NoiseMapCov,
        noise_args=(),
        noise_kwargs={"path": str(bundle), "mean_sigma": 0.0},
    )
    metamodel = SimpleNamespace(
        get_dataset_ind=lambda name: 0, model_proj=lambda ind, i: jnp.full(shape, 7.0)
    )
    cfg = {"sim": True, "wnoise": False, "sim_seed": 5}
    out = fitter.process_maps(cfg, dataset, metamodel)
    groups = list(out)
    seed = jax.random.key(5)
    for g, group in enumerate(groups):
        want = NoiseMapCov.sample(jax.random.fold_in(seed, g), _maps(), str(bundle))
        for imap, w in zip(group, want):
            np.testing.assert_allclose(np.asarray(imap.data), np.asarray(w) + 7.0)
        assert isinstance(group.noise, NoiseMapCov)
    assert not np.allclose(groups[0][0].data, groups[1][0].data)


def test_errors(bundle: Path, tmp_path: Path) -> None:
    """Maps that don't match the bundle and a covariance that is not positive definite are refused."""
    with pytest.raises(ValueError, match="2 bands but the group has 1"):
        NoiseMapCov.compute(_maps(1), str(bundle))
    with pytest.raises(ValueError, match="not on the covariance tile"):
        NoiseMapCov.compute((jnp.zeros(SHAPE), jnp.zeros(SHAPE)), str(bundle))
    with pytest.raises(ValueError, match="mean_sigma"):
        NoiseMapCov.compute(_maps(), str(bundle), mean_sigma=-1.0)
    bad = _cov()
    bad[0, 1] *= 2.0
    bad[1, 0] *= 2.0
    path = _write_bundle(tmp_path, bad, _window())
    with pytest.raises(ValueError, match="not positive definite"):
        NoiseMapCov.compute(_maps(), str(path))

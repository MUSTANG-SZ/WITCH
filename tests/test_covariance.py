"""Tests for `witch.covariance`: exact regression against the original pipeline, and the options it fixes or adds."""

import os
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits
from scipy import stats

pytest.importorskip("pixell")

from pixell import enmap

import witch.covariance.spectra as sp
from tests.covariance_synthetic import (
    BACKGROUND,
    CENTRE,
    OPTION_SETS,
    SHAPE,
    WIDTH,
    write_inputs,
)
from witch.covariance import (
    Band,
    Layout,
    Settings,
    cluster_chi2,
    make_covariance,
    plot_beams,
    plot_covariance,
    plot_footprint,
    plot_modes,
    plot_passbands,
    plot_stamps,
    plot_tiles,
    reusable,
    save_bundle,
    tile_layout,
    tile_spectra,
)
from witch.covariance.bandpass import flux_factor
from witch.covariance.bundle import (
    _ks_statistic,
    check_covariance,
    filter_tile,
    inverse_sqrt,
    ks_pvalues,
    noise_enabled,
)
from witch.covariance.geometry import read_tile
from witch.noise import NoiseMapCov

REFERENCE = Path(__file__).parent / "data" / "covariance"


def _bands(
    root: Path, cfgs: dict, whiten: dict | None = None, splits: bool = True
) -> list[Band]:
    """
    Bands from the configs `write_inputs` returns.

    Parameters
    ----------
    root : Path
        Directory of the inputs.
    cfgs : dict
        Band configs from `write_inputs`.
    whiten : dict | None, default: None
        Whitening ranges by band name.
    splits : bool, default: True
        Keep the splits, otherwise only the coadds are used.

    Returns
    -------
    bands : list[Band]
        The bands.
    """
    whiten = whiten or {}
    out = []
    for name, cfg in cfgs.items():
        cfg = dict(cfg, whiten=whiten.get(name))
        if not splits:
            cfg.pop("splits")
        out.append(Band.from_config(name, cfg, str(root)))
    return out


def _settings(**kwargs) -> Settings:
    """Settings for the synthetic tile with the explicit background tiles, overridden by `kwargs`."""
    cfg = {"width": WIDTH, "background": [{"ra": r, "dec": d} for r, d in BACKGROUND]}
    return Settings.from_config(cfg | kwargs, *CENTRE)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory) -> tuple[Path, dict]:
    """The synthetic maps, written once."""
    root = tmp_path_factory.mktemp("cov_maps")
    return root, write_inputs(root)


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    """Largest difference relative to the largest value of `b`."""
    return float(np.abs(a - b).max() / np.abs(b).max())


@pytest.mark.parametrize("name", list(OPTION_SETS))
def test_matches_original_pipeline(inputs, name: str) -> None:
    """With the options it keeps as they were, the port reproduces the original pipeline's bundle."""
    root, cfgs = inputs
    _, witch_options, whiten = OPTION_SETS[name]
    out = make_covariance(
        _bands(root, cfgs, whiten), _settings(units="Jy/sr", **witch_options)
    )
    with np.load(REFERENCE / f"{name}.npz") as ref:
        for key in ("cov", "signal_cov", "noise_cov"):
            assert _rel(out[key], ref[key]) < 1e-12, key
        np.testing.assert_allclose(out["flux_factor"], ref["flux_factor"], rtol=1e-12)
        for key in ("shape", "window", "labels"):
            np.testing.assert_array_equal(out[key], ref[key])
        assert str(out["wcs_header"]) == str(ref["wcs_header"])


def test_flux_factor() -> None:
    """The passband conversions are those in the A3016-3017 bundle of the original pipeline."""
    np.testing.assert_allclose(flux_factor("pa5", 98), 230.42264792, rtol=1e-9)
    np.testing.assert_allclose(flux_factor("pa4", "150"), 392.2505399, rtol=1e-9)
    with pytest.raises(FileNotFoundError, match="pa9_f090"):
        flux_factor("pa9", 90)


def test_splits_only_change_the_split(inputs) -> None:
    """The total is the coadd cross power: without splits cov is unchanged and noise_cov is 0."""
    root, cfgs = inputs
    with_splits = make_covariance(_bands(root, cfgs), _settings(apod_pix=8))
    without = make_covariance(_bands(root, cfgs, splits=False), _settings(apod_pix=8))
    assert _rel(without["cov"], with_splits["cov"]) < 1e-12
    assert np.all(without["noise_cov"] == 0)
    total = with_splits["signal_cov"] + with_splits["noise_cov"]
    assert _rel(without["signal_cov"], total) < 1e-12
    assert np.abs(with_splits["noise_cov"]).max() > 0


def test_map_units_and_noise_model(inputs) -> None:
    """In map units the flux factors are 1 and a saved bundle drives `NoiseMapCov` directly."""
    root, cfgs = inputs
    bands = _bands(root, cfgs)
    jy = make_covariance(bands, _settings(apod_pix=8, units="Jy/sr"))
    uk = make_covariance(bands, _settings(apod_pix=8))
    np.testing.assert_array_equal(uk["flux_factor"], 1.0)
    assert str(uk["map_units"]) == "uK"
    ff = jy["flux_factor"]
    np.testing.assert_allclose(
        jy["cov"], uk["cov"] * np.multiply.outer(ff, ff)[..., None, None], rtol=1e-12
    )
    path = root / "bundle_uk.npz"
    save_bundle(path, uk)
    shape = tuple(int(s) for s in uk["shape"])[::-1]
    noise = NoiseMapCov.compute(
        (jnp.zeros(shape),) * 2, str(path), ["act_f150", "act_f090"], mean_sigma=0.0
    )
    assert noise.kernel.shape[:2] == (2, 2)


def test_region_weight_is_normalised(tmp_path: Path) -> None:
    """Region weights average the tiles: with equal depths they give the plain mean, not 1/N of it."""
    cfgs = write_inputs(tmp_path, flat_depth=True)
    bands = _bands(tmp_path, cfgs)
    plain = make_covariance(bands, _settings(apod_pix=8, smooth_total_pix=0.0))
    weighted = make_covariance(
        bands, _settings(apod_pix=8, smooth_total_pix=0.0, apply_region_weight=True)
    )
    for key in ("cov", "signal_cov", "noise_cov"):
        assert _rel(weighted[key], plain[key]) < 1e-10, key


def test_scale_noise_by_depth(tmp_path: Path) -> None:
    """The noise of each pair is scaled by the depth of the cluster tile, the signal and KS test are not."""
    bands = _bands(tmp_path, write_inputs(tmp_path, flat_depth=True))
    settings = _settings(apod_pix=8, smooth_total_pix=0.0)
    plain = make_covariance(bands, settings)
    same = make_covariance(bands, replace(settings, scale_noise_by_depth=True))
    assert _rel(same["cov"], plain["cov"]) < 1e-12  # equal depths: no change
    # Make the cluster tile of one band 4 times deeper according to its weights
    layout = Layout.from_bundle(plain)
    y, x = (n // 2 for n in SHAPE)
    half = layout.cluster[0][0] // 2 + 2
    with fits.open(bands[0].ivar, mode="update") as f:
        f[0].data[..., y - half : y + half + 1, x - half : x + half + 1] *= 4
    out = make_covariance(bands, replace(settings, scale_noise_by_depth=True))
    factor = np.ones((len(bands),) * 2)
    factor[0] *= 0.5
    factor[:, 0] *= 0.5
    expected = plain["noise_cov"] * factor[..., None, None]
    assert _rel(out["noise_cov"], expected) < 1e-6  # float32 weights
    assert _rel(out["signal_cov"], plain["signal_cov"]) < 1e-12
    assert _rel(out["cov"], plain["signal_cov"] + expected) < 1e-6
    np.testing.assert_array_equal(out["ks_pvalue"], plain["ks_pvalue"])
    with pytest.raises(ValueError, match="needs splits"):
        make_covariance(
            [replace(b, splits=()) for b in bands],
            replace(settings, scale_noise_by_depth=True),
        )
    with pytest.raises(ValueError, match="scale_noise_by_depth"):
        _settings(scale_noise_by_depth=True, use_cluster_only_for_noise=True)


def test_cluster_chi2(inputs) -> None:
    """It is the direct d^H C^-1 d, scales as 1 / C, ignores the units and counts invalid modes."""
    root, cfgs = inputs
    bands = _bands(root, cfgs)
    bundle = make_covariance(bands, _settings(apod_pix=8))
    edges = [2000.0, 8000.0, 20_000.0]
    chi2, invalid = cluster_chi2(bands, bundle, edges)
    layout, window = Layout.from_bundle(bundle), bundle["window"]
    maps = np.array([read_tile(b.map, layout.cluster) for b in bands])
    ft = np.fft.fft2(maps * window) / np.sqrt(np.mean(window**2))
    inv = np.linalg.inv(np.moveaxis(bundle["cov"], (0, 1), (-2, -1)))
    direct = np.einsum("ayx,yxab,byx->yx", ft.conj(), inv, ft).real / len(bands)
    ell = enmap.modlmap(*layout.cluster)
    np.testing.assert_allclose(chi2, sp.ring_mean(direct, ell, np.array(edges)))
    np.testing.assert_array_equal(invalid, 0)
    jy = make_covariance(bands, _settings(apod_pix=8, units="Jy/sr"))
    np.testing.assert_allclose(cluster_chi2(bands, jy, edges)[0], chi2)
    double = cluster_chi2(bands, bundle | {"cov": 2 * bundle["cov"]}, edges)[0]
    np.testing.assert_allclose(double, chi2 / 2)
    bad = cluster_chi2(bands, bundle | {"cov": -bundle["cov"]}, edges)
    assert np.isnan(bad[0]).all() and np.all(bad[1] == 1)


def test_noise_and_signal_smoothing_keep_symmetry(inputs) -> None:
    """Smoothing the noise and signal wraps around the FFT grid, so C(-k) = conj C(k) still holds."""
    root, cfgs = inputs
    out = make_covariance(
        _bands(root, cfgs),
        _settings(apod_pix=8, smooth_noise_pix=1.25, smooth_signal_pix=1.25),
    )
    for key in ("cov", "signal_cov", "noise_cov"):
        passed, report = check_covariance(key, out[key], require_pd=key == "cov")
        assert passed, report


def test_smoothing_methods() -> None:
    """A white spectrum is unchanged by both methods; the relative one keeps a power law, the direct one blurs it."""
    ny, nx = 41, 41
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    ell = 1e4 * np.hypot(kx, ky)
    white = {("a", "a"): np.full((ny, nx), 3.0 + 0j)}
    for method in ("relative", "direct"):
        np.testing.assert_allclose(
            sp.smooth_spectra(white, ell, 1.5, method)[("a", "a")], 3.0
        )
    law = np.where(ell > 0, (np.maximum(ell, 1.0) / 1e3) ** -3, 1e9) + 0j
    err = {}
    for method in ("relative", "direct"):
        smoothed = sp.smooth_spectra({("a", "a"): law}, ell, 1.5, method)[("a", "a")]
        err[method] = np.abs(smoothed / law - 1)
    high = ell > 1e3
    assert err["relative"][ell > 0].max() < err["direct"][ell > 0].max() / 5
    assert err["relative"][high].max() < 0.05 < err["direct"][high].max()
    with pytest.raises(ValueError, match="smoothing method"):
        sp.smooth_spectra({("a", "a"): law}, ell, 1.0, "boxcar")


def test_auto_background(tmp_path: Path) -> None:
    """Automatic tiles are the 8 neighbours, labelled by compass direction, minus excluded and unobserved ones."""
    cfgs = write_inputs(tmp_path)
    bands = _bands(tmp_path, cfgs, splits=False)
    out = make_covariance(
        bands, Settings.from_config({"width": WIDTH, "apod_pix": 8}, *CENTRE)
    )
    labels = list(out["background_labels"])
    assert sorted(labels) == sorted(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    centres = dict(zip(labels, out["background"]))
    assert centres["E"][0] > CENTRE[0] > centres["W"][0]
    assert centres["N"][1] > CENTRE[1] > centres["S"][1]
    # Zero the ivar of one band north of the tiles: the northern row is dropped
    ivar = tmp_path / cfgs["act_f150"]["ivar"]
    with fits.open(ivar, mode="update") as f:
        f[0].data[SHAPE[0] // 2 + 20 :] = 0
    out = make_covariance(
        bands,
        Settings.from_config(
            {"width": WIDTH, "apod_pix": 8, "exclude": ["W"]}, *CENTRE
        ),
    )
    assert sorted(out["background_labels"]) == sorted(["E", "SE", "S", "SW"])
    with pytest.raises(ValueError, match="Unknown background"):
        make_covariance(
            bands, Settings.from_config({"width": WIDTH, "exclude": ["X"]}, *CENTRE)
        )


def _red_power(shape: tuple[int, int]) -> np.ndarray:
    """
    Per-pixel power of two bands sharing a red sky with independent white noise.

    Parameters
    ----------
    shape : tuple[int, int]
        Tile `(ny, nx)`.

    Returns
    -------
    power : np.ndarray
        `(ny, nx, 2, 2)` power at each mode.
    """
    ky = np.fft.fftfreq(shape[0])[:, None]
    kx = np.fft.fftfreq(shape[1])[None, :]
    sky = 1 / (kx**2 + ky**2 + 1e-3) ** 1.5
    amp, noise = np.array([1.0, 0.7]), np.array([3.0, 5.0])
    return sky[..., None, None] * np.outer(amp, amp) + np.diag(noise**2)


def test_filter_decorrelates() -> None:
    """Filtered Gaussian tiles with a red, correlated sky have unit variance, uncorrelated pixels and bands."""
    shape = (64, 64)
    power = _red_power(shape)
    white = np.random.default_rng(1).standard_normal((8, 2, *shape))
    ft = np.einsum("yxab,nbyx->nayx", np.linalg.cholesky(power), np.fft.fft2(white))
    maps = np.fft.ifft2(ft).real
    cov = np.moveaxis(power * np.prod(shape), (-2, -1), (0, 1))  # bundle convention
    root = inverse_sqrt(cov)
    filtered = np.array([filter_tile(m, np.ones(shape), root) for m in maps])

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(a * b) / np.sqrt(np.mean(a * a) * np.mean(b * b)))

    assert corr(maps[:, 0], np.roll(maps[:, 0], 1, -1)) > 0.5
    assert abs(corr(maps[:, 0], maps[:, 1])) > 0.5
    np.testing.assert_allclose(filtered.var(axis=(0, 2, 3)), 1, rtol=0.03)
    for band in range(2):
        f = filtered[:, band]
        assert abs(corr(f, np.roll(f, 1, -1))) < 0.03
        assert abs(corr(f, np.roll(f, 1, -2))) < 0.03
    assert abs(corr(filtered[:, 0], filtered[:, 1])) < 0.03
    assert root.shape == (*shape, 2, 2)


def test_ks_null_is_uniform() -> None:
    """The statistic is scipy's, and with estimated mean and scale the p-values are uniform for Gaussian pixels."""
    x = np.random.default_rng(0).standard_normal(2500)
    reference = stats.kstest((x - x.mean()) / x.std(), "norm").statistic
    np.testing.assert_allclose(_ks_statistic(x), reference)
    shape = (20, 20)
    identity = np.broadcast_to(np.eye(1), (*shape, 1, 1)).copy()
    rng = np.random.default_rng(2)
    maps = 3 + 2 * rng.standard_normal((300, 1, *shape))
    p = np.array([ks_pvalues(m, np.ones(shape), identity)[0] for m in maps])
    assert 0.02 < np.mean(p < 0.05) < 0.09
    assert 0.4 < np.median(p) < 0.6
    assert p.min() >= 1 / 1001


def test_ks_selection(tmp_path: Path) -> None:
    """Gaussian tiles with a red sky pass the filtered test; `ks_min_p` drops a tile with a bright source."""
    cfgs = write_inputs(tmp_path)
    bands = _bands(tmp_path, cfgs, splits=False)
    out = make_covariance(bands, _settings(apod_pix=4))
    assert out["ks_pvalue"].shape == (len(BACKGROUND) + 1, len(bands))
    assert np.all(out["ks_pvalue"] > 0.01)
    # A bright source in the first background tile of one band
    with fits.open(tmp_path / cfgs["act_f090"]["map"], mode="update") as f:
        hdr = f[0].header
        x = round(BACKGROUND[0][0] / hdr["CDELT1"] + hdr["CRPIX1"] - 1)
        y = round(BACKGROUND[0][1] / hdr["CDELT2"] + hdr["CRPIX2"] - 1)
        f[0].data[y - 1 : y + 2, x - 1 : x + 2] += 1e4
    out = make_covariance(bands, _settings(apod_pix=4, ks_min_p=1e-3))
    np.testing.assert_array_equal(out["background_used"], [False, True, True, True])
    np.testing.assert_allclose(out["background"], BACKGROUND, atol=0.01)
    # The covariance is estimated again from the tiles that pass
    kept = make_covariance(
        bands, replace(_settings(apod_pix=4), background=BACKGROUND[1:])
    )
    assert _rel(out["cov"], kept["cov"]) < 1e-12


def test_layout(inputs) -> None:
    """The layout made before a covariance is the bundle's, for automatic and listed tiles."""
    root, cfgs = inputs
    bands = _bands(root, cfgs, splits=False)[:2]
    auto = Settings.from_config(
        {"width": WIDTH, "apod_pix": 4, "exclude": ["E"]}, *CENTRE
    )
    for settings in (auto, _settings(apod_pix=4)):
        layout = tile_layout(bands, settings)
        read = Layout.from_bundle(make_covariance(bands, settings))
        assert read.labels == layout.labels
        np.testing.assert_allclose(read.centres, layout.centres, rtol=1e-12)
        for a, b in zip(read.tiles, layout.tiles):
            np.testing.assert_array_equal(
                read_tile(bands[0].map, a), read_tile(bands[0].map, b)
            )
    assert "E" not in tile_layout(bands, auto).labels


def test_tile_spectra(inputs) -> None:
    """The binned tile spectra average to the bundle's unsmoothed total and noise."""
    root, cfgs = inputs
    bands = _bands(root, cfgs)
    bundle = make_covariance(bands, _settings(apod_pix=4, smooth_total_pix=0.0))
    dl, lmax = 1500.0, 20_000.0
    out = tile_spectra(bands, bundle, dl, lmax)
    ell = enmap.modlmap(*Layout.from_bundle(bundle).cluster)
    edges = np.arange(0, lmax + dl, dl)

    def binned(key: str, i: int, j: int) -> np.ndarray:
        mean = sp.ring_mean(np.real(bundle[key][i, j]), ell, edges)
        return mean[np.isfinite(mean)]

    for i in range(len(bands)):
        np.testing.assert_allclose(
            out["noise"][:-1, i].mean(0), binned("noise_cov", i, i), rtol=1e-10
        )
        for j in range(len(bands)):
            total = out["total"][:-1, i, j].mean(0)
            scale = np.abs(binned("cov", i, i)).max()
            np.testing.assert_allclose(total, binned("cov", i, j), atol=1e-10 * scale)
    no_splits = tile_spectra(_bands(root, cfgs, splits=False), bundle, dl, lmax)
    assert np.isnan(no_splits["noise"]).all()


def test_ring_mean() -> None:
    """Bins average their modes, k = 0 is ignored and empty bins are NaN."""
    ell = np.array([[0.0, 1.0], [1.5, 3.2]])
    values = np.array([[100.0, 2.0], [4.0, 7.0]])
    np.testing.assert_array_equal(
        sp.ring_mean(values, ell, np.arange(5.0)), [np.nan, 3.0, np.nan, 7.0]
    )


def test_plots(inputs, tmp_path: Path) -> None:
    """Every diagnostic plot is drawn, for automatic and listed tiles and a saved bundle."""
    root, cfgs = inputs
    bands = _bands(root, cfgs)
    auto = Settings.from_config(
        {"width": WIDTH, "apod_pix": 4, "exclude": ["E"]}, *CENTRE
    )
    for settings in (auto, _settings(apod_pix=4)):
        path = tmp_path / "bundle.npz"
        save_bundle(path, make_covariance(bands, settings))
        with np.load(path) as bundle:
            layout = Layout.from_bundle(bundle)
            figures = [
                plot_footprint(bands[0].map, layout, pad=0.1),
                plot_stamps({b.name: b.map for b in bands}, layout, {"act_f090": 2}, 1),
                plot_passbands(bands),
                plot_beams({"a": (np.arange(1, 9), np.ones(8))}),
                plot_tiles(bands[:2], bundle),
                plot_covariance(bands, bundle, dl=1500),
                plot_covariance(bands[:1], bundle, dl=1500),
                plot_modes(bands, bundle, "act_f150"),
            ]
        for fig in figures:
            fig.canvas.draw()
            plt.close(fig)


def test_settings_and_noise_pairs(inputs) -> None:
    """Config validation, and which pairs get a split noise estimate."""
    with pytest.raises(KeyError, match="smooth_total"):
        Settings.from_config({"smooth_total": 1}, *CENTRE)
    with pytest.raises(ValueError, match="noise_type"):
        Settings.from_config({"noise_type": "both"}, *CENTRE)
    assert Settings.from_config({}, *CENTRE).background is None
    assert Settings.from_config({"exclude": "NE"}, *CENTRE).exclude == ("NE",)
    with pytest.raises(ValueError, match="automatic background"):
        _settings(exclude=["E"])
    root, cfgs = inputs
    act90, act150, planck = _bands(root, cfgs)
    assert noise_enabled(act90, act150, "inst")
    assert not noise_enabled(act90, planck, "inst")
    assert noise_enabled(act90, planck, "all")
    assert not noise_enabled(act90, act150, "array")
    with pytest.raises(ValueError, match="one split"):
        replace(act150, splits=act150.splits[:1])
    with pytest.raises(ValueError, match="same number of splits"):
        noise_enabled(act90, replace(act150, splits=act150.splits[:2]), "all")


def test_reusable(inputs, tmp_path: Path) -> None:
    """A saved bundle is reused only for the same settings and unchanged input files."""
    root, cfgs = inputs
    bands = _bands(root, cfgs, splits=False)
    settings = _settings(apod_pix=8)
    path = tmp_path / "covariances.npz"
    assert not reusable(path, bands, settings)
    save_bundle(path, make_covariance(bands, settings))
    assert reusable(path, bands, settings)
    assert not reusable(path, bands, replace(settings, smooth_total_pix=2.0))
    st = os.stat(bands[0].map)
    os.utime(bands[0].map, ns=(st.st_atime_ns, st.st_mtime_ns + 1))
    assert not reusable(path, bands, settings)


A3016_INPUTS = Path(
    "~/dev/Noise-Covariance-Modification-for-WITCH/ACT_splits+coadds"
).expanduser()
A3016_BUNDLE = Path("~/outputs/noise_cov_A3016-3017/covariances.npz").expanduser()


@pytest.mark.skipif(
    not (A3016_INPUTS.exists() and A3016_BUNDLE.exists()),
    reason="A3016-3017 data not here",
)
def test_matches_original_a3016() -> None:
    """The port reproduces the original pipeline's A3016-3017 bundle from the ACT DR6 cutouts."""

    def band(name: str, array: str, freq: int, tag: str) -> Band:
        pre = f"{array}_{tag}/act_cut_cmb_night_{array}_{tag}_3pass_4way"
        cfg = {
            "map": f"{pre}_coadd_map_srcfree.fits",
            "ivar": f"{pre}_coadd_ivar.fits",
            "splits": [
                {
                    "map": f"{pre}_set{k}_map_srcfree.fits",
                    "ivar": f"{pre}_set{k}_ivar.fits",
                }
                for k in range(4)
            ],
            "instrument": "act",
            "array": array,
            "freq": freq,
            "scan": "dr6v2",
        }
        return Band.from_config(name, cfg, str(A3016_INPUTS))

    bands = [band("act_f090", "pa5", 98, "f090"), band("act_f150", "pa4", 150, "f150")]
    background = [
        {"ra": ra, "dec": dec} for ra in (34.292, 38.392) for dec in (-40.983, -43.033)
    ]
    cfg = {"width": 2.0, "background": background, "apod_pix": 20, "units": "Jy/sr"}
    out = make_covariance(bands, Settings.from_config(cfg, 36.342, -42.008))
    with np.load(A3016_BUNDLE) as ref:
        for key in ("cov", "signal_cov", "noise_cov"):
            assert _rel(out[key], ref[key]) < 1e-12, key
        np.testing.assert_allclose(out["flux_factor"], ref["flux_factor"], rtol=1e-12)
        for key in ("shape", "window", "labels", "datasets"):
            np.testing.assert_array_equal(out[key], ref[key])
        assert str(out["wcs_header"]) == str(ref["wcs_header"])

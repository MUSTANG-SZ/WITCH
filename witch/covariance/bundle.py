"""
Make, save, check and reuse covariance bundles: the total covariance of every pair of bands on a
cluster tile, estimated from background tiles of the same maps.
"""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from pixell import enmap
from scipy.stats import norm
from typing_extensions import Self

from . import geometry as geo
from . import spectra as sp
from .bandpass import flux_factor

FFT_CONVENTION = (
    "P_ab = F(a * window) * conj(F(b * window)) / mean(window**2), where F is "
    "numpy.fft.fft2 with the default unnormalised forward transform. Each array "
    "is (ny, nx) in numpy FFT order, with zero frequency at [0, 0] and no fftshift. "
    "For white noise with pixel variance s2, P = s2 * ny * nx. "
    "cov[i, j] pairs datasets[i] with datasets[j], and cov[j, i] = conj(cov[i, j])."
)
NOISE_TYPES = ("all", "inst", "array", "array_freq")


@dataclass(frozen=True)
class Band:
    """
    One band (dataset) of the covariance.

    Attributes
    ----------
    name : str
        Name of the band, used as its entry in the bundle's `datasets`.
    map : str
        Coadd map. It must cover the cluster tile and every background tile.
    ivar : str
        Inverse variance of the coadd.
    splits : tuple[tuple[str, str], ...]
        `(map, ivar)` of each split. With at least two, the noise of pairs enabled by
        `noise_type` is estimated from them; it only enters `cov` through options that treat
        noise and signal separately, since the total is the coadd cross power.
    instrument, array : str | None
        Labels used by `Settings.noise_type`, and `array` with `freq` for the Jy/sr conversion.
    freq : float | None
        Frequency in GHz as in the passband file names (e.g. 98 for pa5 f090).
    scan : str | None
        Scan label, only for the bundle's `labels`.
    whiten : tuple[float, ...] | None
        `(lmin, lmax)` or `(lmin, lmax, lstart)` to whiten this band's auto spectrum, see
        `spectra.whiten`. None leaves it as it is.
    """

    name: str
    map: str
    ivar: str
    splits: tuple[tuple[str, str], ...] = ()
    instrument: str | None = None
    array: str | None = None
    freq: float | None = None
    scan: str | None = None
    whiten: tuple[float, ...] | None = None

    @classmethod
    def from_config(cls, name: str, cfg: Mapping[str, Any], root: str = "") -> Self:
        """
        Make a band from its config, `datasets.<dataset>.bands.<name>`.

        Parameters
        ----------
        name : str
            Name of the band.
        cfg : Mapping[str, Any]
            Its config: `map`, `ivar`, and optionally `splits` (a list of `{map, ivar}`),
            `instrument`, `array`, `freq`, `scan` and `whiten`. Other keys are ignored.
        root : str, default: ""
            Directory that relative paths are relative to.

        Returns
        -------
        band : Band
            The band.
        """

        def path(p: str) -> str:
            return os.path.join(root, os.path.expanduser(p))

        splits = tuple(
            (path(s["map"]), path(s["ivar"])) for s in cfg.get("splits") or []
        )
        whiten = cfg.get("whiten")
        return cls(
            name,
            path(cfg["map"]),
            path(cfg["ivar"]),
            splits,
            cfg.get("instrument"),
            cfg.get("array"),
            None if cfg.get("freq") is None else float(cfg["freq"]),
            cfg.get("scan"),
            None if whiten is None else tuple(float(w) for w in whiten),
        )

    def __post_init__(self) -> None:
        if len(self.splits) == 1:
            raise ValueError(
                f"Band {self.name} has one split: give none or at least two"
            )

    @property
    def label(self) -> str:
        """
        Label of the band in the bundle: `<freq>_<array>_<instrument>_<scan>` when all four are
        set (as the original pipeline wrote them), otherwise the name.
        """
        parts = (self.freq, self.array, self.instrument, self.scan)
        if any(p is None for p in parts):
            return self.name
        return f"{int(self.freq)}_{self.array}_{self.instrument}_{self.scan}"


@dataclass(frozen=True)
class Settings:
    """
    How the covariance is estimated, `datasets.<dataset>.covariance` in a config.

    Attributes
    ----------
    ra, dec : float
        Centre of the cluster tile in degrees.
    width : float
        Width of the cluster tile along RA and Dec in coordinate degrees, trimmed to an odd
        number of pixels on each axis. Every tile has this shape.
    background : tuple[tuple[float, float], ...] | None
        `(ra, dec)` centre of each background tile in degrees. None places them automatically,
        see `geometry.auto_background`.
    exclude : tuple[str, ...]
        Compass labels of automatic tiles to drop (e.g. "E").
    gap : int
        Pixels between automatic tiles.
    apod_pix : int
        Cosine taper width per edge in pixels, capped at a quarter of the shorter tile axis.
    smooth_method : str
        "relative" or "direct", see `spectra.smooth_spectra`.
    smooth_total_pix : float
        Gaussian width in Fourier pixels for the total covariance, 0 for none.
    smooth_noise_pix, smooth_signal_pix : float
        The same for the noise and signal estimates, before they are summed.
    rad_avg_noise, rad_avg_signal, rad_avg_total : bool
        Replace the noise, signal or total spectra by their radial averages.
    rad_avg_bsize : float
        Multipole bin width of the radial averages.
    noise_type : str
        Pairs that get a noise estimate from splits: "all", "inst" (same instrument), "array"
        or "array_freq". Other pairs have noise 0 and signal equal to the total.
    apply_region_weight : bool
        Average the background tiles weighted by the pixel mean of
        `ivar_a ivar_b / (sum ivar_a sum ivar_b)`, normalised to sum to one.
    use_cluster_only_for_noise : bool
        Use the cluster tile's own noise estimate rather than the background mean. One tile is
        a noisy estimate, so this needs more smoothing than the default.
    scale_noise_by_depth : bool
        Scale the background mean noise of each pair of bands `a, b` to the depth of the cluster
        tile, by `sqrt(g_a g_b)` with `g` the ratio of the mean of `1 / ivar` on the cluster tile to
        that on the background tiles. For maps much deeper or shallower on the cluster than
        around it. Needs splits for every band, since only the noise is scaled.
    units : str
        "map" keeps the maps' units. "Jy/sr" converts with each band's passband (needs `array`
        and `freq`), like the original pipeline.
    ks_min_p : float | None
        Drop background tiles where any band fails the KS normality test (`ks_pvalues`) with a
        p-value below this; the covariance is then estimated again without them. None only
        reports the p-values. The test finds bright sources and artefacts. It misses excess
        power in few modes, such as large-scale dust, and extended clusters: look at the tiles
        with `plots.plot_tiles` and drop those by hand with `exclude`.
    """

    ra: float
    dec: float
    width: float = 2.0
    background: tuple[tuple[float, float], ...] | None = None
    exclude: tuple[str, ...] = ()
    gap: int = 0
    apod_pix: int = 20
    smooth_method: str = "relative"
    smooth_total_pix: float = 1.25
    smooth_noise_pix: float = 0.0
    smooth_signal_pix: float = 0.0
    rad_avg_noise: bool = False
    rad_avg_signal: bool = False
    rad_avg_total: bool = False
    rad_avg_bsize: float = 200.0
    noise_type: str = "inst"
    apply_region_weight: bool = False
    use_cluster_only_for_noise: bool = False
    scale_noise_by_depth: bool = False
    units: str = "map"
    ks_min_p: float | None = None

    def __post_init__(self) -> None:
        if self.noise_type not in NOISE_TYPES:
            raise ValueError(
                f"noise_type must be one of {NOISE_TYPES}, got {self.noise_type}"
            )
        if self.units not in ("map", "Jy/sr"):
            raise ValueError(f"units must be 'map' or 'Jy/sr', got {self.units}")
        if self.use_cluster_only_for_noise and self.scale_noise_by_depth:
            raise ValueError(
                "use_cluster_only_for_noise already has the depth of the cluster tile, "
                "don't set scale_noise_by_depth too"
            )
        if self.background is not None and self.exclude:
            raise ValueError(
                "exclude only applies to automatic background tiles, "
                "remove the tile from the background list instead"
            )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], ra: float, dec: float) -> Self:
        """
        Make the settings from a `covariance` config section.

        Parameters
        ----------
        cfg : Mapping[str, Any]
            The section. `background` is "auto" (the default) or a list of `{ra, dec}`;
            `ra` and `dec` override the defaults below; other keys are the attributes.
        ra, dec : float
            Default cluster centre in degrees, e.g. the fit's `coords.x0` and `y0`.

        Returns
        -------
        settings : Settings
            The settings.

        Raises
        ------
        KeyError
            For an unknown key.
        """
        cfg = dict(cfg)
        unknown = set(cfg) - {f.name for f in fields(cls)}
        if unknown:
            raise KeyError(f"Unknown covariance settings {sorted(unknown)}")
        background = cfg.pop("background", "auto")
        if background != "auto":
            background = tuple((float(b["ra"]), float(b["dec"])) for b in background)
        else:
            background = None
        exclude = cfg.get("exclude") or ()
        cfg["exclude"] = (exclude,) if isinstance(exclude, str) else tuple(exclude)
        return cls(**({"ra": ra, "dec": dec} | cfg), background=background)


def noise_enabled(a: Band, b: Band, noise_type: str) -> bool:
    """
    Whether a pair of bands gets a noise estimate from its splits.

    Parameters
    ----------
    a, b : Band
        The bands.
    noise_type : str
        See `Settings.noise_type`.

    Returns
    -------
    enabled : bool
        True if `noise_type` pairs them and both have splits.

    Raises
    ------
    ValueError
        If an enabled pair has different numbers of splits.
    """
    same = {
        "all": True,
        "inst": a.instrument == b.instrument,
        "array": a.array == b.array,
        "array_freq": a.array == b.array and a.freq == b.freq,
    }[noise_type]
    if not (same and a.splits and b.splits):
        return False
    if len(a.splits) != len(b.splits):
        raise ValueError(
            f"Noise covariance between {a.name} and {b.name} needs the same number of splits, "
            f"got {len(a.splits)} and {len(b.splits)}. Split k must hold the same data in both."
        )
    return True


@dataclass
class _Tiles:
    """
    The tiles of one band.

    Attributes
    ----------
    coadd, ivar : list[np.ndarray]
        Coadd and its inverse variance on each tile.
    residuals : list[np.ndarray] | None
        Weighted split residuals on each tile, see `spectra.split_residuals`, None without splits.
    """

    coadd: list[np.ndarray]
    ivar: list[np.ndarray]
    residuals: list[np.ndarray] | None = field(default=None)


def _read_tiles(band: Band, geometries: Sequence[geo.Geometry]) -> _Tiles:
    """
    Read a band's coadd, inverse variance and split residuals on every tile.

    Parameters
    ----------
    band : Band
        The band.
    geometries : Sequence[geo.Geometry]
        The tiles.

    Returns
    -------
    tiles : _Tiles
        The tiles, in map units.
    """
    tiles = _Tiles(
        [np.asarray(geo.read_tile(band.map, g)) for g in geometries],
        [np.asarray(geo.read_tile(band.ivar, g)) for g in geometries],
    )
    if len(band.splits) >= 2:
        tiles.residuals = []
        for i, g in enumerate(geometries):
            maps = np.array([geo.read_tile(m, g) for m, _ in band.splits])
            ivars = np.array([geo.read_tile(v, g) for _, v in band.splits])
            dof = sp.split_degrees_of_freedom(ivars, band.map, i)
            tiles.residuals.append(sp.split_residuals(maps, ivars, tiles.coadd[i], dof))
    return tiles


def inverse_sqrt(cov: np.ndarray) -> np.ndarray:
    """
    Hermitian inverse square root of the covariance at each mode, zero at k = 0 and on modes
    that are not positive definite.

    Parameters
    ----------
    cov : np.ndarray
        `(n, n, ny, nx)` covariance in the bundle convention.

    Returns
    -------
    root : np.ndarray
        `(ny, nx, n, n)` matrices `C(k)^-1/2`.
    """
    eigval, eigvec = np.linalg.eigh(np.moveaxis(cov, (0, 1), (-2, -1)))
    scale = np.divide(
        1, np.sqrt(np.abs(eigval)), out=np.zeros_like(eigval), where=eigval > 0
    )
    root = (eigvec * scale[..., None, :]) @ np.conj(np.swapaxes(eigvec, -1, -2))
    root[0, 0] = 0
    return root


def filter_tile(maps: np.ndarray, window: np.ndarray, root: np.ndarray) -> np.ndarray:
    """
    Filter windowed tiles by `C(k)^-1/2` jointly across bands, the square-root noise filter of
    `NoiseMapCov` applied in pixel space. If the tiles are Gaussian with covariance C, the
    untapered pixels of the result are independent with unit variance (away from the taper,
    where the filter only sees untapered pixels).

    Parameters
    ----------
    maps : np.ndarray
        `(n, ny, nx)` tile of each band.
    window : np.ndarray
        The tile window.
    root : np.ndarray
        `(ny, nx, n, n)` from `inverse_sqrt`.

    Returns
    -------
    filtered : np.ndarray
        `(n, ny, nx)` filtered tiles.
    """
    ft = np.fft.fft2(maps * window, axes=(-2, -1))
    out = np.fft.ifft2(np.einsum("yxab,byx->ayx", root, ft), axes=(-2, -1)).real
    return out * np.sqrt(window.size)


def _ks_statistic(x: np.ndarray) -> np.ndarray:
    """
    KS distance between the standardised samples along the last axis and N(0, 1).

    Parameters
    ----------
    x : np.ndarray
        Samples, `(..., npix)`.

    Returns
    -------
    d : np.ndarray
        The distance for each sample set.
    """
    x = np.sort((x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True), axis=-1)
    n = x.shape[-1]
    i = np.arange(1, n + 1)
    cdf = norm.cdf(x)
    return np.maximum((i / n - cdf).max(-1), (cdf - (i - 1) / n).max(-1))


@lru_cache
def _ks_null(npix: int, nsim: int = 1000, seed: int = 0) -> np.ndarray:
    """
    Null distribution of `_ks_statistic` for `npix` independent Gaussian values. The mean and
    scale are estimated (the Lilliefors test), so the standard KS table would give p-values
    that are far too high.

    Parameters
    ----------
    npix : int
        Number of values.
    nsim : int, default: 1000
        Number of simulations.
    seed : int, default: 0
        Random seed.

    Returns
    -------
    d : np.ndarray
        Sorted simulated distances.
    """
    rng = np.random.default_rng(seed)
    chunk = max(1, 5_000_000 // npix)
    d = [
        _ks_statistic(rng.standard_normal((min(chunk, nsim - i), npix)))
        for i in range(0, nsim, chunk)
    ]
    return np.sort(np.concatenate(d))


def ks_pvalues(maps: np.ndarray, window: np.ndarray, root: np.ndarray) -> np.ndarray:
    """
    KS normality test of the untapered pixels of each band of a tile after `filter_tile`.
    Without the filter the test is invalid on CMB maps: their pixels are correlated, so
    Gaussian fields fail it almost always.

    Parameters
    ----------
    maps : np.ndarray
        `(n, ny, nx)` tile of each band.
    window : np.ndarray
        The tile window, its pixels equal to 1 are tested.
    root : np.ndarray
        `(ny, nx, n, n)` from `inverse_sqrt`.

    Returns
    -------
    pvalues : np.ndarray
        `(n,)` p-values, at least `1 / 1001` from the simulated null.
    """
    values = filter_tile(maps, window, root)[:, window >= 1]
    null = _ks_null(values.shape[-1])
    above = len(null) - np.searchsorted(null, _ks_statistic(values), side="left")
    return (1 + above) / (1 + len(null))


def _tile_mean(values: Sequence[np.ndarray], weights: np.ndarray | None) -> np.ndarray:
    """
    Mean of per-tile spectra, weighted if `weights` is given.

    Parameters
    ----------
    values : Sequence[np.ndarray]
        A spectrum per tile.
    weights : np.ndarray | None
        A weight per tile, normalised here to sum to one.

    Returns
    -------
    mean : np.ndarray
        The mean spectrum.
    """
    if weights is None:
        return np.mean(values, axis=0)
    return np.tensordot(weights / weights.sum(), np.asarray(values), axes=1)


def _estimate(
    bands: Sequence[Band],
    tiles: Mapping[str, _Tiles],
    use: Sequence[int],
    settings: Settings,
    cluster: geo.Geometry,
    window: np.ndarray,
    ell: np.ndarray,
) -> dict[str, dict[tuple[str, str], np.ndarray]]:
    """
    Total, signal and noise spectra of every pair of bands from the chosen background tiles,
    with the radial averages, smoothing and whitening of `settings` applied.

    Parameters
    ----------
    bands : Sequence[Band]
        The bands.
    tiles : Mapping[str, _Tiles]
        The tiles of every band, the cluster tile last.
    use : Sequence[int]
        Indices of the background tiles to average.
    settings : Settings
        The settings.
    cluster : geo.Geometry
        The cluster tile.
    window : np.ndarray
        The tile window.
    ell : np.ndarray
        Multipole of each mode.

    Returns
    -------
    spectra : dict[str, dict[tuple[str, str], np.ndarray]]
        `cov`, `signal_cov` and `noise_cov` by pair of band names, in map units.
    """
    nbg = len(tiles[bands[0].name].coadd) - 1
    noise, signal = {}, {}
    variance = {
        b.name: [np.mean(window**2 / i) for i in tiles[b.name].ivar]
        for b in (bands if settings.scale_noise_by_depth else ())
    }
    for a, b in combinations_with_replacement(bands, 2):
        ta, tb = tiles[a.name], tiles[b.name]
        totals = [
            sp.cross_spectrum(ta.coadd[i], tb.coadd[i], window) for i in range(nbg + 1)
        ]
        if noise_enabled(a, b, settings.noise_type):
            noises = [
                np.sum(
                    [
                        sp.cross_spectrum(ra, rb, window)
                        for ra, rb in zip(ta.residuals[i], tb.residuals[i])
                    ],
                    axis=0,
                )
                for i in range(nbg + 1)
            ]
        else:
            noises = [np.zeros_like(t) for t in totals]
        weights = None
        if settings.apply_region_weight:
            sum_a = np.sum([ta.ivar[i] for i in use], axis=0)
            sum_b = np.sum([tb.ivar[i] for i in use], axis=0)
            weights = np.array(
                [np.mean(ta.ivar[i] * tb.ivar[i] / (sum_a * sum_b)) for i in use]
            )
        signal[a.name, b.name] = _tile_mean(
            [totals[i] - noises[i] for i in use], weights
        )
        noise[a.name, b.name] = (
            noises[-1]
            if settings.use_cluster_only_for_noise
            else _tile_mean([noises[i] for i in use], weights)
        )
        if settings.scale_noise_by_depth:
            ratios = [
                variance[n][-1] / _tile_mean([variance[n][i] for i in use], weights)
                for n in (a.name, b.name)
            ]
            noise[a.name, b.name] = noise[a.name, b.name] * np.sqrt(np.prod(ratios))

    for flag, spec in (
        (settings.rad_avg_noise, noise),
        (settings.rad_avg_signal, signal),
    ):
        if flag:
            for pair in spec:
                spec[pair] = sp.radial_average(
                    spec[pair], cluster, settings.rad_avg_bsize
                )
    noise_s = sp.smooth_spectra(
        noise, ell, settings.smooth_noise_pix, settings.smooth_method
    )
    signal_s = sp.smooth_spectra(
        signal, ell, settings.smooth_signal_pix, settings.smooth_method
    )
    total = {pair: signal_s[pair] + noise_s[pair] for pair in signal_s}
    if settings.rad_avg_total:
        total = {
            p: sp.radial_average(t, cluster, settings.rad_avg_bsize)
            for p, t in total.items()
        }
    total = sp.smooth_spectra(
        total, ell, settings.smooth_total_pix, settings.smooth_method
    )
    for band in bands:
        if band.whiten is not None:
            pair = (band.name, band.name)
            total[pair] = sp.whiten(total[pair], ell, *band.whiten)

    return {"cov": total, "signal_cov": signal_s, "noise_cov": noise_s}


def _stack(
    names: Sequence[str], spectra: Mapping[tuple[str, str], np.ndarray]
) -> np.ndarray:
    """
    Arrange spectra by pair into a Hermitian `(n, n, ny, nx)` array.

    Parameters
    ----------
    names : Sequence[str]
        Band names in order.
    spectra : Mapping[tuple[str, str], np.ndarray]
        A spectrum for each pair `(a, b)` with `a` not after `b`.

    Returns
    -------
    full : np.ndarray
        The array, `full[j, i] = conj(full[i, j])`.
    """
    shape = next(iter(spectra.values())).shape
    full = np.zeros((len(names), len(names)) + shape, dtype=complex)
    for (a, b), spec in spectra.items():
        i, j = names.index(a), names.index(b)
        full[i, j] = spec
        full[j, i] = np.conj(spec)
    return full


def tile_layout(bands: Sequence[Band], settings: Settings) -> geo.Layout:
    """
    Place the cluster and background tiles on the pixel grid of the first band's coadd, without
    estimating anything. Look at them with `plots.plot_footprint` first.

    Parameters
    ----------
    bands : Sequence[Band]
        The bands.
    settings : Settings
        The settings, `ra`, `dec`, `width`, `background`, `exclude` and `gap` are used.

    Returns
    -------
    layout : geo.Layout
        The tiles.

    Raises
    ------
    ValueError
        If a map does not cover the tiles.
    """
    region = geo.make_region(settings.ra, settings.dec, settings.width)
    reference = bands[0].map
    if settings.background is None:
        (cluster,) = geo.covariance_region_geometries(reference, [region])
        background, labels = geo.auto_background(
            cluster, [b.ivar for b in bands], settings.gap, settings.exclude
        )
    else:
        regions = [
            geo.make_region(ra, dec, settings.width) for ra, dec in settings.background
        ]
        *background, cluster = geo.covariance_region_geometries(
            reference, regions + [region]
        )
        labels = [f"{ra:g},{dec:g}" for ra, dec in settings.background]
    layout = geo.Layout(cluster, background, labels)
    for band in bands:
        for f in (band.map, band.ivar, *(p for s in band.splits for p in s)):
            geo.require_covariance_coverage(f, layout.tiles)
    return layout


def tile_spectra(
    bands: Sequence[Band],
    bundle: Mapping[str, Any],
    dl: float = 200.0,
    lmax: float = 12_000.0,
) -> dict[str, np.ndarray]:
    """
    Radially averaged cross spectra of every tile, read again from the maps. They are the
    unsmoothed input of the covariance in map units, for `plots.plot_covariance`.

    Parameters
    ----------
    bands : Sequence[Band]
        The bands the bundle was made from.
    bundle : Mapping[str, Any]
        From `make_covariance` or `numpy.load`, for its tiles and window.
    dl : float, default: 200.0
        Width of the multipole bins. Bins without modes are dropped.
    lmax : float, default: 12_000.0
        Largest multipole.

    Returns
    -------
    spectra : dict[str, np.ndarray]
        `ell`, the mean multipole of the `nbin` bins; `total`, the real part of the coadd cross
        spectra, `(ntile + 1, n, n, nbin)` with the cluster tile last; and `noise`, the noise of
        each band from its splits, `(ntile + 1, n, nbin)`, NaN for bands without splits.
    """
    layout = geo.Layout.from_bundle(bundle)
    window = np.asarray(bundle["window"])
    ell = enmap.modlmap(*layout.cluster)
    edges = np.arange(0, lmax + dl, dl)
    centres = sp.ring_mean(ell, ell, edges)

    def binned(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        power = np.real(sp.cross_spectrum(a, b, window))
        return sp.ring_mean(power, ell, edges)

    n, ntile = len(bands), len(layout.tiles)
    total = np.empty((ntile, n, n, len(centres)))
    noise = np.full((ntile, n, len(centres)), np.nan)
    tiles = [_read_tiles(b, layout.tiles) for b in bands]
    for t in range(ntile):
        for i, j in combinations_with_replacement(range(n), 2):
            total[t, i, j] = binned(tiles[i].coadd[t], tiles[j].coadd[t])
            total[t, j, i] = total[t, i, j]
        for i, tile in enumerate(tiles):
            if tile.residuals is not None:
                noise[t, i] = np.sum([binned(r, r) for r in tile.residuals[t]], axis=0)
    filled = np.isfinite(centres)
    return {
        "ell": centres[filled],
        "total": total[..., filled],
        "noise": noise[..., filled],
    }


def cluster_chi2(
    bands: Sequence[Band], bundle: Mapping[str, Any], edges: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Compare the cluster tile with the full covariance, between bands too: the mean over modes of
    $d^\dagger C^{-1} d / n$ in bins of multipole, with $d$ the windowed tile of the $n$ bands.
    It is 1 for a tile that is Gaussian with covariance $C$. The cluster itself raises it, mostly
    at low multipoles, so judge the noise level at high ones.

    Parameters
    ----------
    bands : Sequence[Band]
        The bands the bundle was made from.
    bundle : Mapping[str, Any]
        From `make_covariance` or `numpy.load`.
    edges : Sequence[float]
        Edges of the multipole bins.

    Returns
    -------
    chi2 : np.ndarray
        The mean of each bin over modes where the covariance is positive definite.
    invalid : np.ndarray
        Fraction of the modes in each bin where it is not. `NoiseMapCov` needs 0 everywhere.
    """
    layout = geo.Layout.from_bundle(bundle)
    ell = enmap.modlmap(*layout.cluster)
    window = np.asarray(bundle["window"])
    maps = np.array([geo.read_tile(b.map, layout.cluster) for b in bands])
    maps *= np.asarray(bundle["flux_factor"])[:, None, None]
    ft = np.fft.fft2(maps * window) / np.sqrt(np.mean(window**2))
    cov = np.moveaxis(np.asarray(bundle["cov"]), (0, 1), (-2, -1))
    valid = np.linalg.eigvalsh(cov)[..., 0] > 0
    filtered = np.einsum("yxab,byx->ayx", inverse_sqrt(bundle["cov"]), ft)
    chi2 = np.mean(np.abs(filtered) ** 2, axis=0)
    edges = np.asarray(edges, dtype=float)
    return (
        sp.ring_mean(chi2, np.where(valid, ell, 0), edges),
        sp.ring_mean((~valid).astype(float), ell, edges),
    )


def make_covariance(bands: Sequence[Band], settings: Settings) -> dict[str, Any]:
    """
    Estimate the total covariance of every pair of bands on the cluster tile from the background
    tiles of the coadds.
    Every tile is tested for normality after filtering by the covariance of all background
    tiles (`ks_pvalues`), and failing tiles can be dropped (`Settings.ks_min_p`).
    The total of a pair on each tile is the windowed cross spectrum of the coadds. Where
    `noise_type` and the splits allow it, each tile's noise is estimated from the split
    residuals and its signal is the total minus the noise. The background tiles are averaged,
    then the options in `settings` are applied: radial averages and smoothing of the noise and
    signal, their sum, radial average and smoothing of the total, and the whitening of each band.

    Parameters
    ----------
    bands : Sequence[Band]
        The bands, in the order of the bundle. The first band's coadd sets the pixel grid.
    settings : Settings
        How to estimate it.

    Returns
    -------
    bundle : dict[str, Any]
        Arrays for `save_bundle`: `cov`, `signal_cov` and `noise_cov` of shape
        `(n, n, ny, nx)`; the tile `shape`, `wcs_header` and `window`; `datasets`, `labels`,
        `map_units` and `flux_factor` (bundle units per map unit); the `(ra, dec)` centres
        (deg) of the candidate `background` tiles with their `background_labels` and whether
        each was used (`background_used`); `ks_pvalue` of shape
        `(ntile + 1, nband)` for the candidate tiles then the cluster tile, tested against the
        covariance of all candidates with their own noise; and the `settings` as JSON.

    Raises
    ------
    ValueError
        If a map does not cover the tiles or no background tile is left.
    """
    names = [b.name for b in bands]
    if len(set(names)) != len(names):
        raise ValueError(f"Band names must be unique, got {names}")
    no_splits = [b.name for b in bands if not b.splits]
    if settings.scale_noise_by_depth and no_splits:
        raise ValueError(f"scale_noise_by_depth needs splits for bands {no_splits}")
    layout = tile_layout(bands, settings)
    cluster = layout.cluster
    window, apod_pix = sp.tile_window(cluster[0], settings.apod_pix)
    tiles = {b.name: _read_tiles(b, layout.tiles) for b in bands}
    ell = enmap.modlmap(*cluster)
    nbg = len(layout.background)
    every = list(range(nbg))
    # The tiles are tested at their own depth, not the cluster tile's
    plain = replace(
        settings, use_cluster_only_for_noise=False, scale_noise_by_depth=False
    )
    spectra = _estimate(bands, tiles, every, plain, cluster, window, ell)
    root = inverse_sqrt(_stack(names, spectra["cov"]))
    ks = np.array(
        [
            ks_pvalues(np.array([tiles[n].coadd[i] for n in names]), window, root)
            for i in range(nbg + 1)
        ]
    )
    keep = np.ones(nbg, bool)
    if settings.ks_min_p is not None:
        keep = np.all(ks[:-1] >= settings.ks_min_p, axis=1)
    if not keep.any():
        raise ValueError("No background tile passes the KS test")
    if not keep.all() or plain != settings:
        use = [i for i in every if keep[i]]
        spectra = _estimate(bands, tiles, use, settings, cluster, window, ell)

    if settings.units == "Jy/sr":
        missing = [b.name for b in bands if b.array is None or b.freq is None]
        if missing:
            raise ValueError(
                f"units: Jy/sr needs `array` and `freq` for bands {missing}"
            )
        ff = np.array([flux_factor(b.array, b.freq) for b in bands])
        map_units = "Jy/sr"
    else:
        ff = np.ones(len(bands))
        units = {fits.getheader(b.map).get("BUNIT", "") for b in bands}
        map_units = (units.pop() if len(units) == 1 else "") or "map"
    out = {
        key: _stack(names, spec) * np.multiply.outer(ff, ff)[..., None, None]
        for key, spec in spectra.items()
    }
    return {
        "datasets": np.array(names),
        "labels": np.array([b.label for b in bands]),
        "shape": np.array(cluster[0]),
        "wcs_header": np.array(cluster[1].to_header_string(relax=True)),
        "window": window,
        "apod_pix": apod_pix,
        "smooth_total_pix": settings.smooth_total_pix,
        "map_units": np.array(map_units),
        "flux_factor": ff,
        "convention": np.array(FFT_CONVENTION),
        "background": layout.centres,
        "background_labels": np.array(layout.labels),
        "background_used": keep,
        "ks_pvalue": ks,
        "settings": np.array(settings_json(bands, settings)),
        **out,
    }


def settings_json(bands: Sequence[Band], settings: Settings) -> str:
    """
    The inputs of a covariance as JSON, with each file's size and modification time, so a saved
    bundle can be reused only if nothing changed.

    Parameters
    ----------
    bands : Sequence[Band]
        The bands.
    settings : Settings
        The settings.

    Returns
    -------
    text : str
        Sorted, deterministic JSON.
    """

    def stamp(path: str) -> list:
        st = os.stat(path)
        return [os.path.abspath(path), st.st_size, st.st_mtime_ns]

    files = {
        b.name: [stamp(p) for p in (b.map, b.ivar, *(p for s in b.splits for p in s))]
        for b in bands
    }
    return json.dumps(
        {
            "bands": [asdict(b) for b in bands],
            "files": files,
            "settings": asdict(settings),
        },
        sort_keys=True,
        default=list,
    )


def save_bundle(path: str | Path, bundle: Mapping[str, Any]) -> None:
    """
    Write a bundle from `make_covariance` to an `.npz` file. The file appears once it is
    complete, so jobs that share a bundle never read half of it.

    Parameters
    ----------
    path : str | Path
        Output file.
    bundle : Mapping[str, Any]
        The bundle.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    partial = f"{path}.{os.getpid()}.part"
    with open(partial, "wb") as f:
        np.savez(f, **bundle)
    os.replace(partial, path)


def reusable(path: str | Path, bands: Sequence[Band], settings: Settings) -> bool:
    """
    Whether a saved bundle was made from these bands and settings and its inputs are unchanged.

    Parameters
    ----------
    path : str | Path
        The saved bundle.
    bands : Sequence[Band]
        The bands.
    settings : Settings
        The settings.

    Returns
    -------
    reusable : bool
        True if the file exists and its `settings` match.
    """
    if not os.path.exists(path):
        return False
    with np.load(path) as b:
        return "settings" in b.files and str(b["settings"]) == settings_json(
            bands, settings
        )


def check_covariance(
    name: str, cov: np.ndarray, require_pd: bool = True
) -> tuple[bool, str]:
    """
    Check one `(n, n, ny, nx)` covariance for the properties the likelihood needs: finite,
    Hermitian across bands, P(-k) = conj P(k), and positive definite at every nonzero mode.

    Parameters
    ----------
    name : str
        Name for the report.
    cov : np.ndarray
        The covariance.
    require_pd : bool, default: True
        Whether passing needs positive definiteness.

    Returns
    -------
    passed : bool
        Whether it passes.
    report : str
        One line with the results.
    """

    def rel(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.abs(a - b)) / (np.max(np.abs(a)) or 1))

    # One n x n matrix per Fourier mode, dropping k = 0 at flat index 0
    matrices = np.moveaxis(cov, (0, 1), (-2, -1)).reshape(-1, *cov.shape[:2])[1:]
    eig = np.linalg.eigvalsh(matrices)
    finite = bool(np.isfinite(cov).all())
    hermitian = rel(cov, np.conj(np.swapaxes(cov, 0, 1)))
    reality = rel(cov, np.conj(np.roll(np.flip(cov, axis=(-2, -1)), 1, axis=(-2, -1))))
    positive = float(np.mean(eig[:, 0] > 0))
    conditioning = float(np.min(eig[:, 0] / eig[:, -1]))
    report = (
        f"{name}: finite {finite}, Hermitian error {hermitian:.1e}, P(-k) error {reality:.1e}, "
        f"positive definite on {positive:.1%} of modes, min eigenvalue ratio {conditioning:.1e}"
    )
    passed = (
        finite
        and hermitian < 1e-10
        and reality < 1e-10
        and (positive == 1 or not require_pd)
    )
    return passed, report


def check_bundle(bundle: Mapping[str, Any], verbose: bool = True) -> bool:
    """
    Check a bundle's `cov` (required to pass) and report on `signal_cov` and `noise_cov` if it
    has a noise estimate. Those are unsmoothed and need not be positive definite.

    Parameters
    ----------
    bundle : Mapping[str, Any]
        The bundle, from `make_covariance` or `numpy.load`.
    verbose : bool, default: True
        Print the reports.

    Returns
    -------
    passed : bool
        Whether `cov` passes.
    """
    passed, report = check_covariance("cov", np.asarray(bundle["cov"]))
    reports = [report]
    if np.any(bundle["noise_cov"]):
        reports += [
            check_covariance(k, np.asarray(bundle[k]), False)[1]
            for k in ("signal_cov", "noise_cov")
        ]
    else:
        reports.append("No noise estimate (no splits), signal_cov is the total")
    if verbose:
        print("\n".join(reports))
    return passed

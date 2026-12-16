"""
Diagnostic plots of the tiles and the covariance. Each returns its figure.

`plot_footprint`, `plot_stamps`, `plot_passbands`, `plot_beams`, `plot_covariance` and `plot_modes`
follow the wide-field plots of eszee (Luca Di Mascolo and contributors, MIT license,
https://github.com/lucadimascolo/eszee), with the same definitions and line styles so figures from
the two codes can be compared.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon, Rectangle
from pixell import enmap

from .. import utils as wu
from .bandpass import load_passband
from .bundle import Band, tile_spectra
from .geometry import Geometry, Layout, read_tile, shift_wcs
from .spectra import cross_spectrum, ring_mean

INK, MUTED, DROPPED = "#191919", "#666666", "#c00000"
# One hue per instrument, in order of appearance, light to dark with frequency
RAMPS = (
    ("#f5924e", "#d2560f", "#8f3200"),
    ("#84b9f3", "#257de0", "#0e3d7e"),
    ("#b3a4f5", "#6a4ce2", "#35208f"),
)
LINESTYLES = {"pa4": ":", "pa5": "-", "pa6": "--", "npipe": "--"}
COMPASS = ("NE", "N", "NW", "E", "", "W", "SE", "S", "SW")


def _scale(values: np.ndarray) -> tuple[float, float]:
    """
    Robust centre and scatter of some pixels.

    Parameters
    ----------
    values : np.ndarray
        The pixels.

    Returns
    -------
    median, sigma : float
        Median, and the standard deviation from the median absolute deviation.
    """
    median = float(np.median(values))
    return median, float(np.median(np.abs(values - median)) / 0.6745)


def _east_left(ax: Axes, wcs) -> None:
    """
    Flip an image so that east is on the left.

    Parameters
    ----------
    ax : Axes
        Axes the map is drawn on.
    wcs : astropy.wcs.WCS
        WCS of the map.
    """
    if wcs.wcs.cdelt[0] > 0:
        ax.invert_xaxis()


def _styles(bands: Sequence[Band]) -> dict[str, dict[str, Any]]:
    """
    Line style of each band: hue by instrument, shade by frequency and dashes by array.

    Parameters
    ----------
    bands : Sequence[Band]
        The bands.

    Returns
    -------
    styles : dict[str, dict[str, Any]]
        `color` and `ls` by band name.
    """
    styles = {}
    for k, instrument in enumerate(dict.fromkeys(b.instrument for b in bands)):
        ramp = LinearSegmentedColormap.from_list("ramp", RAMPS[k % len(RAMPS)])
        mine = [b for b in bands if b.instrument == instrument]
        freqs = sorted({b.freq or 0 for b in mine})
        for b in mine:
            shade = freqs.index(b.freq or 0) / max(len(freqs) - 1, 1)
            styles[b.name] = {
                "color": ramp(shade),
                "ls": LINESTYLES.get(b.array, "-"),
            }
    return styles


def _outline(geometry: Geometry, shape: tuple[int, ...], wcs) -> np.ndarray:
    """
    Edge of a tile in the pixels of another map.

    Parameters
    ----------
    geometry : Geometry
        `(shape, wcs)` of the tile.
    shape : tuple[int, ...]
        Shape of the other map.
    wcs : astropy.wcs.WCS
        WCS of the other map, it can have another grid or projection.

    Returns
    -------
    edge : np.ndarray
        `(npoint, 2)` points `(x, y)` around the tile.
    """
    ny, nx = geometry[0]
    s = np.linspace(0, 1, 20)
    y = np.concatenate([0 * s, s, 0 * s + 1, s[::-1]]) * ny - 0.5
    x = np.concatenate([s, 0 * s + 1, s[::-1], 0 * s]) * nx - 0.5
    return enmap.sky2pix(shape, wcs, enmap.pix2sky(*geometry, [y, x]))[::-1].T


def _label_tile(ax: Axes, edge: np.ndarray, text: str, color: str = INK) -> None:
    """
    Write a label inside the northern edge of a tile.

    Parameters
    ----------
    ax : Axes
        The axes, with north up.
    edge : np.ndarray
        From `_outline`.
    text : str
        The label.
    color : str, default: INK
        Its color.
    """
    (x0, y0), (x1, y1) = edge.min(0), edge.max(0)
    ax.text(
        (x0 + x1) / 2,
        y0 + 0.95 * (y1 - y0),
        text,
        color=color,
        ha="center",
        va="top",
        fontsize=9,
        bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1.5},
    )


def plot_footprint(
    filename: str, layout: Layout, pad: float = 1.0, cmap: str = "magma"
) -> Figure:
    """
    The tiles outlined on a map, and a panel with each tile. Use it to check the layout before
    making a covariance.

    Parameters
    ----------
    filename : str
        Any map that covers the tiles, such as a Compton-y map. Its pixel grid can differ from
        the layout's.
    layout : Layout
        From `tile_layout` or `Layout.from_bundle`.
    pad : float, default: 1.0
        Degrees of the map to show around the tiles, where it has them.
    cmap : str, default: "magma"
        Color map. The scale follows the background tiles, so the cluster can saturate.

    Returns
    -------
    fig : Figure
        The figure.
    """
    shape, wcs = enmap.read_map_geometry(filename)
    shape = shape[-2:]
    edges = [_outline(g, shape, wcs) for g in layout.tiles]
    margin = pad / np.abs(wcs.wcs.cdelt)
    every = np.concatenate(edges)
    low = np.maximum(np.floor(every.min(0) - margin), 0).astype(int)
    high = np.minimum(np.ceil(every.max(0) + margin), shape[::-1]).astype(int)
    area = (tuple((high - low)[::-1]), shift_wcs(wcs, *low[::-1]))
    imap = np.asarray(read_tile(filename, area))
    edges = [e - low for e in edges]
    stamps = []
    for e in edges:
        (x0, y0), (x1, y1) = np.rint(e.min(0) + 0.5), np.rint(e.max(0) + 0.5)
        stamps.append(imap[max(int(y0), 0) : int(y1), max(int(x0), 0) : int(x1)])
    median, sigma = _scale(np.concatenate([s.ravel() for s in stamps[:-1]]))
    show = {
        "origin": "lower",
        "cmap": cmap,
        "vmin": median - 2 * sigma,
        "vmax": median + 5 * sigma,
        "interpolation": "nearest",
    }

    names = [*layout.labels, "cluster"]
    compass = set(layout.labels) <= set(COMPASS)
    where = [COMPASS.index(n) for n in layout.labels] + [4] if compass else None
    nrow = 3 if compass else int(np.ceil(np.sqrt(len(names))))
    fig = plt.figure(figsize=(13, 6), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=(1.1, 1))
    ax = left.add_subplot(projection=area[1])
    ax.imshow(imap, **show)
    _east_left(ax, wcs)
    for name, e in zip(names, edges):
        lw = 2 if name == "cluster" else 1
        ax.add_patch(Polygon(e, fill=False, ec="white", lw=lw))
        _label_tile(ax, e, name)
    ax.set(title=Path(filename).stem, xlabel="RA", ylabel="Dec")
    axes = right.subplots(nrow, nrow, squeeze=False).ravel()
    for ax in axes:
        ax.set_axis_off()
    for k, (name, stamp) in enumerate(zip(names, stamps)):
        ax = axes[where[k] if where else k]
        ax.set_axis_on()
        ax.imshow(stamp, **show)
        _east_left(ax, wcs)
        ax.set(title=name, xticks=[], yticks=[])
    if compass:
        for label, ax in zip(COMPASS, axes):
            if label and label not in names:
                ax.text(0.5, 0.5, f"{label}\nnot used", ha="center", va="center")
                ax.texts[-1].set(transform=ax.transAxes, color=MUTED)
    return fig


def plot_stamps(
    maps: Mapping[str, str],
    layout: Layout,
    fwhm: Mapping[str, float] | None = None,
    z: float | None = None,
    ncol: int = 3,
) -> Figure:
    """
    The cluster tile of some maps, with a scale bar and beam.

    Parameters
    ----------
    maps : Mapping[str, str]
        Map file by title, on the layout's pixel grid.
    layout : Layout
        From `tile_layout` or `Layout.from_bundle`.
    fwhm : Mapping[str, float] | None, default: None
        FWHM of the beam in arcmin by title, drawn in the corner where given.
    z : float | None, default: None
        Redshift, adds the proper length of the scale bar.
    ncol : int, default: 3
        Panels per row.

    Returns
    -------
    fig : Figure
        The figure.
    """
    ncol = min(ncol, len(maps))
    nrow = int(np.ceil(len(maps) / ncol))
    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(4.4 * ncol, 3.7 * nrow),
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.ravel()[len(maps) :]:
        ax.set_axis_off()
    (ny, nx), wcs = layout.cluster
    arcmin = 1 / (60 * abs(wcs.wcs.cdelt[1]))  # pixels
    bar = 10 if min(ny, nx) > 60 * arcmin else 5
    label = f"{bar}'"
    if z is not None:
        label += f"\n{float(wu.get_da(z)) * 60 * bar * 1e3:.0f} kpc"
    for ax, (title, filename) in zip(axes.ravel(), maps.items()):
        tile = np.asarray(read_tile(filename, layout.cluster))
        median, sigma = _scale(tile)
        im = ax.imshow(
            tile - median,
            origin="lower",
            cmap="RdBu_r",
            vmin=-4 * sigma,
            vmax=4 * sigma,
            interpolation="nearest",
        )
        _east_left(ax, wcs)
        fig.colorbar(im, ax=ax, shrink=0.9)
        ax.set(title=title, xticks=[], yticks=[])
        to_px = ax.transData + ax.transAxes.inverted()
        length = abs(to_px.transform((bar * arcmin, 0))[0] - to_px.transform((0, 0))[0])
        box = {"fc": "white", "ec": "none", "alpha": 0.8, "pad": 2}
        ax.plot(
            [0.06, 0.06 + length], [0.05, 0.05], c=INK, lw=2, transform=ax.transAxes
        )
        ax.text(
            0.06 + length / 2,
            0.07,
            label,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8,
            bbox=box,
        )
        if fwhm and title in fwhm:
            r = fwhm[title] * arcmin / 2
            x = 0.94 * nx if wcs.wcs.cdelt[0] < 0 else 0.06 * nx
            ax.add_patch(Circle((x, 0.06 * ny), r, fc="0.7", ec=INK, lw=1))
    return fig


def plot_passbands(bands: Sequence[Band]) -> Figure:
    """
    Passbands of the bands, normalised to their peaks.

    Parameters
    ----------
    bands : Sequence[Band]
        Bands with `array` and `freq`, the others are skipped.

    Returns
    -------
    fig : Figure
        The figure.
    """
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    styles = _styles(bands)
    for b in bands:
        if b.array is None or b.freq is None:
            continue
        freq, transmission = load_passband(b.array, b.freq)
        ax.plot(freq, transmission / transmission.max(), label=b.name, **styles[b.name])
    ax.set(xlabel="frequency [GHz]", ylabel="normalised transmission")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    return fig


def plot_beams(
    beams: Mapping[str, tuple[np.ndarray, np.ndarray]],
    styles: Mapping[str, Mapping[str, Any]] | None = None,
) -> Figure:
    r"""
    Beam window functions $b_\ell$, normalised at their lowest multipole.

    Parameters
    ----------
    beams : Mapping[str, tuple[np.ndarray, np.ndarray]]
        `(ell, b_ell)` by label.
    styles : Mapping[str, Mapping[str, Any]] | None, default: None
        Matplotlib line properties by label.

    Returns
    -------
    fig : Figure
        The figure.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for label, (ell, bl) in beams.items():
        ax.loglog(ell, bl / bl[0], label=label, **(styles or {}).get(label, {}))
    ax.set(xlim=(100, 3e4), ylim=(1e-3, 1.5), xlabel=r"$\ell$", ylabel=r"$b_\ell$")
    ax.legend(frameon=False, fontsize=8)
    return fig


def plot_tiles(
    bands: Sequence[Band], bundle: Mapping[str, Any], smooth: float = 5.0
) -> Figure:
    """
    Each band's map with the tiles of a covariance outlined, as it is and smoothed so
    large-scale excess such as dust stands out. Background tiles carry the label that
    `Settings.exclude` takes and their KS p-value, and are red and dashed if not used.

    Parameters
    ----------
    bands : Sequence[Band]
        The bands the bundle was made from.
    bundle : Mapping[str, Any]
        From `make_covariance` or `numpy.load`.
    smooth : float, default: 5.0
        FWHM in arcmin of the smoothed maps.

    Returns
    -------
    fig : Figure
        The figure.
    """
    layout = Layout.from_bundle(bundle)
    shape, wcs = layout.cluster
    units = {"map": "map units", "Jy/sr": "uK"}.get(
        str(bundle["map_units"]), str(bundle["map_units"])
    )
    edges = [_outline(g, shape, wcs) for g in layout.tiles]
    low = np.rint(np.min(edges, axis=(0, 1)) + 0.5).astype(int)
    high = np.rint(np.max(edges, axis=(0, 1)) + 0.5).astype(int)
    area = (tuple((high - low)[::-1]), shift_wcs(wcs, *low[::-1]))
    edges = [e - low for e in edges]

    fig, axes = plt.subplots(
        len(bands),
        2,
        figsize=(13, 5.6 * len(bands)),
        squeeze=False,
        layout="constrained",
        subplot_kw={"projection": area[1]},
    )
    sigma_smooth = np.deg2rad(smooth / 60) / np.sqrt(8 * np.log(2))
    for i, (row, band) in enumerate(zip(axes, bands)):
        full = read_tile(band.map, area)
        smoothed = enmap.smooth_gauss(full, sigma_smooth)
        titles = (band.name, f"{band.name}, {smooth:g}' FWHM")
        for ax, imap, title in zip(row, (full, smoothed), titles):
            # The scale follows the background tiles, so the cluster saturates
            corners = [np.rint(e.min(0) + 0.5).astype(int) for e in edges[:-1]]
            tiles = [imap[y : y + shape[0], x : x + shape[1]] for x, y in corners]
            median, sigma = _scale(np.asarray(tiles))
            im = ax.imshow(
                np.asarray(imap) - median,
                origin="lower",
                cmap="RdBu_r",
                vmin=-4 * sigma,
                vmax=4 * sigma,
            )
            fig.colorbar(im, ax=ax, shrink=0.8, label=units)
            _east_left(ax, wcs)
            ax.set(title=title, xlabel="RA", ylabel="Dec")
            for j, e in enumerate(edges):
                cluster = j == len(edges) - 1
                used = cluster or bool(bundle["background_used"][j])
                text = "cluster"
                if not cluster:
                    text = f"{layout.labels[j]}  (KS p {bundle['ks_pvalue'][j, i]:.2g})"
                color = INK if used else DROPPED
                (x, y), (w, h) = e.min(0) + 1.5, np.ptp(e, axis=0) - 3
                style = {"lw": 2 if cluster else 1.2, "ls": "-" if used else "--"}
                ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, **style))
                _label_tile(ax, e, text if used else f"{text}\nnot used", color)
    return fig


def plot_covariance(
    bands: Sequence[Band],
    bundle: Mapping[str, Any],
    dl: float = 200.0,
    lmax: float = 12_000.0,
) -> Figure:
    r"""
    Radially averaged diagnostics of a covariance:

    1. Power of the cluster tile over the covariance the fit uses, minus one. The gray band is
       the scatter between the background tiles in use (median over bands). A bump at low
       multipoles is the cluster. A constant offset at high multipoles means the cluster tile is
       deeper or shallower than the background tiles, see `Settings.scale_noise_by_depth`.
    2. Signal to noise of the background tiles in use: their mean power over their noise from
       the splits, minus one, with its standard error. Bands without splits are left out.
    3. Correlation of every pair of bands in the background tiles in use.

    Parameters
    ----------
    bands : Sequence[Band]
        The bands the bundle was made from.
    bundle : Mapping[str, Any]
        From `make_covariance` or `numpy.load`.
    dl : float, default: 200.0
        Width of the multipole bins.
    lmax : float, default: 12_000.0
        Largest multipole.

    Returns
    -------
    fig : Figure
        The figure.
    """
    spectra = tile_spectra(bands, bundle, dl, lmax)
    ell, used = spectra["ell"], np.asarray(bundle["background_used"])
    tiles = spectra["total"][:-1][used]
    field = tiles.mean(0)
    auto = np.einsum("tiil->til", tiles)
    mean = np.einsum("iil->il", field)
    noise = spectra["noise"][:-1][used]
    modl = enmap.modlmap(*Layout.from_bundle(bundle).cluster)
    bins = np.arange(0, lmax + dl, dl)
    fit = np.array(
        [
            ring_mean(np.real(bundle["cov"][i, i]), modl, bins) / ff**2
            for i, ff in enumerate(bundle["flux_factor"])
        ]
    )
    fit = fit[:, np.isfinite(fit[0])]
    excess = np.einsum("iil->il", spectra["total"][-1]) / fit - 1
    styles = _styles(bands)

    npair = len(bands) * (len(bands) - 1) // 2
    fig, axes = plt.subplots(
        1, 3 if npair else 2, figsize=(15 if npair else 10, 4.6), layout="constrained"
    )
    ddof = min(len(tiles) - 1, 1)
    scatter = np.median(auto.std(0, ddof=ddof) / mean, axis=0)
    axes[0].fill_between(ell, -scatter, scatter, color="0.88", lw=0)
    for i, b in enumerate(bands):
        axes[0].plot(ell, excess[i], lw=1.4, label=b.name, **styles[b.name])
        if np.isfinite(noise[:, i]).all():
            snr = mean[i] / noise[:, i].mean(0) - 1
            err = (auto[:, i] / noise[:, i]).std(0, ddof=ddof) / np.sqrt(len(tiles))
            color = styles[b.name]["color"]
            axes[1].plot(ell, snr, lw=1.4, **styles[b.name])
            axes[1].fill_between(
                ell, snr - err, snr + err, color=color, alpha=0.15, lw=0
            )
    axes[0].set_ylabel(r"$C_\ell^{\rm cluster}\, /\, C_\ell^{\rm fit} - 1$")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_ylabel(r"$C_\ell^{\rm field}\, /\, N_\ell - 1$")
    axes[1].set_yscale("symlog", linthresh=1)
    for ax in axes[:2]:
        ax.axhline(0, color=MUTED, lw=0.8)
    if npair:
        pairs = [(i, j) for i in range(len(bands)) for j in range(i + 1, len(bands))]
        corr = [field[i, j] / np.sqrt(mean[i] * mean[j]) for i, j in pairs]
        mid = np.sqrt(ell[1:] * ell[:-1])
        edges = np.concatenate([[ell[0] ** 2 / mid[0]], mid, [ell[-1] ** 2 / mid[-1]]])
        im = axes[2].pcolormesh(
            edges, np.arange(npair + 1), corr, cmap="RdBu_r", vmin=-1, vmax=1
        )
        axes[2].set_yticks(
            np.arange(npair) + 0.5,
            [f"{bands[i].name} × {bands[j].name}" for i, j in pairs],
            fontsize=7,
        )
        axes[2].invert_yaxis()
        fig.colorbar(
            im, ax=axes[2], label=r"$C_\ell^{ij} / \sqrt{C_\ell^{ii} C_\ell^{jj}}$"
        )
    for ax in axes:
        ax.set(xscale="log", xlabel=r"$\ell$", xlim=(ell[0], ell[-1]))
    return fig


def plot_modes(
    bands: Sequence[Band], bundle: Mapping[str, Any], name: str, lmax: float = 20_000.0
) -> Figure:
    r"""
    One band in the Fourier plane: the power of the cluster tile, the mean power of the
    background tiles in use, and the variance $C_{ii}$ the likelihood uses, which is that mean
    after the smoothing and other options of the bundle's settings. The likelihood uses every mode
    but $k = 0$.

    Parameters
    ----------
    bands : Sequence[Band]
        The bands the bundle was made from.
    bundle : Mapping[str, Any]
        From `make_covariance` or `numpy.load`.
    name : str
        The band.
    lmax : float, default: 20_000.0
        Largest multipole shown on each axis.

    Returns
    -------
    fig : Figure
        The figure, with $\log_{10}$ of the power in squared map units.
    """
    i = [b.name for b in bands].index(name)
    layout = Layout.from_bundle(bundle)
    window = np.asarray(bundle["window"])
    power = [
        np.real(cross_spectrum(t, t, window))
        for t in (np.asarray(read_tile(bands[i].map, g)) for g in layout.tiles)
    ]
    field = np.mean(np.array(power[:-1])[np.asarray(bundle["background_used"])], axis=0)
    used = np.real(bundle["cov"][i, i]) / float(bundle["flux_factor"][i]) ** 2
    ly, lx = (np.fft.fftshift(l) / 1e3 for l in enmap.lmap(*layout.cluster))
    images = (power[-1], field, used)
    vmin = np.log10(min(np.percentile(p.ravel()[1:], 10) for p in images))
    vmax = np.log10(np.percentile(used.ravel()[1:], 99.99))

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4), layout="constrained", sharex=True, sharey=True
    )
    titles = (
        rf"$|d|^2$, cluster tile, {name}",
        rf"mean $|d|^2$ of {int(np.sum(bundle['background_used']))} background tiles",
        r"$C_{ii}$ used in the fit",
    )
    for ax, image, title in zip(axes, images, titles):
        image = np.fft.fftshift(image)
        image[image.shape[0] // 2, image.shape[1] // 2] = np.nan  # k = 0
        log = np.log10(image)
        im = ax.pcolormesh(lx, ly, log, vmin=vmin, vmax=vmax, rasterized=True)
        ax.set(title=title, xlabel=r"$\ell_x\ [10^3]$", aspect="equal")
        ax.set(xlim=(-lmax / 1e3, lmax / 1e3), ylim=(-lmax / 1e3, lmax / 1e3))
    axes[0].set_ylabel(r"$\ell_y\ [10^3]$")
    fig.colorbar(im, ax=axes, label=r"$\log_{10}$ power")
    return fig

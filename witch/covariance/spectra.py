r"""
Fourier space cross spectra of map tiles and the operations applied to them.

Every spectrum follows the convention of the covariance bundle:
$P_{ab}(k) = F(a w) F(b w)^* / \langle w^2 \rangle$ with $F$ the unnormalised `numpy.fft.fft2`
and $w$ the tile window, so white noise of pixel variance $s^2$ has $P = s^2 n_{pix}$.
Arrays are `(ny, nx)` in numpy FFT order (no fftshift).
"""

from collections.abc import Mapping

import numpy as np
from pixell import enmap
from scipy.ndimage import gaussian_filter

Pair = tuple[str, str]


def tile_window(shape: tuple[int, ...], apod_pix: int) -> tuple[np.ndarray, int]:
    """
    Cosine edge taper of a tile, its width capped at a quarter of the shorter tile axis so
    opposite edges leave an untapered interior.

    Parameters
    ----------
    shape : tuple[int, ...]
        Tile shape, the last two entries are used.
    apod_pix : int
        Requested taper width in pixels.

    Returns
    -------
    window : np.ndarray
        The window, shape `shape[-2:]`.
    width : int
        The taper width used.
    """
    width = int(min(apod_pix, min(shape[-2:]) // 4))
    return np.asarray(enmap.apod(np.ones(shape[-2:]), width)), width


def cross_spectrum(a: np.ndarray, b: np.ndarray, window: np.ndarray) -> np.ndarray:
    """
    Windowed cross spectrum of two tiles in the bundle convention.

    Parameters
    ----------
    a, b : np.ndarray
        The tiles, `(ny, nx)`.
    window : np.ndarray
        The tile window.

    Returns
    -------
    spectrum : np.ndarray
        $F(a w) F(b w)^* / \\langle w^2 \\rangle$, complex `(ny, nx)`.
    """
    return (
        np.fft.fft2(a * window) * np.conj(np.fft.fft2(b * window)) / np.mean(window**2)
    )


def split_degrees_of_freedom(
    split_ivars: np.ndarray, label: str, tile_index: int
) -> np.ndarray:
    """
    Number of positive-weight splits minus one at each pixel.

    Parameters
    ----------
    split_ivars : np.ndarray
        Inverse variance of each split, `(nsplit, ny, nx)`.
    label : str
        Name of the band, for error messages.
    tile_index : int
        Index of the tile, for error messages.

    Returns
    -------
    dof : np.ndarray
        `(ny, nx)` integer degrees of freedom.

    Raises
    ------
    ValueError
        If the inverse variances are not finite and nonnegative, or a pixel has fewer than
        two positive-weight splits.
    """
    split_ivars = np.asarray(split_ivars)
    if not np.isfinite(split_ivars).all() or np.any(split_ivars < 0):
        raise ValueError(
            f"{label}, covariance tile {tile_index + 1}: "
            "split inverse variances must be finite and nonnegative."
        )
    dof = np.count_nonzero(split_ivars, axis=0) - 1
    if np.any(dof < 1):
        raise ValueError(
            f"{label}, covariance tile {tile_index + 1}: "
            "the noise estimate requires at least two positive-weight splits per pixel."
        )
    return dof


def split_residuals(
    splits: np.ndarray, split_ivars: np.ndarray, coadd: np.ndarray, dof: np.ndarray
) -> np.ndarray:
    r"""
    Split residuals weighted so that their summed cross spectra estimate the noise of the coadd.
    Each residual is $(s_k - c)\sqrt{w_k / (\sum_j w_j \, \mathrm{dof})}$ with $w_k$ the split's
    inverse variance and dof the number of positive-weight splits minus one at that pixel.
    Auto pairs are unbiased for any split depths; cross pairs are when split k holds the same
    data in both bands and the bands have the same relative split depths.

    Parameters
    ----------
    splits : np.ndarray
        Split maps, `(nsplit, ny, nx)`.
    split_ivars : np.ndarray
        Their inverse variances.
    coadd : np.ndarray
        The coadd map, `(ny, nx)`.
    dof : np.ndarray
        From `split_degrees_of_freedom`.

    Returns
    -------
    residuals : np.ndarray
        `(nsplit, ny, nx)`.
    """
    total = np.sum(split_ivars, axis=0)
    resid = np.where(split_ivars > 0, splits - coadd, 0)
    return resid * np.sqrt(split_ivars / total / dof)


def radial_power_scale(auto_power: np.ndarray, ell: np.ndarray) -> np.ndarray:
    """
    Positive radial power profile of an auto spectrum, interpolated in log-log on rings of
    width the smallest nonzero multipole.

    Parameters
    ----------
    auto_power : np.ndarray
        The auto spectrum.
    ell : np.ndarray
        Multipole of each mode.

    Returns
    -------
    scale : np.ndarray
        The radial profile at each mode, ones if no ring has positive power.
    """
    nonzero = ell > 0
    if not np.any(nonzero):
        return np.ones_like(ell)
    radii = ell[nonzero]
    rings = np.rint(radii / radii.min()).astype(int)
    counts = np.bincount(rings)
    radius_sum = np.bincount(rings, weights=radii)
    power_sum = np.bincount(rings, weights=np.real(auto_power[nonzero]))
    usable = (counts > 0) & np.isfinite(power_sum) & (power_sum > 0)
    if not np.any(usable):
        return np.ones_like(ell)
    log_radius = np.log(radius_sum[usable] / counts[usable])
    log_power = np.log(power_sum[usable] / counts[usable])
    return np.exp(
        np.interp(np.log(np.maximum(ell, radii.min())), log_radius, log_power)
    )


def smooth_spectra(
    spectra: Mapping[Pair, np.ndarray],
    ell: np.ndarray,
    sigma: float,
    method: str = "relative",
) -> dict[Pair, np.ndarray]:
    """
    Gaussian smoothing of every pair's spectrum over Fourier pixels.
    The Gaussian wraps around the FFT grid and the `k = 0` mode is neither smoothed nor used.

    Parameters
    ----------
    spectra : Mapping[Pair, np.ndarray]
        Spectrum of each pair of bands `(a, b)`, including every auto pair `(a, a)`.
    ell : np.ndarray
        Multipole of each mode.
    sigma : float
        Width of the Gaussian in Fourier pixels, 0 returns `spectra` unchanged.
    method : str, default: "relative"
        "relative" divides each pair by the square roots of the radial auto power profiles of
        its two bands (`radial_power_scale`) before smoothing and multiplies them back after,
        so the steep CMB slope is not blurred. "direct" smooths the spectra as they are
        (Hincks et al. 2022).

    Returns
    -------
    smoothed : dict[Pair, np.ndarray]
        The smoothed spectra.

    Raises
    ------
    ValueError
        If `method` is unknown.
    """
    if not sigma:
        return dict(spectra)
    if method not in ("relative", "direct"):
        raise ValueError(
            f"Unknown smoothing method {method}, use 'relative' or 'direct'"
        )
    keep = ell > 0
    weight = gaussian_filter(keep.astype(float), sigma, mode="wrap")
    scales = {
        a: np.sqrt(radial_power_scale(s, ell)) if method == "relative" else 1.0
        for (a, b), s in spectra.items()
        if a == b
    }
    result = {}
    for (a, b), spectrum in spectra.items():
        scale = scales[a] * scales[b]
        averaged = gaussian_filter(
            np.where(keep, spectrum / scale, 0), sigma, mode="wrap"
        )
        np.divide(averaged, weight, out=averaged, where=weight > 0)
        result[a, b] = np.where(keep, averaged * scale, spectrum)
    return result


def ring_mean(values: np.ndarray, ell: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """
    Mean of a 2D array over the modes in each multipole bin.

    Parameters
    ----------
    values : np.ndarray
        Real array, `(ny, nx)`.
    ell : np.ndarray
        Multipole of each mode. `k = 0` is never used.
    edges : np.ndarray
        Edges of the bins.

    Returns
    -------
    mean : np.ndarray
        Mean in each bin, NaN in bins without modes.
    """
    use = (ell > 0) & (ell >= edges[0]) & (ell < edges[-1])
    index = np.digitize(ell[use], edges) - 1
    count = np.bincount(index, minlength=len(edges) - 1)
    total = np.bincount(index, weights=values[use], minlength=len(edges) - 1)
    return np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)


def radial_average(spectrum: np.ndarray, geometry, bsize: float) -> np.ndarray:
    """
    Replace a spectrum by its radial average in bins of multipole, interpolated back onto the 2D
    modes. The real and imaginary parts are averaged separately.

    Parameters
    ----------
    spectrum : np.ndarray
        The spectrum, `(ny, nx)`.
    geometry : tuple
        `(shape, wcs)` of the tile, for the multipoles.
    bsize : float
        Bin width in multipole.

    Returns
    -------
    averaged : np.ndarray
        The isotropic spectrum, complex.
    """

    def avg(part: np.ndarray) -> np.ndarray:
        image = enmap.ndmap(part, geometry[1])
        bl, l = enmap.lbin(map=image, bsize=bsize)
        return np.interp(x=image.modlmap(), xp=l, fp=bl)

    return avg(np.real(spectrum)) + 1j * avg(np.imag(spectrum))


def whiten(
    spectrum: np.ndarray,
    ell: np.ndarray,
    lmin: float,
    lmax: float,
    lstart: float | None = None,
) -> np.ndarray:
    """
    Replace the high multipoles of an auto spectrum by a constant, the mean of its absolute
    value over `lmin <= ell <= lmax`.

    Parameters
    ----------
    spectrum : np.ndarray
        The auto spectrum.
    ell : np.ndarray
        Multipole of each mode.
    lmin, lmax : float
        Multipole range that sets the white level.
    lstart : float | None, default: None
        The level replaces every mode with `ell > lstart`. None uses `lmin`, as for ACT;
        the Planck channels used `lmax`.

    Returns
    -------
    whitened : np.ndarray
        The spectrum, complex.
    """
    power = np.mean(np.abs(spectrum[(ell >= lmin) & (ell <= lmax)]))
    out = np.array(spectrum, dtype=complex)
    out[ell > (lmin if lstart is None else lstart)] = power
    return out

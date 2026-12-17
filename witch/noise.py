"""
Noise models for maps where the CMB is a significant noise source.

`NoiseMapCov` is the main model: a stationary, multi-band noise in Fourier space built from the
measured total covariance (CMB, foregrounds and instrument noise) of every pair of bands, as
written by the ACT/SO covariance pipeline (`Noise-Covariance-Modification-for-WITCH`, see
`read_cov_bundle` for the bundle format). The bands of a dataset are the maps of one jitkasi
`Group` and it applies the band-by-band inverse covariance to all of them jointly.

`NoiseCMBMap` and `NoiseSpectrum` are interim dense models, only usable on maps of about
40x40 pixels. The CMB power spectrum `NoiseCMBMap` uses is the lensed TT spectrum of the
Planck 2018 cosmology, stored in `witch/data/lensed_tt_planck2018.npz`, so CAMB is not needed by
default. To use another cosmology generate a spectrum with `generate_lensed_dl` (needs the
optional `camb` extra) and pass it as `dl` to `cmb_cl`, `cmb_covariance` or `NoiseCMBMap`, see
`scripts/make_lensed_dl.py` to store one.

Noise models with a `sample` classmethod can draw noise for map sims, see
`witch.fitter.process_maps`. `sample` takes the same arguments as `compute` and returns one
realisation for every map of a group, so correlated bands are drawn together.
"""

import os
import warnings
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit
from jax.tree_util import register_pytree_node_class
from scipy.special import j0

# The covariances span many orders of magnitude, so keep float64 also when used outside WITCH
jax.config.update("jax_enable_x64", True)

LENSED_TT_FILE = Path(__file__).parent / "data" / "lensed_tt_planck2018.npz"
# Planck 2018 TT,TE,EE+lowE+lensing parameters used for the stored spectrum
PLANCK2018 = {
    "H0": 67.36,
    "ombh2": 0.02237,
    "omch2": 0.1200,
    "tau": 0.0544,
    "As": 2.1e-9,
    "ns": 0.9649,
}


def generate_lensed_dl(lmax: int = 10000, **cosmology: float) -> np.ndarray:
    """
    Lensed LCDM TT spectrum from CAMB.
    Needs the optional `camb` dependency. The stored default spectrum was made with this
    function and the Planck 2018 parameters, see `scripts/make_lensed_dl.py`.
    Parameters
    ----------
    lmax : int, default: 10000
        Maximum multipole.
    **cosmology
        Parameters passed to `camb.set_params`, overriding the Planck 2018 values in
        `PLANCK2018`, e.g. `H0=70.0`.
    Returns
    -------
    dl : np.ndarray
        D_l = l(l+1)C_l/2pi in uK_CMB^2, indexed by l.
    Raises
    ------
    ImportError
        If `camb` is not installed.
    """
    try:
        import camb
    except ImportError as e:
        raise ImportError(
            "Generating a CMB spectrum needs the optional `camb` dependency, "
            "install it with `pip install camb`."
        ) from e
    pars = camb.set_params(
        **{**PLANCK2018, **cosmology}, lmax=lmax, lens_potential_accuracy=1
    )
    res = camb.get_results(pars)
    return res.get_lensed_scalar_cls(lmax=lmax, CMB_unit="muK", raw_cl=False)[:, 0]


@lru_cache(maxsize=1)
def _lensed_dl(lmax: int = 10000) -> np.ndarray:
    """
    Stored lensed LCDM TT spectrum for the Planck 2018 cosmology.
    Parameters
    ----------
    lmax : int, default: 10000
        Maximum multipole, at most the `lmax` of the stored spectrum.
    Returns
    -------
    dl : np.ndarray
        D_l = l(l+1)C_l/2pi in uK_CMB^2, indexed by l.
    Raises
    ------
    ValueError
        If `lmax` is above the stored range, use `generate_lensed_dl` instead.
    """
    with np.load(LENSED_TT_FILE) as f:
        dl = f["dl"]
    if lmax >= len(dl):
        raise ValueError(
            f"The stored CMB spectrum only goes to l={len(dl) - 1}, got lmax={lmax}. "
            "Use generate_lensed_dl for a larger lmax."
        )
    return dl[: lmax + 1]


def cmb_cl(
    ell: np.ndarray,
    fg_dl3000: float = 100.0,
    fwhm_arcmin: float = 2.0,
    dl: np.ndarray | None = None,
) -> np.ndarray:
    """
    Beam smoothed lensed CMB plus a crude white foreground power spectrum.
    Parameters
    ----------
    ell : np.ndarray
        Multipoles.
    fg_dl3000 : float, default: 100.0
        Foreground D_l at l=3000 in uK^2, scaled as l^2 (white in C_l).
    fwhm_arcmin : float, default: 2.0
        FWHM of the Gaussian beam the map was smoothed with.
    dl : np.ndarray, optional
        Lensed CMB D_l in uK_CMB^2 indexed by l, from `generate_lensed_dl`.
        Defaults to the stored Planck 2018 spectrum.
    Returns
    -------
    cl : np.ndarray
        C_l in uK^2 sr, including the beam window squared.
    """
    if dl is None:
        dl = _lensed_dl()
    dl = dl[ell.astype(int)] + fg_dl3000 * (ell / 3000.0) ** 2
    sigma = np.deg2rad(fwhm_arcmin / 60.0) / np.sqrt(8 * np.log(2))
    return dl * 2 * np.pi / (ell * (ell + 1)) * np.exp(-((ell * sigma) ** 2))


def cmb_covariance(
    shape: tuple[int, int], pix_arcmin: float, **kwargs: Any
) -> np.ndarray:
    """
    Pixel-pixel covariance of the beam smoothed CMB on a flat patch.
    Parameters
    ----------
    shape : tuple[int, int]
        Shape of the map.
    pix_arcmin : float
        Pixel size in arcmin.
    **kwargs
        Passed to `cmb_cl`.
    Returns
    -------
    cov : np.ndarray
        The `(npix, npix)` covariance in uK^2 with the map flattened in C order.
    """
    ell = np.arange(2, 10001, dtype=float)
    cl = cmb_cl(ell, **kwargs)
    ix, iy = np.indices(shape)
    xy = np.stack([ix.ravel(), iy.ravel()], axis=1) * np.deg2rad(pix_arcmin / 60.0)
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    # Flat sky: C(r) = int l dl / 2pi C_l J0(l r), evaluated on a radial grid and interpolated
    rgrid = np.linspace(0, dist.max(), 2000)
    crad = j0(rgrid[:, None] * ell) @ (ell * cl / (2 * np.pi))
    return np.interp(dist, rgrid, crad)


def cmb_covariance_multiband(
    shape: tuple[int, int],
    pix_arcmin: float,
    fwhms: Sequence[float],
    fg_dl3000: float = 100.0,
    dl: np.ndarray | None = None,
) -> np.ndarray:
    """
    Joint covariance of the primary CMB in several bands on the same flat patch.
    The CMB is the same sky in every band (in uK_CMB) so the bands are perfectly correlated
    apart from their beams. Block `(i, j)` has the spectrum times `b_i(l) b_j(l)`, which for
    Gaussian beams is the single band form with `fwhm = sqrt((fwhm_i^2 + fwhm_j^2) / 2)`.
    The crude white foreground term is only added to the auto blocks.
    Parameters
    ----------
    shape : tuple[int, int]
        Shape of the maps, which all share a pixelisation.
    pix_arcmin : float
        Pixel size in arcmin.
    fwhms : Sequence[float]
        Beam FWHM of each band in arcmin.
    fg_dl3000 : float, default: 100.0
        Foreground D_l at l=3000 in uK^2 for the auto blocks, see `cmb_cl`.
    dl : np.ndarray, optional
        Lensed CMB D_l indexed by l, see `cmb_cl`.
    Returns
    -------
    cov : np.ndarray
        The `(nband*npix, nband*npix)` covariance in uK^2, bands stacked and each map
        flattened in C order.
    """
    ell = np.arange(2, 10001, dtype=float)
    ix, iy = np.indices(shape)
    xy = np.stack([ix.ravel(), iy.ravel()], axis=1) * np.deg2rad(pix_arcmin / 60.0)
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    rgrid = np.linspace(0, dist.max(), 2000)
    jell = j0(rgrid[:, None] * ell) * ell / (2 * np.pi)
    nb, npix = len(fwhms), dist.shape[0]
    cov = np.zeros((nb * npix, nb * npix))
    for i in range(nb):
        for j in range(i, nb):
            fwhm = np.sqrt((fwhms[i] ** 2 + fwhms[j] ** 2) / 2)
            cl = cmb_cl(ell, fg_dl3000 * (i == j), fwhm, dl)
            block = np.interp(dist, rgrid, jell @ cl)
            cov[i * npix : (i + 1) * npix, j * npix : (j + 1) * npix] = block
            cov[j * npix : (j + 1) * npix, i * npix : (i + 1) * npix] = block.T
    return cov


def ring_cross_spectra(noise: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Ring averaged cross power of the noise realisations of several bands.
    Parameters
    ----------
    noise : np.ndarray
        Shape `(nband, nreal, n, n)`.
    Returns
    -------
    power : np.ndarray
        The 2D power `P_ij(k)` of shape `(nband, nband, n, n)`, so that the covariance
        is `c_ij(dx) = ifft2(P_ij)`. The `k = 0` mode is set to 0.
    ring : np.ndarray
        Integer ring index of each Fourier mode, shape `(n, n)`.
    """
    nb, _, n, _ = noise.shape
    h = np.hanning(n + 2)[1:-1]
    taper = np.outer(h, h)
    ft = np.fft.fft2(taper * noise) / np.sqrt(np.mean(taper**2) * n * n)
    k = np.fft.fftfreq(n) * n
    ring = np.rint(np.hypot(*np.meshgrid(k, k, indexing="ij"))).astype(int)
    power = np.zeros((nb, nb, n, n))
    for r in range(1, ring.max() + 1):
        sel = ring == r
        f = ft[:, :, sel]  # (nb, nreal, nmode)
        pr = np.einsum("ajm,bjm->ab", f, f.conj()).real / (f.shape[1] * f.shape[2])
        power[:, :, sel] = pr[:, :, None]
    return power, ring


def noise_covariance(power: np.ndarray, ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """
    Stationary noise covariance of a set of pixels from the 2D power.
    Parameters
    ----------
    power : np.ndarray
        Output of `ring_cross_spectra`, `(nband, nband, n, n)`.
    ix, iy : np.ndarray
        Pixel indices of the pixels to use, flattened.
    Returns
    -------
    cov : np.ndarray
        `(nband*npix, nband*npix)` covariance in uK^2, bands stacked.
    """
    nb, _, n, _ = power.shape
    c = np.fft.ifft2(power, axes=(2, 3)).real
    dx = (ix[:, None] - ix[None]) % n
    dy = (iy[:, None] - iy[None]) % n
    npix = ix.size
    cov = np.zeros((nb * npix, nb * npix))
    for i in range(nb):
        for j in range(nb):
            cov[i * npix : (i + 1) * npix, j * npix : (j + 1) * npix] = c[i, j][dx, dy]
    return cov


def _one(x: Any, name: str) -> Any:
    """
    The single item of a group argument for a noise model that only takes one map.

    Parameters
    ----------
    x : Any
        A tuple with one entry per map of the group, or a value shared by the group.
    name : str
        Name of the noise model, for the error message.

    Returns
    -------
    item : Any
        `x[0]` if `x` is a tuple, otherwise `x`.

    Raises
    ------
    ValueError
        If `x` is a tuple with more than one entry.
    """
    if not isinstance(x, tuple):
        return x
    if len(x) != 1:
        raise ValueError(f"{name} expects a group containing one map")
    return x[0]


@register_pytree_node_class
class NoiseCMBMap:
    """
    Dense map noise model: white instrument noise from `ivar` plus a CMB covariance.
    The mean of the map is also marginalised over since cutouts have an arbitrary offset.
    This is a registered pytree and only suitable for small maps (the inverse is dense).
    Attributes
    ----------
    ninv : jax.Array
        The `(npix, npix)` inverse covariance. This is a child of the pytree.
    shape : tuple[int, int]
        Shape of the maps this is applied to. This is static pytree data.
    """

    def __init__(self, ninv, shape: tuple[int, int]):
        self.ninv = ninv
        self.shape = shape

    @jit
    def apply_noise(self, dat: tuple[jnp.ndarray, ...]) -> tuple[jnp.ndarray, ...]:
        """
        Apply the inverse covariance to a map.
        Parameters
        ----------
        dat : jax.Array
            Map to filter, with shape `self.shape`.
        Returns
        -------
        dat_filt : jax.Array
            `N^-1 dat` with the same shape as `dat`.
        """
        if len(dat) != 1:
            raise ValueError("NoiseCMBMap expects a group containing one map")
        return ((self.ninv @ dat[0].ravel()).reshape(self.shape),)

    @classmethod
    def compute(
        cls,
        dat: tuple[jnp.ndarray, ...],
        ivar: tuple[jnp.ndarray, ...],
        pix_deg: float,
        cmb_scale: float = 1.0,
        mean_sigma: float = 1e3,
        **kwargs: Any,
    ) -> Self:
        """
        Build the noise model.
        Parameters
        ----------
        dat : jax.Array
            The map, only used for its shape.
        ivar : jax.Array
            Inverse variance of the white noise per pixel. Pixels with 0 get no weight.
        pix_deg : float
            Pixel size in degrees (sign is ignored).
        cmb_scale : float, default: 1.0
            Multiplier on the CMB covariance.
        mean_sigma : float, default: 1e3
            Prior width on the map offset in uK.
        **kwargs
            Passed to `cmb_covariance`, e.g. `fwhm_arcmin` or `dl`.
        Returns
        -------
        noise_model : NoiseCMBMap
            The noise model.
        """
        dat, pix_deg = _one(dat, "NoiseCMBMap"), _one(pix_deg, "NoiseCMBMap")
        ivar = np.asarray(_one(ivar, "NoiseCMBMap"), dtype=float).ravel()
        white = np.where(ivar > 0, 1.0 / np.where(ivar > 0, ivar, 1.0), 1e12)
        cov = cmb_scale * cmb_covariance(
            dat.shape, abs(float(pix_deg)) * 60.0, **kwargs
        )
        cov += np.diag(white) + mean_sigma**2
        return cls(jnp.asarray(np.linalg.inv(cov)), tuple(dat.shape))

    @classmethod
    def sample(
        cls,
        key: jax.Array,
        dat: tuple[jnp.ndarray, ...],
        ivar: tuple[jnp.ndarray, ...],
        pix_deg: float | tuple[float, ...],
        cmb_scale: float = 1.0,
        mean_sigma: float = 0.0,
        **kwargs: Any,
    ) -> tuple[jnp.ndarray, ...]:
        """
        Draw a noise realisation from the same model `compute` uses, minus the mean prior.
        The ivar weighted mean is removed to match `load_maps`, and pixels with no weight are zeroed.
        Parameters
        ----------
        key : jax.Array
            PRNG key.
        dat : tuple[jax.Array, ...]
            The group's one map, only used for its shape.
        ivar : tuple[jax.Array, ...]
            Inverse variance of the white noise per pixel of the map.
        pix_deg : float | tuple[float, ...]
            Pixel size in degrees (sign is ignored).
        cmb_scale : float, default: 1.0
            Multiplier on the CMB covariance.
        mean_sigma : float, default: 0.0
            Ignored, no mean is drawn. Taken so that `compute`'s kwargs can be passed.
        **kwargs
            Passed to `cmb_covariance`, e.g. `fwhm_arcmin` or `dl`.
        Returns
        -------
        noise : tuple[jax.Array, ...]
            A noise map with the shape of the map, in a one-entry tuple.
        """
        _ = mean_sigma
        dat, pix_deg = _one(dat, "NoiseCMBMap"), _one(pix_deg, "NoiseCMBMap")
        ivar = np.asarray(_one(ivar, "NoiseCMBMap"), dtype=float).ravel()
        good = ivar > 0
        cov = cmb_scale * cmb_covariance(
            dat.shape, abs(float(pix_deg)) * 60.0, **kwargs
        )
        cov += np.diag(np.where(good, 1.0 / np.where(good, ivar, 1.0), 0.0))
        # eigh rather than cholesky since the smooth CMB covariance is close to singular
        vals, vecs = np.linalg.eigh(cov)
        white = np.asarray(jax.random.normal(key, (ivar.size,)))
        noise = vecs @ (np.sqrt(np.clip(vals, 0, None)) * white)
        noise -= np.sum(noise * ivar) / np.sum(ivar)
        return (jnp.asarray(np.where(good, noise, 0.0).reshape(dat.shape)),)

    def tree_flatten(self) -> tuple[tuple, tuple[int, int]]:
        return (self.ninv,), self.shape

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> Self:
        return cls(children[0], aux_data)


@register_pytree_node_class
class NoiseSpectrum(NoiseCMBMap):
    """
    Dense map noise model from an empirically measured stationary power spectrum.
    The spectrum is the output of `ring_cross_spectra` for a single band, measured for example
    on control fields of the same map. The mean of the map is marginalised over.
    Only suitable for small maps (the inverse is dense), the pixels must match the spectrum grid.
    Warning
    -------
    Interim model kept for comparisons: it assumes a stationary, periodic noise measured offline
    from control fields or splits. It is not the ACT noise estimate and should be replaced by it.
    """

    @classmethod
    def compute(
        cls,
        dat: tuple[jnp.ndarray, ...],
        ivar: tuple[jnp.ndarray, ...],
        pix_deg: float,
        power_path: str,
        mean_sigma: float = 1e-4,
    ) -> Self:
        """
        Build the noise model.
        Parameters
        ----------
        dat : jax.Array
            The map, only used for its shape which must be that of the spectrum.
        ivar : jax.Array
            Unused, kept so the signature matches `NoiseCMBMap`.
        pix_deg : float
            Unused, the spectrum is already in pixel units.
        power_path : str
            `.npy` file with the `(n, n)` 2D noise power.
        mean_sigma : float, default: 1e-4
            Prior width on the map offset in map units.
        Returns
        -------
        noise_model : NoiseSpectrum
            The noise model.
        """
        _ = (ivar, pix_deg)
        dat = _one(dat, "NoiseSpectrum")
        warnings.warn(
            "NoiseSpectrum is an interim, stationary-noise approximation kept for comparisons "
            "and is not the ACT noise model; do not use it for science results.",
            UserWarning,
            stacklevel=2,
        )
        power = np.load(power_path)
        if tuple(dat.shape) != power.shape:
            raise ValueError(f"Map {dat.shape} does not match spectrum {power.shape}")
        ix, iy = np.indices(dat.shape)
        cov = noise_covariance(power[None, None], ix.ravel(), iy.ravel())
        cov += mean_sigma**2
        return cls(jnp.asarray(np.linalg.inv(cov)), tuple(dat.shape))

    # Cannot draw noise, so map sims fall back to white noise rather than using the CMB model
    sample = None


def read_cov_bundle(
    path: str | Path,
    bands: Sequence[str] | None = None,
    flux_factor: float | Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Read a total covariance bundle of the ACT/SO covariance pipeline in map units and WITCH's layout.

    The bundle (`covariances.npz`) holds `cov`, the total covariance $C_{ab}(k)$ of every pair of
    datasets (bands) on one tile, with shape `(n, n, ny, nx)` in numpy FFT order (no fftshift),
    the apodisation `window` $w$ of the tile, the `datasets` names, the tile's `shape` and
    `wcs_header` and `flux_factor`, the bundle units per map unit of each band. Its convention is
    $C_{ab}(k) = F(a w) F(b w)^* / \langle w^2 \rangle$ with the unnormalised `numpy.fft.fft2`,
    so white noise of pixel variance $s^2$ has $C = s^2 n_{pix}$.
    The result is cached, so a fit that recomputes its noise model does not read it again.

    Parameters
    ----------
    path : str | Path
        Path to the bundle.
    bands : Sequence[str] | None, default: None
        Names from the bundle's `datasets` to use, in the order of the maps they are applied to.
        None uses every band in the bundle's order.
    flux_factor : float | Sequence[float] | None, default: None
        Bundle units per map unit for each band, the covariance is divided by
        `flux_factor[a] * flux_factor[b]`. None uses the bundle's `flux_factor` (Jy/sr per uK_CMB
        for ACT), which gives uK_CMB^2 for maps in uK_CMB, or 1 if the bundle has none.

    Returns
    -------
    cov : np.ndarray
        $C_{ab}(k)$ in map units squared with shape `(n, n, nx, ny)`, transposed to match maps
        loaded as `(x, y)` (see `witch.external.act_map.funcs.load_maps`). It is made exactly
        Hermitian across bands and to satisfy $C(-k) = C(k)^*$, as for a real stationary field.
        Read only.
    window : np.ndarray
        The apodisation window with shape `(nx, ny)`. Read only.

    Raises
    ------
    KeyError
        If a name in `bands` is not one of the bundle's `datasets`.
    """
    ff = (
        None if flux_factor is None else tuple(np.atleast_1d(flux_factor).astype(float))
    )
    # The file's time and size are in the key so a rewritten bundle is read again
    stat = os.stat(path)
    return _read_cov_bundle(
        str(path),
        (stat.st_mtime_ns, stat.st_size),
        None if bands is None else tuple(bands),
        ff,
    )


@lru_cache(maxsize=4)
def _read_cov_bundle(
    path: str,
    version: tuple[int, int],
    bands: tuple[str, ...] | None,
    flux_factor: tuple[float, ...] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Cached implementation of `read_cov_bundle`, which see. Arguments are hashable and
    `version` is the file's modification time and size, only used in the cache key.
    """
    _ = version
    with np.load(path) as bundle:
        names = [str(d) for d in bundle["datasets"]]
        if bands is None:
            idx = list(range(len(names)))
        else:
            missing = [b for b in bands if b not in names]
            if missing:
                raise KeyError(f"Bands {missing} are not in {path}, which has {names}")
            idx = [names.index(b) for b in bands]
        cov = bundle["cov"][np.ix_(idx, idx)]
        window = np.asarray(bundle["window"], dtype=float)
        if flux_factor is None and "flux_factor" in bundle.files:
            flux_factor = bundle["flux_factor"][idx]
    ff = 1.0 if flux_factor is None else np.asarray(flux_factor, dtype=float)
    ff = np.broadcast_to(ff, (len(idx),))
    cov = cov / np.multiply.outer(ff, ff)[:, :, None, None]
    # The bundle is in the FITS (y, x) layout, maps are loaded as (x, y)
    cov, window = np.swapaxes(cov, -1, -2), window.T.copy()
    cov = (cov + np.conj(np.swapaxes(cov, 0, 1))) / 2
    # Value at -k, numpy FFT order puts it at index (-k) mod n on each axis
    cov_neg = np.roll(np.flip(cov, (-2, -1)), 1, (-2, -1))
    cov = (cov + np.conj(cov_neg)) / 2
    cov.setflags(write=False)
    window.setflags(write=False)
    return cov, window


@register_pytree_node_class
class NoiseMapCov:
    r"""
    Multi-band stationary noise model from a measured total covariance in Fourier space.

    The covariance $C_{ab}(k)$ of every pair of bands comes from the ACT/SO covariance pipeline,
    see `read_cov_bundle`. The bands are the maps of one jitkasi `Group`, in the order of `bands`,
    and must be on exactly the bundle's tile. With the residual $r_a$ of band $a$ and the bundle's
    window $w$, $d_a(k) = F(w r_a)(k)$ and

    $$
    \chi^2 = \sum_k d(k)^\dagger C(k)^{-1} d(k), \qquad
    N^{-1} r = w \, \mathrm{Re}\left[n_{pix} F^{-1}\left(C^{-1} F(w r)\right)\right],
    $$

    with $F$ the unnormalised FFT. There is no $1 / \langle w^2 \rangle$ as in the covariance: that
    corrects the power of noise that fills the tile for the taper, but a source in the middle of the
    tile loses nothing to it, so it would make errors too small by $\langle w^2 \rangle^{1/2}$
    (white noise would weigh pixels by more than its inverse variance). The degrees of freedom
    of $\chi^2$ are then $n \sum w^2$ for $n$ bands rather than the number of pixels. Each band's map offset can be marginalised over with a prior of
    width `mean_sigma`, applied with the Woodbury identity. This is a registered pytree.

    Attributes
    ----------
    kernel : jax.Array
        $n_{pix} C(k)^{-1}$ on the `rfft2` half plane, shape
        `(n, n, nx, ny // 2 + 1)`. A child of the pytree.
    window : jax.Array
        The apodisation window $w$, shape `(nx, ny)`. A child of the pytree.
    offsets : jax.Array | None
        $N_0^{-1} T$, the noise model without the offset prior applied to each band's unit
        offset template, shape `(n, n, nx, ny)` (template, band, x, y).
        None if the offsets are not marginalised. A child of the pytree.
    offset_weight : jax.Array | None
        $(\sigma^{-2} I + T^T N_0^{-1} T)^{-1}$, shape `(n, n)`. None if `offsets` is.
        A child of the pytree.
    shape : tuple[int, int]
        Shape of the maps, `(nx, ny)`. Static pytree data.
    """

    def __init__(
        self,
        kernel: jax.Array,
        window: jax.Array,
        offsets: jax.Array | None,
        offset_weight: jax.Array | None,
        shape: tuple[int, int],
    ):
        self.kernel = kernel
        self.window = window
        self.offsets = offsets
        self.offset_weight = offset_weight
        self.shape = shape

    def _apply_cov(self, dat: jax.Array) -> jax.Array:
        """
        Apply the inverse covariance without the offset prior, $N_0^{-1}$.

        Parameters
        ----------
        dat : jax.Array
            The bands stacked, shape `(n, nx, ny)`.

        Returns
        -------
        dat_filt : jax.Array
            $N_0^{-1}$ `dat`, shape `(n, nx, ny)`.
        """
        ft = jnp.fft.rfft2(self.window * dat)
        ft = jnp.einsum("abxy,bxy->axy", self.kernel, ft)
        return self.window * jnp.fft.irfft2(ft, s=self.shape)

    @jit
    def apply_noise(self, dat: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        """
        Apply the inverse covariance to the maps of a group.

        Parameters
        ----------
        dat : tuple[jax.Array, ...]
            One map per band, each with shape `self.shape`.

        Returns
        -------
        dat_filt : tuple[jax.Array, ...]
            $N^{-1}$ `dat`, with the same shapes as `dat`.
        """
        if len(dat) != self.kernel.shape[0]:
            raise ValueError(
                f"NoiseMapCov has {self.kernel.shape[0]} bands, got {len(dat)} maps"
            )
        stacked = jnp.stack(dat)
        out = self._apply_cov(stacked)
        if self.offsets is not None:
            proj = jnp.einsum("tbxy,bxy->t", self.offsets, stacked)
            out = out - jnp.einsum(
                "tbxy,t->bxy", self.offsets, self.offset_weight @ proj
            )
        return tuple(out)

    @staticmethod
    def _check_maps(dat: tuple[jax.Array, ...], cov: np.ndarray) -> None:
        """
        Check that a group's maps match the bands and tile of a covariance.

        Parameters
        ----------
        dat : tuple[jax.Array, ...]
            The maps of the group.
        cov : np.ndarray
            The covariance from `read_cov_bundle`, shape `(n, n, nx, ny)`.

        Raises
        ------
        ValueError
            If the number of maps or their shape does not match.
        """
        if len(dat) != cov.shape[0]:
            raise ValueError(
                f"The covariance has {cov.shape[0]} bands but the group has {len(dat)} maps, "
                "select the group's bands with `bands`"
            )
        for d in dat:
            if tuple(d.shape) != cov.shape[2:]:
                raise ValueError(
                    f"Map of shape {tuple(d.shape)} is not on the covariance tile {cov.shape[2:]}, "
                    "the data must be cut to the bundle's tile"
                )

    @classmethod
    def compute(
        cls,
        dat: tuple[jax.Array, ...],
        path: str,
        bands: Sequence[str] | None = None,
        flux_factor: float | Sequence[float] | None = None,
        mean_sigma: float = np.inf,
    ) -> Self:
        """
        Build the noise model from a covariance bundle.
        It does not depend on the data, so re-estimating it from residuals gives the same model.

        Parameters
        ----------
        dat : tuple[jax.Array, ...]
            The maps of the group, one per band. Only used to check their number and shape.
        path : str
            Path to the covariance bundle, see `read_cov_bundle`.
        bands : Sequence[str] | None, default: None
            The bundle's names of the group's bands, in the order of the maps.
            None uses every band in the bundle's order.
        flux_factor : float | Sequence[float] | None, default: None
            Bundle units per map unit of each band, see `read_cov_bundle`.
        mean_sigma : float, default: np.inf
            Prior width on each band's map offset in map units, added to the covariance.
            The default marginalises the offsets, which matches maps with their mean subtracted.
            0 adds nothing and keeps the measured covariance, whose `k = 0` mode holds the
            scatter of the tile mean; use it when offsets are fitted (the WITCH default then).

        Returns
        -------
        noise_model : NoiseMapCov
            The noise model.

        Raises
        ------
        ValueError
            If the maps don't match the bundle, `mean_sigma` is negative, or the covariance is
            not positive definite at every Fourier mode.
        """
        cov, window = read_cov_bundle(path, bands, flux_factor)
        cls._check_maps(dat, cov)
        if mean_sigma < 0:
            raise ValueError(f"mean_sigma must be >= 0, got {mean_sigma}")
        cov_k = np.moveaxis(cov, (0, 1), (-2, -1))
        n_bad = int(np.sum(np.linalg.eigvalsh(cov_k)[..., 0] <= 0))
        if n_bad:
            raise ValueError(
                f"The covariance in {path} is not positive definite at {n_bad} Fourier modes"
            )
        cinv = np.moveaxis(np.linalg.inv(cov_k), (-2, -1), (0, 1))
        cinv = (cinv + np.conj(np.swapaxes(cinv, 0, 1))) / 2
        shape = tuple(int(s) for s in window.shape)
        kernel = cinv[..., : shape[1] // 2 + 1] * window.size
        noise = cls(jnp.asarray(kernel), jnp.asarray(window), None, None, shape)
        if mean_sigma == 0:
            return noise
        nband = cov.shape[0]
        templates = jnp.broadcast_to(
            jnp.eye(nband)[:, :, None, None], (nband, nband) + shape
        )
        offsets = jax.vmap(noise._apply_cov)(templates)
        tnt = jnp.einsum("tbxy,sbxy->ts", templates, offsets)
        offset_weight = jnp.linalg.inv(tnt + jnp.eye(nband) / mean_sigma**2)
        return cls(noise.kernel, noise.window, offsets, offset_weight, shape)

    @classmethod
    def sample(
        cls,
        key: jax.Array,
        dat: tuple[jax.Array, ...],
        path: str,
        bands: Sequence[str] | None = None,
        flux_factor: float | Sequence[float] | None = None,
        mean_sigma: float = np.inf,
    ) -> tuple[jax.Array, ...]:
        r"""
        Draw correlated noise for every band of a group from the covariance.
        With $L(k)$ the Cholesky factor of $C(k)$ and $\xi$ unit white noise in each band, the
        noise is $F^{-1}(L F(\xi)) / \sqrt{n_{pix}}$, a periodic realisation on the tile.
        No mean is removed: the draw includes the scatter of the tile mean.

        Parameters
        ----------
        key : jax.Array
            PRNG key.
        dat : tuple[jax.Array, ...]
            The maps of the group, only used for their number, shape and dtype.
        path : str
            Path to the covariance bundle, see `read_cov_bundle`.
        bands : Sequence[str] | None, default: None
            The bundle's names of the group's bands, see `compute`.
        flux_factor : float | Sequence[float] | None, default: None
            Bundle units per map unit of each band, see `read_cov_bundle`.
        mean_sigma : float, default: np.inf
            Ignored, no offset is drawn. Taken so that `compute`'s kwargs can be passed.

        Returns
        -------
        noise : tuple[jax.Array, ...]
            One noise map per band, with the shapes of `dat`.
        """
        _ = mean_sigma
        cov, _ = read_cov_bundle(path, bands, flux_factor)
        cls._check_maps(dat, cov)
        shape = cov.shape[2:]
        chol = np.linalg.cholesky(np.moveaxis(cov, (0, 1), (-2, -1)))
        chol = jnp.asarray(chol[:, : shape[1] // 2 + 1])
        white = jax.random.normal(key, (len(dat),) + shape, dtype=dat[0].dtype)
        ft = jnp.einsum("xyab,bxy->axy", chol, jnp.fft.rfft2(white))
        return tuple(jnp.fft.irfft2(ft, s=shape) / np.sqrt(np.prod(shape)))

    def tree_flatten(self) -> tuple[tuple, tuple[int, int]]:
        return (self.kernel, self.window, self.offsets, self.offset_weight), self.shape

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> Self:
        return cls(*children, aux_data)

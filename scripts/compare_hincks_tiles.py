"""
Compare the covariance of the A399-401 y-map from all 8 perimeter tiles with the 7 tiles of
Hincks et al. 2022, who excluded the eastern one by eye for dust, and what it does to the fit.

Every covariance comes from `witch.covariance.make_covariance` with their taper (29 pixels) and
smoothing (direct, 1.5 pixels). Dropping each other tile in turn gives the scatter to expect from
the choice of tiles. Their 'Ellip-beta, no bridge' and 'Ellip-beta + mesa' models are then fit
with each covariance by least squares.

Example:
    python scripts/compare_hincks_tiles.py
"""

import argparse
import json
import tempfile
from itertools import pairwise
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import stats
from scipy.optimize import least_squares

from witch.covariance import Band, Settings, make_covariance

YMAP = "/mnt/welch/ACT/bridge/comptonY/act_planck_sr_br_1.0_s19_y_map.fits"
SCALE = 1e5  # fit in units of 1e-5 y
PIX = 0.5  # arcmin
FWHM = 1.65  # arcmin
# Hincks Table 2, Ellip-beta + mesa: RA, Dec, A (1e-5), beta, rc ('), theta (deg), R
CLUSTERS = [
    44.751,
    13.572,
    12.6,
    0.82,
    2.6,
    -57,
    0.82,
    44.473,
    13.03,
    8.1,
    0.81,
    3.0,
    -47,
    0.93,
]
MESA = [44.68, 13.37, 1.1, 12.3, 10.8]  # RA, Dec, A (1e-5), l0 ('), w0 (')
NAMES = [
    f"{c}_{p}"
    for c in ("A401", "A399")
    for p in ("ra", "dec", "A", "beta", "rc", "theta", "R")
]
NAMES += ["a", "b", "c", "mesa_ra", "mesa_dec", "mesa_A", "l0", "w0"]


class Fitter:
    """
    Least squares fits of the Hincks models to the cluster tile with a given covariance.

    Parameters
    ----------
    tile : np.ndarray
        The y-map on the cluster tile in units of 1e-5.
    ra, dec : np.ndarray
        Coordinates of its pixels in degrees.
    window : np.ndarray
        The tile window.
    """

    def __init__(self, tile, ra, dec, window):
        self.window = window  # not normalised, see `witch.noise.NoiseMapCov`
        self.neff = np.sum(window**2)
        self.data = tile
        self.ra0, self.dec0 = ra.mean(), dec.mean()
        self.cos = np.cos(np.deg2rad(self.dec0))
        self.x = -(ra - self.ra0) * self.cos * 60  # arcmin, west positive
        self.y = (dec - self.dec0) * 60
        ky = np.fft.fftfreq(tile.shape[0], PIX)[:, None]
        kx = np.fft.fftfreq(tile.shape[1], PIX * self.cos)[None, :]
        sigma = FWHM / np.sqrt(8 * np.log(2))
        self.beam = np.exp(-2 * np.pi**2 * sigma**2 * (kx**2 + ky**2))

    def offset(self, ra, dec):
        """West and north offset in arcmin of a sky position from the tile centre."""
        return -(ra - self.ra0) * self.cos * 60, (dec - self.dec0) * 60

    def model(self, p):
        """Beam convolved clusters and bridge plus a plane for the parameters in `NAMES` order."""
        sky = np.zeros_like(self.data)
        centres = []
        for ra, dec, amp, beta, rc, theta, ratio in (p[:7], p[7:14]):
            x0, y0 = self.offset(ra, dec)
            centres.append((x0, y0))
            c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
            dx, dy = self.x - x0, self.y - y0
            major, minor = c * dx + s * dy, -s * dx + c * dy
            sky += amp * (1 + (major**2 + (minor / ratio) ** 2) / rc**2) ** (
                (1 - 3 * beta) / 2
            )
        if len(p) > 17:
            ra, dec, amp, l0, w0 = p[17:]
            x0, y0 = self.offset(ra, dec)
            axis = np.subtract(*centres)
            c, s = axis / np.hypot(*axis)
            dx, dy = self.x - x0, self.y - y0
            sky += amp / (
                1 + ((c * dx + s * dy) / l0) ** 8 + ((-s * dx + c * dy) / w0) ** 8
            )
        sky = np.fft.ifft2(np.fft.fft2(sky) * self.beam).real
        return sky + p[14] + p[15] * self.x / 64 + p[16] * self.y / 64

    def fit(self, cov, bridge, start=None):
        """
        Fit one model.

        Parameters
        ----------
        cov : np.ndarray
            `(ny, nx)` covariance in y units, bundle convention.
        bridge : bool
            Include the mesa.
        start : np.ndarray | None
            Starting parameters, Hincks Table 2 by default.

        Returns
        -------
        best, errors : np.ndarray
            Parameters and their errors from the Jacobian.
        chi2 : float
            Minimum chi2.
        """
        root = 1 / np.sqrt(cov.real * SCALE**2)

        def residual(p):
            ft = np.fft.fft2((self.data - self.model(p)) * self.window) * root
            return np.concatenate([ft.real.ravel(), ft.imag.ravel()])

        p0 = np.array(CLUSTERS + [0, 0, 0] + (MESA if bridge else []), float)
        p0 = p0 if start is None else np.asarray(start, float)
        lo = [44, 12.5, 0, 0.35, 0.3, -90, 0.4] * 2 + [-5] * 3 + [44, 12.5, -10, 1, 1]
        hi = [45.2, 14.2, 50, 3, 15, 0, 1.0] * 2 + [5] * 3 + [45.2, 14.2, 20, 18, 30]
        n = len(p0)
        p0 = np.clip(p0, np.array(lo[:n]) + 1e-3, np.array(hi[:n]) - 1e-3)
        scale = np.array(
            [0.01, 0.01, 1, 0.1, 0.5, 10, 0.1] * 2 + [0.1] * 3 + [0.05, 0.05, 0.3, 1, 1]
        )
        res = least_squares(
            residual, p0, bounds=(lo[:n], hi[:n]), x_scale=scale[:n], diff_step=1e-5
        )
        errors = np.sqrt(np.diag(np.linalg.pinv(res.jac.T @ res.jac)))
        return res.x, errors, 2 * res.cost


def raw_tests(tile, window):
    """Nominal KS p-value and AD statistic of the raw untapered pixels, as in the paper."""
    v = tile[window >= 1]
    z = np.sort((v - v.mean()) / v.std(ddof=1))
    i = np.arange(1, z.size + 1)
    ad = (
        -z.size
        - np.sum((2 * i - 1) * (stats.norm.logcdf(z) + stats.norm.logsf(z[::-1])))
        / z.size
    )
    return float(stats.kstest(z, "norm").pvalue), float(ad)


def main() -> None:
    """Make the covariances, fit with each and write a summary."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ymap", default=YMAP)
    ap.add_argument(
        "--out", type=Path, default=Path("reports/noise_map_cov/hincks_tiles")
    )
    ap.add_argument(
        "--debug", action="store_true", help="only the 8 and 7 tile covariances"
    )
    args = ap.parse_args()
    hdu = fits.open(args.ymap)[0]
    ymap, header = hdu.data, hdu.header
    wcs = WCS(header)
    ra0, dec0 = wcs.wcs_pix2world([[383, 383]], 0)[0]
    common = {
        "width": 255.4 * PIX / 60,
        "apod_pix": 29,
        "smooth_method": "direct",
        "smooth_total_pix": 1.5,
    }
    with tempfile.TemporaryDirectory() as tmp:
        ivar = f"{tmp}/ivar.fits"
        fits.writeto(ivar, np.ones_like(ymap), header)
        band = [Band("y", args.ymap, ivar)]

        def cov(**kw):
            return make_covariance(band, Settings(ra0, dec0, **(common | kw)))

        bundles = {"all 8": cov(), "Hincks 7 (no E)": cov(exclude=("E",))}
        labels = [str(x) for x in bundles["all 8"]["background_labels"]]
        if not args.debug:
            bundles |= {f"no {x}": cov(exclude=(x,)) for x in labels if x != "E"}
            bundles["all 8, WITCH defaults"] = cov(
                smooth_method="relative", smooth_total_pix=1.25, apod_pix=20
            )
    ref = bundles["all 8"]
    window, shape = ref["window"], ref["window"].shape
    print(
        "tile",
        shape,
        "untapered",
        int((window >= 1).sum()),
        "interior width",
        int((window[127] >= 1).sum()),
    )

    # Tiles: p-values and power relative to the Hincks seven
    ky = np.fft.fftfreq(shape[0], np.deg2rad(PIX / 60))[:, None]
    kx = np.fft.fftfreq(shape[1], np.deg2rad(PIX / 60) * np.cos(np.deg2rad(dec0)))[
        None, :
    ]
    ell = 2 * np.pi * np.hypot(kx, ky)
    edges = [100, 500, 1000, 2000, 3000, 5000, 8000, 12000]
    spectra, tests = {}, {}
    norm = np.mean(window**2)
    print(
        f"{'tile':8s} {'std':>6s} KS filt | raw KS   raw AD stat | power / mean of the Hincks 7, by ell bin {edges}"
    )
    for lab, (ra, dec) in zip(labels + ["cluster"], [*ref["background"], (ra0, dec0)]):
        x, y = np.rint(wcs.wcs_world2pix([[ra, dec]], 0)[0]).astype(int)
        tile = ymap[y - 127 : y + 128, x - 127 : x + 128]
        spectra[lab] = np.abs(np.fft.fft2(tile * window)) ** 2 / norm
        tests[lab] = (tile[window >= 1].std() * 1e6, *raw_tests(tile, window))
    mean7 = np.mean([spectra[x] for x in labels if x != "E"], axis=0)
    masks = [(ell >= lo) & (ell < hi) for lo, hi in pairwise(edges)]
    ratios = {}
    for i, lab in enumerate(labels + ["cluster"]):
        ratios[lab] = [float(spectra[lab][m].sum() / mean7[m].sum()) for m in masks]
        std, ks, ad = tests[lab]
        print(
            f"{lab:8s} {std:6.2f} {ref['ks_pvalue'][i, 0]:.3f}   | {ks:.1e} {ad:6.2f}      | "
            + " ".join(f"{r:5.2f}" for r in ratios[lab])
        )

    print("\ncovariance / Hincks 7, by ell bin")
    c7 = bundles["Hincks 7 (no E)"]["cov"][0, 0].real
    cov_ratio = {}
    for name, b in bundles.items():
        c = b["cov"][0, 0].real
        cov_ratio[name] = [float(np.mean(c[m] / c7[m])) for m in masks]
        print(f"{name:24s}" + " ".join(f"{r:6.3f}" for r in cov_ratio[name]))

    tile = ymap[383 - 127 : 383 + 128, 383 - 127 : 383 + 128] * SCALE
    yy, xx = np.mgrid[256:511, 256:511]
    sky = wcs.wcs_pix2world(np.stack([xx.ravel(), yy.ravel()], -1), 0)
    ra, dec = sky[:, 0].reshape(shape), sky[:, 1].reshape(shape)
    result = {}
    print(
        f"\n{'fit':24s} {'chi2r':>6s} {'W':>6s}  mesa A       A401 A       A399 A       A401 beta    l0      w0"
    )
    for name, b in bundles.items():
        fitter = Fitter(tile, ra, dec, b["window"])
        c = b["cov"][0, 0]
        chi1 = fitter.fit(c, False)[2]
        p2, e2, chi2 = fitter.fit(c, True)
        # The mesa fit has local minima ~10 above the best one, so try other shapes
        for l0, w0 in ((9, 9), (12, 8), (14, 12), (8, 12)):
            start = np.concatenate([p2[:17], MESA[:3], [l0, w0]])
            alt = fitter.fit(c, True, start)
            if alt[2] < chi2 - 1e-3:
                p2, e2, chi2 = alt
        result[name] = {
            "W": chi1 - chi2,
            "chi2r": chi2 / (fitter.neff - 22),
            "par": dict(zip(NAMES, p2)),
            "err": dict(zip(NAMES, e2)),
        }
        v = {
            k: f"{p2[NAMES.index(k)]:5.2f}±{e2[NAMES.index(k)]:4.2f}"
            for k in ("mesa_A", "A401_A", "A399_A", "A401_beta", "l0", "w0")
        }
        print(
            f"{name:24s} {chi2 / (fitter.neff - 22):6.3f} {chi1 - chi2:6.1f}  "
            + "  ".join(v.values()),
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(
        json.dumps(
            {"edges": edges, "tiles": ratios, "cov_ratio": cov_ratio, "fits": result},
            default=float,
        )
    )


if __name__ == "__main__":
    main()

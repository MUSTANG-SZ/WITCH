"""
Check the normality test of `witch.covariance` (KS on tiles filtered by C^-1/2) against the same
test on the raw tile pixels.

Size: Gaussian maps drawn from a measured bundle's covariance, interpolated onto a map holding the
cluster tile and its 8 neighbours (so tiles are not periodic), go through `make_covariance` with
automatic background tiles; the p-values of all 9 tiles should be uniform.
Power: a beam-sized source is added to one background tile at increasing amplitude.

Example:
    python scripts/check_covariance_normality.py --bundle ~/outputs/noise_cov_A3016-3017/covariances.npz
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.interpolate import RegularGridInterpolator

from witch.covariance import Band, Settings, make_covariance
from witch.covariance.bundle import ks_pvalues

PIX_ARCMIN = 0.5


def tile_power(bundle: dict) -> np.ndarray:
    """
    Per-pixel power `P = C / npix` of a bundle in map units, `(n, n, ny, nx)`.

    Parameters
    ----------
    bundle : dict
        Arrays of a bundle `.npz`.

    Returns
    -------
    power : np.ndarray
        The power, fftshifted so zero frequency is at the centre.
    """
    ff = bundle["flux_factor"]
    cov = bundle["cov"] / np.multiply.outer(ff, ff)[..., None, None]
    return np.fft.fftshift(cov / np.prod(cov.shape[-2:]), axes=(-2, -1))


def gaussian_maps(power: np.ndarray, shape: tuple[int, int], seed: int) -> np.ndarray:
    """
    Gaussian maps on a grid of `shape` pixels with the tile power interpolated in frequency.

    Parameters
    ----------
    power : np.ndarray
        `(n, n, ty, tx)` fftshifted power from `tile_power` (odd tile axes).
    shape : tuple[int, int]
        Output `(ny, nx)`, odd.
    seed : int
        Random seed.

    Returns
    -------
    maps : np.ndarray
        `(n, ny, nx)` maps.
    """
    n = power.shape[0]
    grid = [np.fft.fftshift(np.fft.fftfreq(s)) for s in power.shape[-2:]]
    ky, kx = (np.fft.fftfreq(s) for s in shape)
    points = np.stack(np.meshgrid(ky, kx, indexing="ij"), axis=-1)
    big = np.zeros((*shape, n, n), dtype=complex)
    for a in range(n):
        for b in range(n):
            for part, unit in ((power[a, b].real, 1), (power[a, b].imag, 1j)):
                interp = RegularGridInterpolator(
                    grid, part, bounds_error=False, fill_value=None
                )
                big[..., a, b] += unit * interp(points)
    chol = np.linalg.cholesky(big)
    white = np.fft.fft2(
        np.random.default_rng(seed).standard_normal((n, *shape)), axes=(-2, -1)
    )
    return np.fft.ifft2(np.einsum("yxab,byx->ayx", chol, white), axes=(-2, -1)).real


def car_header(shape: tuple[int, int], ra: float, dec: float) -> fits.Header:
    """
    CAR header with `(ra, dec)` at the centre of the central pixel.

    Parameters
    ----------
    shape : tuple[int, int]
        Map `(ny, nx)`.
    ra, dec : float
        Centre in degrees.

    Returns
    -------
    header : fits.Header
        The header.
    """
    cdelt = PIX_ARCMIN / 60
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---CAR", "DEC--CAR"]
    wcs.wcs.cdelt = [-cdelt, cdelt]
    wcs.wcs.crval = [0, 0]
    wcs.wcs.crpix = [shape[1] // 2 + 1 + ra / cdelt, shape[0] // 2 + 1 - dec / cdelt]
    header = wcs.to_header()
    header["BUNIT"] = "uK"
    return header


def source(shape: tuple[int, int], y: int, x: int, fwhm_pix: float) -> np.ndarray:
    """
    Unit-peak Gaussian beam at pixel `(y, x)`.

    Parameters
    ----------
    shape : tuple[int, int]
        Map `(ny, nx)`.
    y, x : int
        Centre pixel.
    fwhm_pix : float
        Beam FWHM in pixels.

    Returns
    -------
    beam : np.ndarray
        The source map.
    """
    yy, xx = np.indices(shape)
    sigma = fwhm_pix / np.sqrt(8 * np.log(2))
    return np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma**2))


def run_maps(
    maps: np.ndarray, root: Path, names: list[str], ra: float, dec: float, width: float
) -> dict:
    """
    Write maps with unit inverse variance and make their covariance with automatic tiles.

    Parameters
    ----------
    maps : np.ndarray
        `(n, ny, nx)` maps.
    root : Path
        Directory for the FITS files.
    names : list[str]
        Band names.
    ra, dec, width : float
        Cluster tile centre and width in degrees.

    Returns
    -------
    bundle : dict
        From `make_covariance`, plus `raw_pvalue`: the test without the filter.
    """
    header = car_header(maps.shape[-2:], ra, dec)
    bands = []
    for name, m in zip(names, maps):
        fits.writeto(
            root / f"{name}.fits", m.astype(np.float32), header, overwrite=True
        )
        fits.writeto(
            root / f"{name}_ivar.fits",
            np.ones_like(m, np.float32),
            header,
            overwrite=True,
        )
        bands.append(
            Band(name, str(root / f"{name}.fits"), str(root / f"{name}_ivar.fits"))
        )
    out = make_covariance(bands, Settings(ra, dec, width=width))
    out["raw_pvalue"] = raw_pvalues(out, maps, header)
    return out


def raw_pvalues(out: dict, maps: np.ndarray, header: fits.Header) -> np.ndarray:
    """
    The same test with an identity filter (only the mean removed).

    Parameters
    ----------
    out : dict
        Bundle from `make_covariance` on these maps.
    maps : np.ndarray
        `(n, ny, nx)` maps.
    header : fits.Header
        Their header.

    Returns
    -------
    pvalues : np.ndarray
        `(ntile + 1, n)`, background tiles then the cluster tile.
    """
    n = maps.shape[0]
    shape = tuple(int(s) for s in out["shape"])
    identity = np.broadcast_to(np.eye(n), (*shape, n, n)).copy()
    identity[0, 0] = 0
    wcs = WCS(header)
    centres = list(out["background"]) + [None]
    rows = []
    for c in centres:
        if c is None:
            cy, cx = maps.shape[-2] // 2, maps.shape[-1] // 2
        else:
            cx, cy = np.rint(wcs.wcs_world2pix([c], 0)[0]).astype(int)
        y0, x0 = cy - shape[0] // 2, cx - shape[1] // 2
        tile = maps[:, y0 : y0 + shape[0], x0 : x0 + shape[1]]
        rows.append(ks_pvalues(tile, out["window"], identity))
    return np.array(rows)


INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE = "#257de0", "#f47230"


def _style(ax) -> None:
    """
    Recessive grid and axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes.
    """
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)


def plot(summary: dict, path: Path) -> None:
    """
    Plot the p-value distributions on Gaussian maps and the power against source amplitude.

    Parameters
    ----------
    summary : dict
        From `main`.
    path : Path
        Output PNG.
    """
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    _style(ax1)
    _style(ax2)
    ax1.plot([0, 1], [0, 1], color=INK_2, lw=1, ls="--")
    ax1.text(0.62, 0.55, "uniform", color=INK_2, rotation=37, fontsize=9)
    curves = [
        (summary["size"]["filtered"], BLUE, "filtered"),
        (summary["size"]["raw"], ORANGE, "raw pixels"),
    ]
    ax1.annotate("raw pixels", (0.08, 0.93), color=INK, fontsize=10)
    ax1.annotate("filtered by C$^{-1/2}$", (0.1, 0.55), color=INK, fontsize=10)
    for size, color, label in curves:
        p = np.sort(np.array(size["pvalues"]).ravel())
        cdf = np.arange(1, p.size + 1) / p.size
        ax1.step(np.append(p, 1), np.append(cdf, 1), where="post", color=color, lw=2)
    ax1.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="p-value",
        ylabel="fraction of tiles and bands",
    )
    n = summary["size"]["filtered"]["n"]
    ax1.set_title(f"Gaussian maps: {n} KS p-values", color=INK, fontsize=11, loc="left")
    handles = [plt.Line2D([], [], color=c, lw=2) for _, c, _ in curves]
    ax1.legend(
        handles,
        [lab for *_, lab in curves],
        loc="lower right",
        frameon=False,
        labelcolor=INK,
    )

    amps = [0.0] + list(summary["power"]["amps"])
    x = np.arange(len(amps))
    band = summary["names"][-1]
    ax2.plot(
        x,
        summary["power"]["ks"],
        color=BLUE,
        lw=2,
        marker="o",
        ms=8,
        mec="white",
        mew=2,
    )
    ax2.axhline(0.05, color=INK_2, lw=1, ls="--")
    ax2.text(x[-1], 0.06, "p = 0.05", color=INK_2, fontsize=9, ha="right")
    ax2.axhline(1 / 1001, color=INK_2, lw=1, ls=":")
    ax2.text(x[0], 1.25e-3, "floor of the simulated null", color=INK_2, fontsize=9)
    ax2.set(
        yscale="log",
        ylim=(7e-4, 1.5),
        xticks=x,
        xticklabels=[f"{a:g}\n{a * summary['mjy_per_peak']:.0f}" for a in amps],
    )
    ax2.set(xlabel="source peak (uK), and flux (mJy)", ylabel=f"p-value, {band}")
    ax2.set_title(
        "Filtered KS test, one source in one tile", color=INK, fontsize=11, loc="left"
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarise(pvalues: np.ndarray) -> dict:
    """
    Rejection rates of a set of p-values.

    Parameters
    ----------
    pvalues : np.ndarray
        The p-values.

    Returns
    -------
    summary : dict
        Count, fractions below 0.05 and 0.01, median, and the values.
    """
    return {
        "n": int(pvalues.size),
        "frac_below_0.05": float(np.mean(pvalues < 0.05)),
        "frac_below_0.01": float(np.mean(pvalues < 0.01)),
        "median": float(np.median(pvalues)),
        "pvalues": pvalues.tolist(),
    }


def main() -> None:
    """Run the size and power checks, write a summary and plot it."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--bundle", type=Path, required=True, help="measured bundle to draw from"
    )
    p.add_argument(
        "--nseed", type=int, default=100, help="Gaussian map sets for the size"
    )
    p.add_argument(
        "--amps",
        type=float,
        nargs="+",
        default=[200, 400, 600, 800, 1000, 1500, 2000],
        help="source peaks in map units (uK)",
    )
    p.add_argument("--fwhm", type=float, default=1.4, help="source FWHM in arcmin")
    p.add_argument(
        "--out", type=Path, default=Path("reports/noise_map_cov/normality.json")
    )
    p.add_argument("--debug", action="store_true", help="3 seeds and 2 amplitudes")
    p.add_argument(
        "--plot-only", action="store_true", help="only plot an existing --out"
    )
    args = p.parse_args()
    if args.plot_only:
        plot(json.loads(args.out.read_text()), args.out.with_suffix(".png"))
        return
    if args.debug:
        args.nseed, args.amps = 3, args.amps[:2]

    with np.load(args.bundle) as b:
        bundle = {k: b[k] for k in b.files}
    names = [str(n) for n in bundle["datasets"]]
    power = tile_power(bundle)
    tile = np.array(power.shape[-2:])
    shape = tuple(int(s) for s in 3 * tile + 40)
    width = tile[0] * PIX_ARCMIN / 60
    ra, dec = 36.0, -42.0
    # Flux of a unit-peak source: Jy/sr per map unit times the beam solid angle, in mJy
    sigma = np.deg2rad(args.fwhm / 60) / np.sqrt(8 * np.log(2))
    mjy = float(bundle["flux_factor"][-1] * 2 * np.pi * sigma**2 * 1e3)
    summary = {
        "bundle": str(args.bundle),
        "names": names,
        "tile": tile.tolist(),
        "mjy_per_peak": mjy,
    }

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        filtered, raw = [], []
        for seed in range(args.nseed):
            out = run_maps(
                gaussian_maps(power, shape, seed), root, names, ra, dec, width
            )
            filtered.append(out["ks_pvalue"])
            raw.append(out["raw_pvalue"])
            print(
                f"seed {seed}: min p filtered {filtered[-1].min():.3f}, raw {raw[-1].min():.3f}"
            )
        summary["size"] = {
            kind: summarise(np.concatenate(v))
            for kind, v in (("filtered", filtered), ("raw", raw))
        }

        # Power: a source in the last band, in the tile east of the cluster tile
        maps = gaussian_maps(power, shape, 1000)
        cy, sx = shape[0] // 2, shape[1] // 2 - int(tile[1])  # RA decreases with x
        template = source(shape, cy, sx, args.fwhm / PIX_ARCMIN)
        sky = WCS(car_header(shape, ra, dec)).wcs_pix2world([[sx, cy]], 0)[0]
        summary["power"] = {"amps": args.amps, "ks": []}
        for amp in [0.0] + list(args.amps):
            injected = maps.copy()
            injected[-1] += amp * template
            out = run_maps(injected, root, names, ra, dec, width)
            t = int(np.argmin(np.hypot(*(out["background"] - sky).T)))
            summary["power"]["ks"].append(float(out["ks_pvalue"][t, -1]))
            print(
                f"source {amp:5.0f} uK ({amp * mjy:4.0f} mJy): "
                f"KS {summary['power']['ks'][-1]:.3f}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary))
    plot(summary, args.out.with_suffix(".png"))
    for kind, s in summary["size"].items():
        print(
            f"{kind}: {s['n']} p-values, p<0.05 {s['frac_below_0.05']:.1%}, "
            f"p<0.01 {s['frac_below_0.01']:.1%}, median {s['median']:.3f}"
        )


if __name__ == "__main__":
    main()

"""
Check `witch.noise.NoiseMapCov` on a covariance bundle of the ACT/SO covariance pipeline.

Draws noise from the bundle with `NoiseMapCov.sample` and reports chi2/dof under the joint model,
each single band and the joint model with the cross-band covariance set to 0; checks that
r^T N^-1 r equals the pipeline's Fourier sum; times `apply_noise`; and plots the auto spectra, the
cross-band coherence, a draw and the chi2 distributions.

Example:
    python scripts/check_noise_map_cov.py ~/outputs/noise_cov_A3016-3017/covariances.npz \
        --outdir reports/noise_map_cov
"""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from witch.noise import NoiseMapCov, read_cov_bundle


def _parser() -> argparse.ArgumentParser:
    """
    Command line interface.

    Returns
    -------
    parser : argparse.ArgumentParser
        The parser.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("bundle", type=Path, help="covariances.npz from the pipeline")
    p.add_argument("--outdir", type=Path, default=Path("reports/noise_map_cov"))
    p.add_argument("--nsim", type=int, default=100, help="number of noise draws")
    p.add_argument("--ngrad", type=int, default=20, help="maps in the timed vmap")
    p.add_argument("--debug", action="store_true", help="5 draws and 2 timed maps")
    return p


def chi2(noise: NoiseMapCov, maps: tuple[jax.Array, ...]) -> float:
    """
    chi2 = r^T N^-1 r of a group of maps.

    Parameters
    ----------
    noise : NoiseMapCov
        The noise model.
    maps : tuple[jax.Array, ...]
        One map per band, in the (x, y) layout.

    Returns
    -------
    chi2 : float
        The chi-squared.
    """
    return float(sum(jnp.sum(m * f) for m, f in zip(maps, noise.apply_noise(maps))))


def fourier_chi2(bundle: Path, resid: np.ndarray) -> float:
    """
    chi2 = sum_k d^H C^-1 d with d = F(window * resid), straight from the bundle in its FITS layout.

    Parameters
    ----------
    bundle : Path
        The covariance bundle.
    resid : np.ndarray
        Residual maps in uK_CMB, `(n, ny, nx)`.

    Returns
    -------
    chi2 : float
        The chi-squared.
    """
    with np.load(bundle) as b:
        ff, w = b["flux_factor"], b["window"]
        cov = b["cov"] / np.multiply.outer(ff, ff)[:, :, None, None]
    d = np.moveaxis(np.fft.fft2(w * resid), 0, -1)
    cinv = np.linalg.inv(np.moveaxis(cov, (0, 1), (-2, -1)))
    return float(np.einsum("...i,...ij,...j", d.conj(), cinv, d).real.sum())


def ell_grid(bundle: Path) -> tuple[np.ndarray, float]:
    """
    Multipole of each Fourier mode of the tile, in the (x, y) layout of `read_cov_bundle`.
    The RA pixel width is scaled by cos(Dec) at the tile centre.

    Parameters
    ----------
    bundle : Path
        The covariance bundle.

    Returns
    -------
    ell : np.ndarray
        `(nx, ny)` multipoles.
    pix_area : float
        Pixel area on the sky at the tile centre in arcmin^2.
    """
    with np.load(bundle) as b:
        wcs = WCS(fits.Header.fromstring(str(b["wcs_header"])))
        ny, nx = (int(s) for s in b["shape"])
    dec = wcs.pixel_to_world_values((nx - 1) / 2, (ny - 1) / 2)[1]
    dx, dy = np.deg2rad(np.abs(wcs.wcs.cdelt)) * np.array([np.cos(np.deg2rad(dec)), 1])
    lx = 2 * np.pi * np.fft.fftfreq(nx, dx)
    ly = 2 * np.pi * np.fft.fftfreq(ny, dy)
    return np.hypot(lx[:, None], ly[None, :]), float(
        np.rad2deg(dx) * np.rad2deg(dy) * 3600
    )


def binned(ell: np.ndarray, val: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """
    Mean of `val` in bins of `ell`.

    Parameters
    ----------
    ell : np.ndarray
        Multipole of each mode.
    val : np.ndarray
        Value of each mode, same shape as `ell`.
    edges : np.ndarray
        Bin edges.

    Returns
    -------
    mean : np.ndarray
        Mean in each bin, NaN if empty.
    """
    idx = np.digitize(ell.ravel(), edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(out)):
        sel = idx == i
        if sel.any():
            out[i] = val.ravel()[sel].mean()
    return out


def main() -> None:
    """Run the checks, write `summary.json` and the figures to `--outdir`."""
    args = _parser().parse_args()
    nsim, ngrad = (5, 2) if args.debug else (args.nsim, args.ngrad)
    args.outdir.mkdir(parents=True, exist_ok=True)
    path = str(args.bundle)
    with np.load(path) as b:
        names = [str(d) for d in b["datasets"]]
    cov, window = read_cov_bundle(path)
    shape, npix = window.shape, window.size
    dat = tuple(jnp.zeros(shape) for _ in names)
    joint = NoiseMapCov.compute(dat, path, mean_sigma=0.0)
    single = [NoiseMapCov.compute(dat[:1], path, [n], mean_sigma=0.0) for n in names]
    # Joint model with the cross-band blocks zeroed
    kernel_diag = jnp.zeros_like(joint.kernel)
    for i, s in enumerate(single):
        kernel_diag = kernel_diag.at[i, i].set(s.kernel[0, 0])
    diag = NoiseMapCov(kernel_diag, joint.window, None, None, joint.shape)

    res = {"joint": [], "diag": [], **{n: [] for n in names}, "max_rel_diff": 0.0}
    draws = []
    for i in range(nsim):
        draw = NoiseMapCov.sample(jax.random.key(i), dat, path)
        draws.append(np.stack([np.asarray(m) for m in draw]))
        c = chi2(joint, draw)
        res["joint"].append(c)
        res["diag"].append(chi2(diag, draw))
        for n, s, m in zip(names, single, draw):
            res[n].append(chi2(s, (m,)))
        if i < 3:
            ref = fourier_chi2(args.bundle, np.stack([np.asarray(m).T for m in draw]))
            res["max_rel_diff"] = max(res["max_rel_diff"], abs(c - ref) / ref)

    summary = {"bundle": path, "datasets": names, "shape": list(shape), "nsim": nsim}
    # Mean chi2/dof with its error, and the scatter of chi2/dof over the draws. Any model with
    # the right auto spectra has E[chi2] = dof, dropping the cross-band terms only shows in
    # the scatter, by about sqrt(mean(1 + |coherence|^2)) for two bands
    dof_band = float(np.sum(window**2))
    for key, dof in [(k, len(names) * dof_band) for k in ("joint", "diag")] + [
        (n, dof_band) for n in names
    ]:
        vals = np.array(res[key]) / dof
        summary[f"chi2_dof_{key}"] = {
            "mean": float(vals.mean()),
            "err": float(vals.std(ddof=1) / np.sqrt(nsim)),
            "std": float(vals.std(ddof=1)),
        }
    if len(names) == 2:
        coh2 = np.abs(cov[0, 1]) ** 2 / (cov[0, 0].real * cov[1, 1].real)
        summary["predicted_std_ratio_diag_joint"] = float(np.sqrt(np.mean(1 + coh2)))
    summary["max_rel_diff_operator_vs_fourier_sum"] = res["max_rel_diff"]

    # Timing: one apply and a vmap over `ngrad` gradient maps, as in `chisq_objective`
    apply = jax.jit(lambda noise, d: noise.apply_noise(d))
    grads = tuple(
        jnp.asarray(np.random.default_rng(0).normal(size=(ngrad,) + shape))
        for _ in names
    )
    vapply = jax.jit(
        jax.vmap(lambda noise, *gs: noise.apply_noise(gs), (None,) + (0,) * len(names))
    )
    for f, a in ((apply, (joint, dat)), (vapply, (joint, *grads))):
        jax.block_until_ready(f(*a))
    for label, f, a in (
        ("apply_ms", apply, (joint, dat)),
        ("vmap_apply_ms", vapply, (joint, *grads)),
    ):
        t0 = time.perf_counter()
        for _ in range(10):
            jax.block_until_ready(f(*a))
        summary[label] = (time.perf_counter() - t0) / 10 * 1e3
    summary["ngrad"] = ngrad
    # Figures
    ell, pix_area = ell_grid(args.bundle)
    edges = np.linspace(100, 10000, 60)
    centres = (edges[1:] + edges[:-1]) / 2
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, n in enumerate(names):
        # White noise of pixel variance s2 has C = s2 * npix, so C / npix * area is in uK^2 arcmin^2
        level = np.sqrt(binned(ell, cov[i, i].real / npix * pix_area, edges))
        ax[0].loglog(centres, level, label=n)
        summary[f"uK_arcmin_3000_6000_{n}"] = float(
            np.sqrt(
                np.mean(cov[i, i].real[(ell > 3000) & (ell < 6000)]) / npix * pix_area
            )
        )
    ax[0].set(
        xlabel=r"$\ell$",
        ylabel=r"$\sqrt{C_{aa}\,\Omega_{pix}/n_{pix}}$ [$\mu$K arcmin]",
        title="Total auto spectra",
    )
    ax[0].legend()
    if len(names) > 1:
        coh = np.abs(cov[0, 1]) / np.sqrt(cov[0, 0].real * cov[1, 1].real)
        ax[1].semilogx(centres, binned(ell, coh, edges))
        ax[1].set(
            xlabel=r"$\ell$",
            ylabel="|coherence|",
            title=f"{names[0]} x {names[1]}",
            ylim=(0, 1),
        )
    fig.tight_layout()
    fig.savefig(args.outdir / "spectra.png", dpi=110)

    fig, ax = plt.subplots(1, len(names) + 1, figsize=(4 * (len(names) + 1), 3.6))
    for i, n in enumerate(names):
        im = ax[i].imshow(draws[0][i].T, origin="lower", cmap="RdBu_r")
        ax[i].set_title(f"draw 0, {n} [uK]")
        fig.colorbar(im, ax=ax[i])
    for key in ["joint", "diag"] + names:
        dof = dof_band * (len(names) if key in ("joint", "diag") else 1)
        ax[-1].hist(np.array(res[key]) / dof, bins=15, histtype="step", label=key)
    ax[-1].set(xlabel=r"$\chi^2$/dof", title="draws from the joint C")
    ax[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.outdir / "draws.png", dpi=110)
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

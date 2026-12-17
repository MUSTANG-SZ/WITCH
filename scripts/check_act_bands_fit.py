"""
Check the fit of an ACT dataset with several bands, on simulations and on its real maps.

Each simulation is correlated noise drawn from the covariance bundle plus the config's model. The
same maps are fit with WITCH's LM fitter in every variant: each band alone, all bands jointly, and
jointly with the covariance between the bands set to 0. A correct fit is unbiased, its errors match
the scatter of the best fits, and chi2/dof is 1. The variants are then fit to the real maps and
compared with each other, using the scatter of their differences in the simulations.

Example:
    python scripts/check_act_bands_fit.py configs/A3016-3017/A3016-3017_a10.yaml --nsim 200
"""

import argparse
import json
import os
import tempfile
from copy import copy, deepcopy
from itertools import pairwise
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from witch.cfg_loader import load_cfg
from witch.containers import MetaModel
from witch.fitter import load_config
from witch.fitting import run_lmfit
from witch.noise import NoiseMapCov, read_cov_bundle

ELL_EDGES = (100, 500, 1000, 2000, 3000, 5000, 8000, 12000, 20000)
BLUE, GRAY = "#257de0", "#6b7280"


def _parser() -> argparse.ArgumentParser:
    """
    Command line interface.

    Returns
    -------
    parser : argparse.ArgumentParser
        The parser.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("config", type=Path, help="config with one multi-band ACT dataset")
    p.add_argument("--outdir", type=Path, default=Path("reports/noise_map_cov"))
    p.add_argument("--nsim", type=int, default=200, help="number of simulations")
    p.add_argument("--debug", action="store_true", help="10 simulations")
    return p


def build(
    cfg: dict, dset: str, bands: list[str], bundle: str
) -> tuple[MetaModel, np.ndarray]:
    """
    Load the metamodel for some of the bands.

    Parameters
    ----------
    cfg : dict
        The config, not modified.
    dset : str
        Name of the ACT dataset.
    bands : list[str]
        The bands to keep.
    bundle : str
        Covariance bundle to use.

    Returns
    -------
    metamodel : MetaModel
        The metamodel with its data and noise model.
    free : np.ndarray
        Indices of the free parameters.
    """
    cfg = deepcopy(cfg)
    dcfg = cfg["datasets"][dset]
    dcfg["bands"] = {b: dcfg["bands"][b] for b in bands}
    dcfg["cov_bundle"] = bundle
    dcfg.pop("covariance", None)  # The bundle is given, nothing to make
    metamodel = load_cfg(cfg)[-1]
    return metamodel, np.where(np.array(metamodel.to_fit))[0]


def fit(metamodel: MetaModel, maps: list[jax.Array], cfg: dict) -> tuple:
    """
    Fit maps starting from the config's parameters.

    Parameters
    ----------
    metamodel : MetaModel
        From `build`. Its maps are replaced.
    maps : list[jax.Array]
        The map of each of its bands.
    cfg : dict
        The config, for the fitting settings.

    Returns
    -------
    pars, errs, chi2 : np.ndarray
        Best fit, errors and chi2.
    """
    for imap, data in zip(metamodel.datasets[0].datavec[0], maps):
        imap.data = data
    opts = cfg.get("fitting", {})
    best, *_ = run_lmfit(
        copy(metamodel), int(opts.get("maxiter", 10)), float(opts.get("chitol", 1e-5))
    )
    return np.asarray(best.parameters), np.asarray(best.errs), float(best.chisq)


def chi2_spectrum(
    bundle: str, bands: list[str], resid: np.ndarray, pix: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """
    chi2 per degree of freedom in bins of multipole.

    Parameters
    ----------
    bundle : str
        The covariance bundle.
    bands : list[str]
        Its bands to use.
    resid : np.ndarray
        Residual maps `(band, x, y)`, with their windowed mean removed.
    pix : tuple[float, float]
        Pixel size on the sky along x and y in radians.

    Returns
    -------
    chi2 : np.ndarray
        Mean chi2 per mode and band in the bins `ELL_EDGES`.
    nmode : np.ndarray
        Degrees of freedom per bin.
    """
    cov, window = read_cov_bundle(bundle, bands)
    resid = resid - (resid * window).sum((1, 2), keepdims=True) / window.sum()
    ft = np.fft.fft2(resid * window) / np.sqrt(np.mean(window**2))  # to 1 per mode
    cinv = np.linalg.inv(np.moveaxis(cov, (0, 1), (-2, -1)))
    chi2 = np.einsum("axy,xyab,bxy->xy", ft.conj(), cinv, ft).real
    freq = [np.fft.fftfreq(n, d) for n, d in zip(window.shape, pix)]
    ell = 2 * np.pi * np.hypot(*np.meshgrid(*freq, indexing="ij"))
    masks = [(ell >= lo) & (ell < hi) for lo, hi in pairwise(ELL_EDGES)]
    nmode = np.array([m.sum() * len(bands) for m in masks])
    return np.array([chi2[m].sum() for m in masks]) / np.maximum(nmode, 1), nmode


def summarise(
    sims: dict, truth: np.ndarray, names: list[str], scale: np.ndarray
) -> None:
    """
    Print the bias, scatter and reported error of every variant.

    Parameters
    ----------
    sims : dict
        For every variant the `pars` and `errs` `(sim, parameter)` and `chi2` per dof.
    truth : np.ndarray
        Simulated parameters.
    names : list[str]
        Names of the parameters.
    scale : np.ndarray
        Units to print the parameters in.
    """
    for variant, s in sims.items():
        n = len(s["chi2"])
        print(
            f"\n{variant}: chi2/dof {s['chi2'].mean():.4f} +- {s['chi2'].std(ddof=1) / n**0.5:.4f}"
        )
        for i, name in enumerate(names):
            est, err = s["pars"][:, i] / scale[i], s["errs"][:, i] / scale[i]
            std = est.std(ddof=1)
            bias = (est.mean() - truth[i] / scale[i]) / std
            print(
                f"  {name:8s} true {truth[i] / scale[i]:.3f}  mean fit {est.mean():.3f}  "
                f"bias/error {bias:+.3f} +- {n**-0.5:.3f}  scatter {std:.3f}  "
                f"reported {np.median(err):.3f}  ratio {std / np.median(err):.3f} +- {(2 * n) ** -0.5:.3f}"
            )


def plot(
    sims: dict,
    real: dict,
    truth: np.ndarray,
    names: list[str],
    scale: np.ndarray,
    path: Path,
) -> None:
    """
    Plot the simulated and real best fits of every variant.

    Parameters
    ----------
    sims, real : dict
        Results of the variants, see `summarise`.
    truth : np.ndarray
        Simulated parameters.
    names : list[str]
        Names of the parameters.
    scale : np.ndarray
        Units to plot the parameters in.
    path : Path
        Output file.
    """
    fig, axes = plt.subplots(
        2,
        len(names),
        figsize=(5 * len(names), 5.2),
        squeeze=False,
        layout="constrained",
    )
    y = np.arange(len(sims))[::-1]
    for i, name in enumerate(names):
        for ax, title in zip(axes[:, i], ("simulations", "real maps")):
            for pos, variant in zip(y, sims):
                if title == "simulations":
                    val = sims[variant]["pars"][:, i].mean() / scale[i]
                    err = np.median(sims[variant]["errs"][:, i]) / scale[i]
                    std = sims[variant]["pars"][:, i].std(ddof=1) / scale[i]
                    ax.plot([val - std, val + std], [pos - 0.22] * 2, color=GRAY, lw=2)
                else:
                    val = real[variant]["pars"][i] / scale[i]
                    err = real[variant]["errs"][i] / scale[i]
                ax.errorbar(val, pos, xerr=err, fmt="o", ms=8, color=BLUE, lw=2)
            if title == "simulations":
                ax.axvline(truth[i] / scale[i], color=GRAY, lw=1, ls="--")
            ax.set(yticks=y, yticklabels=list(sims), ylim=(-0.6, len(sims) - 0.4))
            ax.set_title(f"{name} / {scale[i]:.0e}, {title}", loc="left", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel(
        "Blue: fit and its reported error. Gray bar: scatter of the simulated best fits. Dashed: simulated value.",
        fontsize=9,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    """Fit simulations and the real maps in every variant and write a summary."""
    args = _parser().parse_args()
    nsim = 10 if args.debug else args.nsim
    cfg = load_config({}, str(args.config))
    (dset,) = cfg["datasets"]
    made = deepcopy(cfg)
    joint = load_cfg(made)[-1]
    bundle = made["datasets"][dset]["cov_bundle"]
    bands = [m.name for m in joint.datasets[0].datavec[0]]
    args.outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        with np.load(bundle) as b:
            content = dict(b)
        n = len(content["datasets"])
        content["cov"] = content["cov"] * np.eye(n)[:, :, None, None]
        no_cross = os.path.join(tmp, "no_cross.npz")
        np.savez(no_cross, **content)
        variants = {b: ([b], bundle) for b in bands}
        variants |= {"joint": (bands, bundle), "joint, C12 = 0": (bands, no_cross)}
        models = {k: build(cfg, dset, *v) for k, v in variants.items()}

    group = joint.datasets[0].datavec[0]
    real_maps = {m.name: jnp.array(m.data) for m in group}
    sky = {
        b: jnp.asarray(joint.model_proj(0, i)) for i, b in enumerate(bands)
    }  # the config's model
    free = models["joint"][1]
    names = [joint.par_names[i] for i in free]
    truth = np.asarray(joint.parameters)[free]
    scale = 10.0 ** np.floor(np.log10(np.abs(truth)))
    neff = float(np.sum(read_cov_bundle(bundle)[1] ** 2))  # see NoiseMapCov

    def fit_all(maps: dict) -> dict:
        out = {}
        for key, (model, idx) in models.items():
            use = variants[key][0]
            pars, errs, chi2 = fit(model, [maps[b] for b in use], cfg)
            dof = neff * len(use) - len(use) - len(idx)
            out[key] = {"pars": pars[idx], "errs": errs[idx], "chi2": chi2 / dof}
        return out

    results = []
    for seed in range(nsim):
        noise = NoiseMapCov.sample(jax.random.key(seed), group.data, bundle, bands)
        results.append(fit_all({b: n + sky[b] for b, n in zip(bands, noise)}))
        if seed % 20 == 0:
            print(f"simulation {seed + 1} of {nsim}", flush=True)
    sims = {
        k: {q: np.array([r[k][q] for r in results]) for q in ("pars", "errs", "chi2")}
        for k in models
    }
    summarise(sims, truth, names, scale)

    real = fit_all(real_maps)
    print("\nreal maps")
    for key, r in real.items():
        vals = "  ".join(
            f"{n} {p / s:.3f} +- {e / s:.3f}"
            for n, p, e, s in zip(names, r["pars"], r["errs"], scale)
        )
        print(f"  {key:15s} {vals}  chi2/dof {r['chi2']:.4f}")
    print("\ndifference from the joint fit over its scatter in the simulations")
    for key in real:
        if key != "joint":
            diff = real[key]["pars"] - real["joint"]["pars"]
            std = (sims[key]["pars"] - sims["joint"]["pars"]).std(axis=0, ddof=1)
            print(f"  {key:15s} " + "  ".join(f"{x:+.2f}" for x in diff / std))

    # chi2 per mode against multipole, at the joint best fit and for one simulation's noise
    best = copy(joint)
    pars = np.asarray(joint.parameters).copy()
    pars[free] = real["joint"]["pars"]
    best = best.update(jnp.asarray(pars), joint.errs, joint.cov, joint.chisq)
    resid = np.array(
        [np.asarray(real_maps[b] - best.model_proj(0, i)) for i, b in enumerate(bands)]
    )
    ra, dec = (np.asarray(a) for a in group[0].xy)
    pix = (
        float(np.abs(np.diff(ra, axis=0)).mean() * np.cos(dec.mean())),
        float(np.abs(np.diff(dec, axis=1)).mean()),
    )
    spectra = {}
    print(f"\nchi2 per degree of freedom by multipole {ELL_EDGES}")
    for key, use in [(b, [b]) for b in bands] + [("joint", bands)]:
        pick = [bands.index(b) for b in use]
        spectra[key], nmode = chi2_spectrum(bundle, use, resid[pick], pix)
        print(f"  {key:15s} " + " ".join(f"{x:6.3f}" for x in spectra[key]))
    print(f"  {'error':15s} " + " ".join(f"{(2 / n) ** 0.5:6.3f}" for n in nmode))

    plot(sims, real, truth, names, scale, args.outdir / "bands_fit.png")
    out = {"names": names, "truth": truth, "sims": sims, "real": real}
    out |= {"ell_edges": ELL_EDGES, "chi2_ell": spectra, "nmode_joint": nmode}
    (args.outdir / "bands_fit.json").write_text(
        json.dumps(out, default=lambda x: np.asarray(x).tolist())
    )


if __name__ == "__main__":
    main()

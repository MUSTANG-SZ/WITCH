"""
Fit a config with and without its bridge between two clusters and report the likelihood ratio.

W = 2 log(max L_with / max L_without) is the drop in chi2 when the bridge model is added, the
statistic of Hincks+2022 and Isopi+2025. The fit with the bridge can have several minima, so it is
repeated from every starting value given with `--start`, and from every combination of them if it is
given for more than one parameter.

Example:
    python scripts/analysis/compare_bridge.py configs/J2336/J2336_bridge.yaml --start r_c=60,120,200,400
"""

import argparse
import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import yaml
from scipy.stats import chi2, norm

from witch.cfg_loader import load_cfg
from witch.containers import MetaModel
from witch.fitter import load_config
from witch.fitting import run_lmfit
from witch.noise import read_cov_bundle
from witch.structure import STRUCT_FUNCS


def _parser() -> argparse.ArgumentParser:
    """
    Command line interface.

    Returns
    -------
    parser : argparse.ArgumentParser
        The parser.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("config", type=Path, help="config with one map dataset and a bridge")
    p.add_argument("--bridge", default="bridge", help="name of the bridge's model")
    p.add_argument(
        "--start",
        action="append",
        default=[],
        metavar="PAR=V1,V2,...",
        help="starting values of one parameter to try, can be repeated",
    )
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override an entry of the config, e.g. datasets.acty.covariance.apod_pix=8",
    )
    p.add_argument("--out", type=Path, help="write the results to this JSON file")
    p.add_argument("--debug", action="store_true", help="only the first start")
    return p


def set_entry(cfg: dict, key: str, value) -> None:
    """
    Set an entry of a nested config.

    Parameters
    ----------
    cfg : dict
        The config, changed in place.
    key : str
        Path to the entry with dots between the levels.
    value : Any
        The new value.
    """
    *parents, last = key.split(".")
    for parent in parents:
        cfg = cfg.setdefault(parent, {})
    cfg[last] = value


def fit(cfg: dict, start: dict[str, float] | None = None) -> MetaModel:
    """
    Fit a config with WITCH's LM fitter.

    Parameters
    ----------
    cfg : dict
        The config. The path of a covariance bundle made by WITCH is written to it.
    start : dict[str, float] | None, default: None
        Starting values replacing the config's.

    Returns
    -------
    metamodel : MetaModel
        The best fit.
    """
    metamodel = load_cfg(cfg)[-1]
    pars = np.array(metamodel.parameters)
    for name, value in (start or {}).items():
        pars[metamodel.par_names.index(name)] = value
    metamodel = metamodel.update(
        jnp.asarray(pars), metamodel.errs, metamodel.cov, metamodel.chisq
    )
    opts = cfg.get("fitting", {})
    return run_lmfit(
        metamodel, int(opts.get("maxiter", 10)), float(opts.get("chitol", 1e-5))
    )[0]


def peaks(metamodel: MetaModel, pars: np.ndarray) -> dict[str, float]:
    """
    Peak of every structure in the map before the beam, in map units.

    Parameters
    ----------
    metamodel : MetaModel
        The metamodel, with one map dataset.
    pars : np.ndarray
        Its parameters.

    Returns
    -------
    peaks : dict[str, float]
        The peak for each structure's name, the largest deviation from 0.
    """
    (metadata,) = metamodel.datasets[0].metadata
    prefactor = float(metadata.prefactor)
    out, i = {}, 0
    for model in metamodel.models:
        dz = float(abs(model.xyz[2][0, 0, 1] - model.xyz[2][0, 0, 0]))
        for struct in model.structures:
            n = len(struct.parameters)
            sky = STRUCT_FUNCS[struct.structure](*pars[i : i + n], model.xyz)
            i += n
            sky = np.asarray(
                jnp.trapezoid(sky, dx=dz, axis=-1) if sky.ndim > 2 else sky
            )
            out[struct.name] = float(prefactor * sky.flat[np.abs(sky).argmax()])
    return out


def results(metamodel: MetaModel) -> dict[str, tuple[float, float]]:
    """
    Best fit values and errors of the free parameters and of the peaks of the structures.

    Parameters
    ----------
    metamodel : MetaModel
        The best fit.

    Returns
    -------
    results : dict[str, tuple[float, float]]
        Value and error of each. Those of the peaks include the covariance of the parameters.
    """
    pars, errs = (np.asarray(x) for x in (metamodel.parameters, metamodel.errs))
    free = np.where(np.array(metamodel.to_fit))[0]
    cov = np.asarray(metamodel.cov)[np.ix_(free, free)]
    out = {metamodel.par_names[i]: (float(pars[i]), float(errs[i])) for i in free}
    grads = []
    for i in free:
        step = np.zeros_like(pars)
        step[i] = max(1e-3 * errs[i], 1e-8 * abs(pars[i]))
        up, down = peaks(metamodel, pars + step), peaks(metamodel, pars - step)
        grads.append([(up[k] - down[k]) / (2 * step[i]) for k in up])
    var = np.einsum("ik,ij,jk->k", grads, cov, grads)
    for (name, value), v in zip(peaks(metamodel, pars).items(), var):
        out[f"peak {name}"] = (value, float(np.sqrt(v)))
    return out


def compare(
    cfg: dict, bridge: str = "bridge", starts: list[dict[str, float]] | None = None
) -> dict:
    """
    Fit a config with and without its bridge.

    Parameters
    ----------
    cfg : dict
        The config, not modified.
    bridge : str, default: "bridge"
        Name of the bridge's model.
    starts : list[dict[str, float]] | None, default: None
        Starting values of the fit with the bridge, the best of all fits is used.

    Returns
    -------
    out : dict
        W, its p-value and significance, chi2/dof and the parameters of both fits, and the
        number of background tiles.
    """
    cfg = deepcopy(cfg)
    models = cfg["metamodel"]["models"]
    runs = [fit(cfg, start) for start in starts or [{}]]
    best = min(runs, key=lambda m: float(m.chisq))
    without = deepcopy(cfg)
    without["metamodel"]["models"] = [m for m in models if m != bridge]
    null = fit(without)
    (dset,) = cfg["datasets"].values()
    _, window = read_cov_bundle(dset["cov_bundle"])
    with np.load(dset["cov_bundle"]) as b:
        n_background = len(b["background"])
    w = float(null.chisq - best.chisq)
    n_free = [int(np.sum(np.array(m.to_fit))) for m in (null, best)]
    pvalue = float(chi2.sf(max(w, 0), n_free[1] - n_free[0]))
    dof = float(np.sum(window**2)) - n_free[1]  # see `witch.noise.NoiseMapCov`
    return {
        "W": w,
        "pvalue": pvalue,
        "sigma": float(norm.isf(pvalue / 2)),
        "chi2_dof": float(best.chisq) / dof,
        "n_background": n_background,
        "chi2_starts": [float(m.chisq) for m in runs],
        "with": results(best),
        "without": results(null),
    }


def main() -> None:
    """Fit the config and print the comparison."""
    args = _parser().parse_args()
    cfg = load_config({}, str(args.config))
    for entry in args.set:
        key, value = entry.split("=", 1)
        set_entry(cfg, key, yaml.safe_load(value))
    grid = {}
    for entry in args.start:
        name, _, values = entry.partition("=")
        grid[name] = [float(v) for v in values.split(",")]
    starts = [dict(zip(grid, values)) for values in product(*grid.values())]
    out = compare(cfg, args.bridge, starts[:1] if args.debug else starts)
    print(
        f"\nW {out['W']:.2f}, p-value {out['pvalue']:.2e}, {out['sigma']:.2f} sigma, "
        f"chi2/dof {out['chi2_dof']:.3f}, {out['n_background']} background tiles"
    )
    print("chi2 from each start", np.round(out["chi2_starts"], 3))
    for key in ("without", "with"):
        print(f"{key} the bridge")
        for par, (value, err) in out[key].items():
            print(f"  {par:14s} {value: .4g} +- {err:.2g}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

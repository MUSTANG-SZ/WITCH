"""
Compare WITCH's fits of A399-401 with Hincks+2022.

Reads the chains that `witcher` writes for the configs in configs/A399-401 and prints the medians
and 16th to 84th percentiles of the parameters of Table 2 of the paper with their R-hat and
effective sample size, and W from the JSON files of `scripts/analysis/compare_bridge.py`.

The priors of the paper are flat in the peak y of each component, r_c and the axis ratio R, with
0.4 < R < 1, -90 < theta < 0 degrees and the length 2 l0 of the mesa less than the distance between
the clusters. Those of the configs are flat in WITCH's parameters, so every sample is weighted by the
Jacobian between the two, and samples outside those ranges get no weight.

The paper's positions are one pixel off in both directions, higher in RA and lower in Dec, as if pixels
counted from 0 were converted to the sky as if counted from 1. They are compared with that taken out.

Example:
    python scripts/analysis/check_hincks_fit.py $WITCH_OUTROOT/A399-401/acty --w w --fig pulls.png

See configs/A399-401/README.md for the runs it reads and what to expect.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln

from witch.model_comparison import ess, rhat
from witch.utils import XMpc, get_da, me

Z = 0.072735  # `constants.z` in the configs
R_3 = 60.0  # arcsec, core radius along the line of sight in the configs
RA0, DEC0 = 44.608333, 13.391667  # degrees, `coords` in the configs
R_MIN = 0.4
LIMIT = 3.0  # x range of the figure, in units of the paper's errors
PAPER_SHIFT = {"RA": -1 / 120, "Dec": 1 / 120}  # degrees, see above
MODELS = {
    "ellip": "Ellip-beta, no bridge",
    "3ellip": "3xEllip-beta",
    "circ_mesa": "Circ-beta+mesa",
    "ellip_mesa": "Ellip-beta+mesa",
}
W_PAPER = {"3ellip": 33.2, "ellip_mesa": 43.4}
# Table 2: median, upper and lower error. Amplitudes in 1e-5 y, r_c, l0 and w0 in arcmin
PAPER = {
    "ellip": {
        "A401 RA": (44.750, 0.002, 0.002),
        "A401 Dec": (13.569, 0.002, 0.002),
        "A401 A": (13.2, 0.6, 0.6),
        "A401 beta": (0.73, 0.04, 0.04),
        "A401 r_c": (2.4, 0.3, 0.3),
        "A401 theta": (-61, 6, 6),
        "A401 R": (0.77, 0.05, 0.05),
        "A399 RA": (44.474, 0.003, 0.003),
        "A399 Dec": (13.030, 0.003, 0.003),
        "A399 A": (8.2, 0.6, 0.6),
        "A399 beta": (0.74, 0.08, 0.07),
        "A399 r_c": (2.7, 0.6, 0.5),
        "A399 theta": (-53, 18, 18),
        "A399 R": (0.87, 0.07, 0.07),
    },
    "3ellip": {
        "A401 RA": (44.750, 0.002, 0.002),
        "A401 Dec": (13.572, 0.002, 0.002),
        "A401 A": (11.8, 0.8, 1.0),
        "A401 beta": (0.93, 0.18, 0.10),
        "A401 r_c": (2.9, 0.5, 0.4),
        "A401 theta": (-56, 10, 9),
        "A401 R": (0.83, 0.06, 0.05),
        "A399 RA": (44.473, 0.004, 0.004),
        "A399 Dec": (13.030, 0.003, 0.003),
        "A399 A": (7.9, 0.6, 0.6),
        "A399 beta": (0.84, 0.13, 0.09),
        "A399 r_c": (3.1, 0.8, 0.6),
        "A399 theta": (-47, 27, 26),
        "A399 R": (0.92, 0.05, 0.07),
        "bridge RA": (44.69, 0.03, 0.03),
        "bridge Dec": (13.40, 0.06, 0.05),
        "bridge A": (2.01, 0.52, 0.41),
        "bridge r_c": (16.0, 1.7, 2.4),
        "bridge R": (0.80, 0.13, 0.12),
    },
    "circ_mesa": {
        "A401 RA": (44.750, 0.002, 0.002),
        "A401 Dec": (13.572, 0.002, 0.002),
        "A401 A": (12.7, 0.6, 0.6),
        "A401 beta": (0.83, 0.06, 0.05),
        "A401 r_c": (2.4, 0.3, 0.3),
        "A399 RA": (44.473, 0.004, 0.004),
        "A399 Dec": (13.030, 0.003, 0.003),
        "A399 A": (8.2, 0.6, 0.6),
        "A399 beta": (0.80, 0.10, 0.08),
        "A399 r_c": (2.9, 0.6, 0.5),
        "bridge RA": (44.67, 0.01, 0.01),
        "bridge Dec": (13.35, 0.02, 0.03),
        "bridge A": (1.20, 0.17, 0.17),
        "bridge l0": (11.7, 1.4, 1.2),
        "bridge w0": (10.6, 1.0, 0.9),
    },
    "ellip_mesa": {
        "A401 RA": (44.751, 0.002, 0.002),
        "A401 Dec": (13.572, 0.002, 0.002),
        "A401 A": (12.6, 0.6, 0.6),
        "A401 beta": (0.82, 0.07, 0.06),
        "A401 r_c": (2.6, 0.4, 0.3),
        "A401 theta": (-57, 9, 8),
        "A401 R": (0.82, 0.06, 0.05),
        "A399 RA": (44.473, 0.004, 0.004),
        "A399 Dec": (13.030, 0.003, 0.003),
        "A399 A": (8.1, 0.6, 0.6),
        "A399 beta": (0.81, 0.11, 0.08),
        "A399 r_c": (3.0, 0.7, 0.6),
        "A399 theta": (-47, 27, 26),
        "A399 R": (0.93, 0.05, 0.07),
        "bridge RA": (44.68, 0.02, 0.02),
        "bridge Dec": (13.37, 0.02, 0.03),
        "bridge A": (1.10, 0.17, 0.18),
        "bridge l0": (12.3, 1.7, 1.4),
        "bridge w0": (10.8, 1.1, 1.0),
    },
}


def paper_value(model: str, name: str) -> tuple[float, float, float]:
    """
    Value of Table 2 of the paper with the pixel offset of its positions taken out.

    Parameters
    ----------
    model : str
        Key of the model in `MODELS`.
    name : str
        Name of the parameter.

    Returns
    -------
    median, up, down : float
        The median and its errors.
    """
    value, up, down = PAPER[model][name]
    return value + PAPER_SHIFT.get(name.split()[1], 0), up, down


def peak_y(beta: np.ndarray | float, r_los: np.ndarray | float) -> np.ndarray:
    """
    Peak y of a beta model with a pressure amplitude of 1, integrated over all of the line of sight.

    Parameters
    ----------
    beta : np.ndarray | float
        The slope.
    r_los : np.ndarray | float
        Core radius along the line of sight in arcsec.

    Returns
    -------
    peak : np.ndarray
        The peak in units of 1e-5.
    """
    ratio = np.exp(gammaln((3 * beta - 1) / 2) - gammaln(1.5 * beta))
    y_per_arcsec = float(get_da(Z)) * XMpc / me
    return 1e5 * y_per_arcsec * np.sqrt(np.pi) * ratio * r_los


def convert(p: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Convert samples of WITCH's parameters to the paper's.

    Parameters
    ----------
    p : dict[str, np.ndarray]
        The samples of each free parameter.

    Returns
    -------
    out : dict[str, np.ndarray]
        The samples of the parameters in Table 2.
    weight : np.ndarray
        Weight of each sample for the priors of the paper, with a maximum of 1.
    """
    out: dict[str, np.ndarray] = {}
    log_w = np.zeros_like(p["dx_401"])
    for name, tag in (("A401", "401"), ("A399", "399"), ("bridge", "b")):
        if f"dx_{tag}" not in p:
            continue
        out[f"{name} RA"] = RA0 + p[f"dx_{tag}"] / 3600 / np.cos(np.deg2rad(DEC0))
        out[f"{name} Dec"] = DEC0 + p[f"dy_{tag}"] / 3600
        if "l0" in p and tag == "b":
            out["bridge A"] = 1e5 * float(get_da(Z)) * XMpc / me * p["amp_b"]
            out["bridge l0"], out["bridge w0"] = p["l0"] / 60, p["w0"] / 60
            continue
        beta = p.get(f"beta_{tag}", 4 / 3)
        circular = f"r_{tag}" in p
        r_c = p[f"r_{tag}" if circular else f"r_1_{tag}"]
        unit = peak_y(beta, r_c if circular else R_3)
        out[f"{name} A"] = p[f"amp_{tag}"] * unit
        out[f"{name} r_c"] = r_c / 60
        log_w = log_w + np.log(unit)  # dA = unit damp
        if tag != "b":
            out[f"{name} beta"] = beta
        if circular:
            continue
        ratio = p[f"r_2_{tag}"] / r_c
        out[f"{name} R"] = ratio
        with np.errstate(divide="ignore"):
            log_w = log_w + np.log((ratio > R_MIN) & (ratio < 1)) - np.log(r_c)
        if tag != "b":
            # an ellipse is the same after 180 degrees: wrap to [-90, 90) before the prior
            theta = (-np.rad2deg(p[f"theta_{tag}"]) + 90) % 180 - 90
            out[f"{name} theta"] = theta
            with np.errstate(divide="ignore"):
                log_w = log_w + np.log(theta < 0)
    if "l0" in p:
        dx = (out["A401 RA"] - out["A399 RA"]) * np.cos(np.deg2rad(DEC0))
        separation = 60 * np.hypot(dx, out["A401 Dec"] - out["A399 Dec"])  # arcmin
        with np.errstate(divide="ignore"):
            log_w = log_w + np.log(2 * out["bridge l0"] < separation)
    return out, np.exp(log_w - log_w.max())


def quantiles(x: np.ndarray, weight: np.ndarray) -> tuple[float, float, float]:
    """
    Weighted median and errors from the 16th and 84th percentiles.

    Parameters
    ----------
    x : np.ndarray
        The samples.
    weight : np.ndarray
        Their weights.

    Returns
    -------
    median, up, down : float
        The median and the distance to the percentiles.
    """
    order = np.argsort(x, axis=None)
    cdf = np.cumsum(weight.ravel()[order])
    low, mid, high = np.interp([0.16, 0.5, 0.84], cdf / cdf[-1], x.ravel()[order])
    return mid, high - mid, mid - low


def summarise(path: Path, burn_in: float) -> dict:
    """
    Parameters of Table 2 and the convergence of one chain file.

    Parameters
    ----------
    path : Path
        `samples_mcmc.npz` of a run.
    burn_in : float
        Fraction of each chain to drop.

    Returns
    -------
    summary : dict
        `parameters` with the median, errors, R-hat and effective sample size of each, the
        acceptance rates and the fraction of the samples that is left after weighting.
    """
    with np.load(path) as f:
        names = f["par_names"][f["to_fit"]]
        chains, acceptance = f["chains"], f["acceptance_rates"]
        if chains.shape[-1] != len(names):
            chains = chains[..., f["to_fit"]]
    chains = chains[:, int(burn_in * chains.shape[1]) :]
    pars, weight = convert({str(n): chains[..., i] for i, n in enumerate(names)})
    kept = float(weight.sum() ** 2 / np.sum(weight**2) / weight.size)
    return {
        "acceptance": acceptance.tolist(),
        "kept": kept,
        "parameters": {
            name: {
                "fit": quantiles(x, weight),
                "rhat": rhat(x),
                "ess": ess(x) * kept,
            }
            for name, x in pars.items()
        },
    }


def plot(results: dict, path: Path) -> None:
    """
    Every parameter of every model relative to the paper, in units of the paper's errors.

    Parameters
    ----------
    results : dict
        Output of `summarise` for each model.
    path : Path
        The figure to write.
    """
    rows = list(PAPER["ellip_mesa"])
    rows.insert(rows.index("bridge A") + 1, "bridge r_c")
    rows.insert(rows.index("bridge r_c") + 1, "bridge R")
    fig, axes = plt.subplots(
        1, len(results), figsize=(1.5 + 2.6 * len(results), 6), sharey=True
    )
    for ax, (model, res) in zip(np.atleast_1d(axes), results.items()):
        ax.axvspan(-1, 1, color="#e8e7e3", lw=0)
        ax.axvline(0, color="#8a8984", lw=1)
        for y, name in enumerate(rows):
            if name not in PAPER[model]:
                continue
            mid, up, down = res["parameters"][name]["fit"]
            value, *errors = paper_value(model, name)
            scale = errors[0 if mid > value else 1]
            pull = (mid - value) / scale
            if abs(pull) > LIMIT:  # mark it at the edge with its value
                ax.annotate(
                    f"{pull:+.1f}",
                    (np.sign(pull) * LIMIT, y),
                    xytext=(0, -6),
                    textcoords="offset points",
                    ha="right" if pull > 0 else "left",
                    va="center",
                    fontsize=8,
                    color="#2a78d6",
                )
            ax.errorbar(
                np.clip(pull, -LIMIT, LIMIT),
                y,
                xerr=[[down / scale], [up / scale]],
                fmt="o",
                color="#2a78d6",
                ms=6,
                lw=2,
            )
        worst = max(p["rhat"] for p in res["parameters"].values())
        title = MODELS[model] + (
            "" if worst < 1.1 else f"\nNOT CONVERGED: R-hat {worst:.2f}"
        )
        ax.set_title(title, fontsize=10, color="#1f1f1d" if worst < 1.1 else "#c0392b")
        ax.set_xlim(-LIMIT, LIMIT)
        ax.set_xticks(range(-2, 3))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(left=False)
    first = np.atleast_1d(axes)[0]
    first.set_yticks(range(len(rows)), rows)
    first.invert_yaxis()
    fig.supxlabel("(WITCH - paper) / error of the paper", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main() -> None:
    """Print the comparison of every model with a finished chain."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root", type=Path, help="directory with the runs' outputs")
    parser.add_argument("--burn-in", type=float, default=0.2)
    parser.add_argument(
        "--w", type=Path, help="directory with <model>.json of compare_bridge.py"
    )
    parser.add_argument("--out", type=Path, help="write the results to this JSON file")
    parser.add_argument("--fig", type=Path, help="write a figure of the comparison")
    parser.add_argument("--debug", action="store_true", help="only the first model")
    args = parser.parse_args()

    results = {}
    for model, label in list(MODELS.items())[: 1 if args.debug else None]:
        paths = list(args.root.glob(f"*/{model}/*/samples_mcmc.npz"))
        if len(paths) != 1:
            print(f"\n{label}: {len(paths)} chain files, skipped")
            continue
        res = results[model] = summarise(paths[0], args.burn_in)
        pars = res["parameters"]
        print(
            f"\n{label}: acceptance {np.round(res['acceptance'], 2)}, {res['kept']:.0%} of the samples"
            f" left by the priors, R-hat < {max(p['rhat'] for p in pars.values()):.3f},"
            f" ESS > {min(p['ess'] for p in pars.values()):.0f}"
        )
        if args.w and (args.w / f"{model}.json").exists():
            fit = json.loads((args.w / f"{model}.json").read_text())
            res["chi2"], res["chi2_dof"] = min(fit["chi2_starts"]), fit["chi2_dof"]
            print(f"  chi2/dof {fit['chi2_dof']:.3f} (paper 1.01)")
            if model in W_PAPER:  # the others don't contain the model without a bridge
                res["W"] = fit["W"]
                print(f"  W {fit['W']:.1f} (paper {W_PAPER[model]})")
        for name in PAPER[model]:
            mid, up, down = pars[name]["fit"]
            value, *errors = paper_value(model, name)
            shift = (mid - value) / errors[0 if mid > value else 1]
            digits = 3 if "RA" in name or "Dec" in name else 0 if "theta" in name else 2
            print(
                f"  {name:11s} {mid:8.{digits}f} +{up:.{digits}f} -{down:.{digits}f}"
                f"   paper {value:.{digits}f} +{errors[0]:g} -{errors[1]:g}   {shift:+.1f} sigma"
            )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
    if args.fig and results:
        plot(results, args.fig)


if __name__ == "__main__":
    main()

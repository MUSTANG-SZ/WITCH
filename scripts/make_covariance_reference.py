"""
Make the reference bundles for `tests/test_covariance.py` with the original covariance pipeline.

Writes the synthetic maps of `tests/covariance_synthetic.py`, runs the original `cov_maker.py`
(Noise-Covariance-Modification-for-WITCH) on them for each option set in `OPTION_SETS`, and
saves the arrays the test compares to `tests/data/covariance/<set>.npz`. The original needs a
python with pixell and scipy; numba, dotenv (REPO_DIR is set here) and `np.asfarray` are
stubbed.

Example:
    python scripts/make_covariance_reference.py --repo ~/dev/Noise-Covariance-Modification-for-WITCH
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from covariance_synthetic import (
    OPTION_SETS,
    original_config,
    write_inputs,
)

RUNNER = """
import os, sys, types
nb = types.ModuleType("numba")
nb.njit = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
nb.jit = nb.njit
sys.modules["numba"] = nb
try:
    import dotenv
except ImportError:
    dotenv = types.ModuleType("dotenv")
    dotenv.load_dotenv = lambda *a, **k: None
    sys.modules["dotenv"] = dotenv
import numpy as np
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)
repo, cfg, out = sys.argv[1:4]
os.chdir(repo)
os.environ["REPO_DIR"] = repo
sys.path.insert(0, repo)
import cov_maker
os.makedirs(out, exist_ok=True)
cov_maker.main(cfg, out)
"""
KEYS = (
    "cov",
    "signal_cov",
    "noise_cov",
    "flux_factor",
    "shape",
    "window",
    "wcs_header",
    "labels",
)


def main() -> None:
    """Run the original pipeline for every option set and save the references."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--repo", type=Path, required=True, help="checkout of the original pipeline"
    )
    p.add_argument(
        "--python", default=sys.executable, help="python that can run the original"
    )
    p.add_argument("--out", type=Path, default=Path("tests/data/covariance"))
    p.add_argument("--debug", action="store_true", help="only the first option set")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sets = list(OPTION_SETS)[:1] if args.debug else list(OPTION_SETS)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bands = write_inputs(tmp / "maps")
        for name in sets:
            cfg_path = tmp / f"{name}.yaml"
            cfg_path.write_text(
                yaml.safe_dump(
                    original_config(tmp / "maps", bands, OPTION_SETS[name][0])
                )
            )
            outdir = tmp / name
            subprocess.run(
                [
                    args.python,
                    "-c",
                    RUNNER,
                    str(args.repo.resolve()),
                    str(cfg_path),
                    str(outdir),
                ],
                check=True,
            )
            with np.load(outdir / "covariances.npz") as b:
                np.savez_compressed(args.out / f"{name}.npz", **{k: b[k] for k in KEYS})
            print(f"Saved {args.out / f'{name}.npz'}")


if __name__ == "__main__":
    main()

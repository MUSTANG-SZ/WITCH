"""
ACT datasets with several frequency bands, `datasets.<name>.bands` in the config.

The bands form one jitkasi `Group` on the tile of a covariance bundle, so a noise model such as
`witch.noise.NoiseMapCov` can use their cross-band covariance, and each has its own beam and
prefactor. The bundle is made with `witch.covariance` unless the config gives one.
Needs `pixell` (the `act` extra).
"""

import hashlib
import os
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from jitkasi.group import Group
from jitkasi.solutions import SolutionSet, maps
from mpi4py import MPI

import witch.covariance as wcov
import witch.utils as wu
from witch.covariance.bundle import settings_json
from witch.covariance.geometry import (
    bundle_tile,
    read_tile,
    require_covariance_coverage,
)

from .funcs import data_root, make_map

REQUIRED = {"map", "ivar", "beam", "prefactor"}
KEYS = REQUIRED | {f.name for f in fields(wcov.Band)} - {"name"}
# Dataset level settings of a dataset without bands
SINGLE_MAP_KEYS = {"beam", "prefactor", "glob", "ivar_glob", "nmaps"}


class BandFiles(NamedTuple):
    """
    What is needed to load a dataset with bands, the single entry of its file list.

    Attributes
    ----------
    bands : tuple[wcov.Band, ...]
        The bands in the order of the config.
    settings : wcov.Settings
        The covariance settings.
    cov_bundle : str
        Path of the covariance bundle.
    make : bool
        Make the bundle if it does not exist yet.
    """

    bands: tuple[wcov.Band, ...]
    settings: wcov.Settings
    cov_bundle: str
    make: bool


def check_bands(dset_name: str, dset_cfg: dict) -> None:
    """
    Check the config of a dataset's bands. Every band has to spell out all of its settings,
    nothing is taken from another band or from the dataset.

    Parameters
    ----------
    dset_name : str
        Name of the dataset, for the error messages.
    dset_cfg : dict
        The dataset's config, `cfg["datasets"][dset_name]`.

    Raises
    ------
    ValueError
        If there is no band, a band has missing or unknown settings, or the dataset has
        settings that only apply without bands.
    """
    if not dset_cfg["bands"]:
        raise ValueError(f"{dset_name}: no band in `bands`")
    if clash := sorted(k for k in SINGLE_MAP_KEYS if dset_cfg.get(k) is not None):
        raise ValueError(
            f"{dset_name}: {clash} can't be combined with `bands`, set them in each band"
        )
    for name, band in dset_cfg["bands"].items():
        if missing := sorted(REQUIRED - set(band)):
            raise ValueError(f"{dset_name}: band {name} is missing {missing}")
        if unknown := sorted(set(band) - KEYS):
            raise ValueError(f"{dset_name}: band {name} has unknown settings {unknown}")


def joint_map_band(dset_name: str, cfg: dict) -> str | None:
    """
    The band of a dataset that goes into the joint map with the TODs (`joint_map`), which is
    at one frequency: `joint_map.band`, or the dataset's only band.

    Parameters
    ----------
    dset_name : str
        Name of the dataset in the config, one of `joint_map.datasets`.
    cfg : dict
        The config.

    Returns
    -------
    band : str | None
        The band, None for a dataset without `bands`.

    Raises
    ------
    ValueError
        If the dataset has several bands and `joint_map.band` is not one of them.
    """
    bands = cfg["datasets"][dset_name].get("bands")
    if bands is None:
        return None
    band = cfg["joint_map"].get("band")
    if band is None and len(bands) == 1:
        return next(iter(bands))
    if band not in bands:
        raise ValueError(
            f"joint_map.band has to be the band of {dset_name} to map with the TODs, "
            f"one of {list(bands)}, got {band}"
        )
    return band


def get_files(dset_name: str, cfg: dict) -> list[BandFiles]:
    """
    Get the files of a dataset with bands. This also prepares its config, on every rank:
    bands set to null are removed (so a config can drop a band of its `base`) and `cov_bundle`
    becomes the absolute path of the bundle, for the noise kwargs and the saved config.

    Without a `cov_bundle` the bundle is `<outroot>/<name>/covariance/<dataset>_<hash>.npz`.
    The hash is of the bands, the `covariance` settings and the files' sizes and modification
    times, so fits with the same inputs share a bundle and a change in them makes a new one.

    Parameters
    ----------
    dset_name : str
        Name of the dataset in the config.
    cfg : dict
        The config, updated in place.

    Returns
    -------
    files : list[BandFiles]
        One entry, since the bands can't be split between MPI tasks.
    """
    dcfg = cfg["datasets"][dset_name]
    dcfg["bands"] = {k: b for k, b in dcfg["bands"].items() if b is not None}
    check_bands(dset_name, dcfg)
    if dset_name in (cfg.get("joint_map") or {}).get("datasets", []):
        joint_map_band(dset_name, cfg)  # Fail now rather than after the fit
    root = data_root(dset_name, cfg)
    bands = tuple(wcov.Band.from_config(k, b, root) for k, b in dcfg["bands"].items())
    names = globals() | wu.config_imports(cfg)
    ra, dec = (float(eval(str(cfg["coords"][k]), names)) for k in ("x0", "y0"))
    settings = wcov.Settings.from_config(
        dcfg.get("covariance") or {}, np.rad2deg(ra), np.rad2deg(dec)
    )
    path = dcfg.get("cov_bundle")
    make = path is None
    if make:
        tag = hashlib.sha256(settings_json(bands, settings).encode()).hexdigest()[:12]
        path = os.path.join(
            wu.get_outroot(cfg), cfg["name"], "covariance", f"{dset_name}_{tag}.npz"
        )
    else:
        path = os.path.join(root, os.path.expanduser(path))
    dcfg["cov_bundle"] = path = os.path.abspath(path)
    return [BandFiles(bands, settings, path, make)]


def make_bundle(files: BandFiles) -> None:
    """
    Make the covariance bundle of a dataset and save it, unless that was done before.
    Next to it goes a plot of the tiles (`<bundle>.png`), since which of them to leave out
    with `covariance.exclude` has to be judged by eye.

    Parameters
    ----------
    files : BandFiles
        The bands, settings and path of the bundle.
    """
    path = Path(files.cov_bundle)
    if wcov.reusable(path, files.bands, files.settings):
        print(f"Using the covariance in {path}")
        return
    print(f"Making the covariance of bands {[b.name for b in files.bands]}")
    bundle = wcov.make_covariance(files.bands, files.settings)
    wcov.check_bundle(bundle)
    wcov.save_bundle(path, bundle)
    plot = path.with_suffix(".png")
    fig = wcov.plot_tiles(files.bands, bundle)
    fig.savefig(plot, dpi=100)
    plt.close(fig)
    labels = [*(str(x) for x in bundle["background_labels"]), "cluster"]
    for label, pvalues in zip(labels, bundle["ks_pvalue"]):
        print(f"  {label} tile, KS p-value per band: {np.round(pvalues, 3)}")
    print(
        f"Covariance saved to {path}\nLook at its tiles in {plot}, "
        "`covariance.exclude` leaves out tiles with e.g. dust or other clusters. "
        "notebooks/act_covariance.ipynb has more checks."
    )


def load_bands(
    dset_name: str, cfg: dict, files: Sequence[BandFiles], comm: MPI.Intracomm
) -> SolutionSet:
    """
    Load the bands of a dataset as one group, cut to the tile of their covariance bundle.
    The tile is never chosen here, the covariance is only valid on its own.

    Parameters
    ----------
    dset_name : str
        Name of the dataset in the config.
    cfg : dict
        The config, see `funcs.load_maps` for how the mean of each map is treated.
    files : Sequence[BandFiles]
        From `get_files`.
    comm : MPI.Intracomm
        Communicator for the maps.

    Returns
    -------
    mapset : SolutionSet
        One group with one map per band, named and ordered like the bands.
    """
    (band_files,) = files
    bands, settings, path, make = band_files
    if make:
        make_bundle(band_files)
    elif cfg["datasets"][dset_name].get("covariance") and not wcov.reusable(
        path, bands, settings
    ):
        print(
            f"WARNING: can't confirm that {path} was made from {dset_name}'s bands, files and "
            "`covariance` settings. It is used as it is, `cov_bundle: null` makes a new one."
        )
    with np.load(path) as bundle:
        tile = bundle_tile(bundle)
    imaps = []
    for band in bands:
        for f in (band.map, band.ivar):
            require_covariance_coverage(f, [tile])
        data, ivar = (np.asarray(read_tile(f, tile)) for f in (band.map, band.ivar))
        imaps.append(
            make_map(band.name, data, ivar, tile[1], cfg["datasets"][dset_name], comm)
        )
    noise = maps.NoiseWhite(tuple(m.ivar for m in imaps))
    return SolutionSet([Group(imaps, noise=noise)], comm)

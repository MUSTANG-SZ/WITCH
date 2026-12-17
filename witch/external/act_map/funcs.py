import glob
import os

import jax
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from jitkasi.group import Group
from jitkasi.solutions import SolutionSet, maps
from jitkasi.wcs import JAXWCS
from mpi4py import MPI

import witch.utils as wu
from witch.containers import MetaModel
from witch.dataset import BeamConvAndPrefac, DataSet, MetaData

from ...objective import chisq_objective


def data_root(dset_name: str, cfg: dict) -> str:
    """
    Directory of a dataset's maps: `paths.data` or `paths.maps`, relative to `$WITCH_DATROOT`,
    and its subdirectory named like the dataset if there is one.

    Parameters
    ----------
    dset_name : str
        Name of the dataset in the config.
    cfg : dict
        The config.

    Returns
    -------
    root : str
        The directory.
    """
    maproot = cfg["paths"].get("data", cfg["paths"]["maps"])
    if not os.path.isabs(maproot):
        maproot = os.path.join(
            os.environ.get("WITCH_DATROOT", os.environ["HOME"]), maproot
        )
    maproot_dset = os.path.join(maproot, dset_name)
    return maproot_dset if os.path.isdir(maproot_dset) else maproot


def get_files(dset_name: str, cfg: dict) -> list:
    """
    Get the files of an ACT dataset.

    Parameters
    ----------
    dset_name : str
        Name of the dataset in the config.
    cfg : dict
        The config. A dataset with `bands` is handled by `bands.get_files`, otherwise
        `glob`, `ivar_glob` and `nmaps` select the maps in `data_root`.

    Returns
    -------
    fnames : list
        A `(map, ivar)` pair of file names per map, or one `bands.BandFiles`.
    """
    if cfg["datasets"][dset_name].get("bands") is not None:
        from . import bands  # Needs pixell

        return bands.get_files(dset_name, cfg)
    maproot = data_root(dset_name, cfg)
    map_glob = cfg["datasets"][dset_name].get("glob", "*_map.fits")
    map_names = glob.glob(os.path.join(maproot, map_glob))
    ivar_names = glob.glob(
        os.path.join(
            maproot, cfg["datasets"][dset_name].get("ivar_glob", "*_ivar.fits")
        )
    )
    map_names.sort()
    ivar_names.sort()
    nmaps = cfg["datasets"][dset_name].get("nmaps", None)
    map_names = map_names[:nmaps]
    ivar_names = ivar_names[:nmaps]
    fnames = [(m, i) for m, i in zip(map_names, ivar_names)]
    return fnames


def make_map(
    name: str,
    data: np.ndarray,
    ivar: np.ndarray,
    wcs: WCS,
    dset_cfg: dict,
    comm: MPI.Intracomm,
) -> maps.WCSMap:
    """
    Make a WITCH map from arrays in the FITS layout.

    Parameters
    ----------
    name : str
        Name of the map.
    data : np.ndarray
        The map with shape `(ny, nx)`.
    ivar : np.ndarray
        Its inverse variance.
    wcs : WCS
        Its WCS.
    dset_cfg : dict
        The dataset's config, see `load_maps` for `zero_mean`.
    comm : MPI.Intracomm
        Communicator for the map.

    Returns
    -------
    imap : maps.WCSMap
        The map, with its arrays transposed to `(nx, ny)`.
    """
    # `WCSMap.xy` puts x along the first axis, so transpose the FITS (y, x) layout.
    dat, weight = (jnp.array(a.astype(float)).T for a in (data, ivar))
    if dset_cfg.get("zero_mean", not wu.fits_offsets(dset_cfg)):
        # Match the zero-mean convention of the other datasets, this is a cutout
        # so its mean is not zero. The mean is ivar weighted and ignores empty pixels.
        dat = dat - jnp.sum(dat * weight) / jnp.sum(weight)
    return maps.WCSMap(name, dat, comm, JAXWCS.from_astropy(wcs), ivar=weight)


def load_maps(
    dset_name: str, cfg: dict, fnames: list, comm: MPI.Intracomm
) -> SolutionSet:
    """
    Load the ACT maps and ivar maps.
    Parameters
    ----------
    dset_name : str
        Name of the dataset in the config.
    cfg : dict
        The config. If `datasets.<dset_name>.zero_mean` is True the ivar weighted
        mean is subtracted from each map. It defaults to True unless the maps get
        fitted offsets (`datasets.<dset_name>.offsets`), which replace it.
    fnames : list
        The files from `get_files`.
    comm : MPI.Intracomm
        Communicator for the maps.
    Returns
    -------
    SolutionSet
        The loaded maps. Each is its own group, except for a dataset with `bands`, whose
        maps share one (see `bands.load_bands`).
    """
    if cfg["datasets"][dset_name].get("bands") is not None:
        from . import bands  # Needs pixell

        return bands.load_bands(dset_name, cfg, fnames, comm)
    map_names = [f[0] for f in fnames]
    ivar_names = [f[1] for f in fnames]
    dcfg = cfg["datasets"][dset_name]
    map_glob = dcfg.get("glob", "*_map.fits")
    imaps = []
    for fname, iname in zip(map_names, ivar_names):
        name = os.path.basename(fname)[: (1 - len(map_glob))]
        data, header = fits.getdata(fname, header=True)
        imap = make_map(name, data, fits.getdata(iname), WCS(header), dcfg, comm)
        imaps.append(Group([imap], noise=maps.NoiseWhite((imap.ivar,))))
    mapset = SolutionSet(imaps, comm)
    return mapset


def _prefactor(dset_name: str, cfg: dict, expression: str | float) -> float:
    """
    Evaluate a prefactor from the config.

    Parameters
    ----------
    dset_name : str
        Name of the dataset, which the expression can use.
    cfg : dict
        The config, which the expression can use.
    expression : str | float
        The prefactor.

    Returns
    -------
    prefactor : float
        Its value.
    """
    _ = (dset_name, cfg)
    return eval(str(expression))


def get_info(dset_name: str, cfg: dict, mapset: SolutionSet) -> dict:
    """
    Get the information the other functions need about an ACT dataset.

    Parameters
    ----------
    dset_name : str
        Name of the dataset in the config.
    cfg : dict
        The config.
    mapset : SolutionSet
        The maps, not used.

    Returns
    -------
    info : dict
        `mode`, `objective`, `point_sources` (models that get no beam or prefactor) and
        `prefactor`, a dict with one per band if the dataset has `bands`.
    """
    _ = mapset
    dcfg = cfg["datasets"][dset_name]
    if dcfg.get("bands") is not None:
        prefactor = {
            name: _prefactor(dset_name, cfg, band["prefactor"])
            for name, band in dcfg["bands"].items()
        }
    else:
        prefactor = _prefactor(dset_name, cfg, dcfg["prefactor"])
    return {
        "mode": "map",
        "prefactor": prefactor,
        "objective": chisq_objective,
        "point_sources": dcfg.get("point_sources", []),
    }


def _make_beam(cfg: dict, beam_cfg: dict) -> jax.Array:
    """
    Make a double Gaussian beam on the model grid.

    Parameters
    ----------
    cfg : dict
        The config, for `coords.dr` and `coords.r_map`.
    beam_cfg : dict
        The beam's `fwhm1` and `fwhm2` in arcsec and `amp1` and `amp2`.

    Returns
    -------
    beam : jax.Array
        The beam.
    """
    dr = eval(str(cfg["coords"]["dr"]))
    r_map = eval(str(cfg["coords"]["r_map"]))
    return wu.beam_double_gauss(
        dr,
        eval(str(beam_cfg["fwhm1"])),
        eval(str(beam_cfg["amp1"])),
        eval(str(beam_cfg["fwhm2"])),
        eval(str(beam_cfg["amp2"])),
        max_npix=2 * int(r_map / dr),
    )


def make_metadata(dset_name: str, cfg: dict, info: dict) -> tuple[MetaData, ...]:
    """
    Make the beam and prefactor of an ACT dataset.

    Parameters
    ----------
    dset_name : str
        Name of the dataset in the config.
    cfg : dict
        The config.
    info : dict
        From `get_info`.

    Returns
    -------
    metadata : tuple[MetaData, ...]
        One beam and prefactor, or one per band that only applies to that band's map if the
        dataset has `bands`.
    """
    dcfg = cfg["datasets"][dset_name]
    exclude = tuple(info["point_sources"])
    if dcfg.get("bands") is not None:
        return tuple(
            BeamConvAndPrefac(
                _make_beam(cfg, band["beam"]),
                info["prefactor"][name],
                exclude=exclude,
                maps=(glob.escape(name),),
            )
            for name, band in dcfg["bands"].items()
        )
    beam = _make_beam(cfg, dcfg["beam"])
    return (BeamConvAndPrefac(beam, info["prefactor"], exclude=exclude),)


def preproc(dset: DataSet, cfg: dict, metamodel: MetaModel):
    _ = (dset, cfg, metamodel)


def postproc(dset: DataSet, cfg: dict, metamodel: MetaModel):
    _ = (dset, cfg, metamodel)


def postfit(dset: DataSet, cfg: dict, metamodel: MetaModel):
    outdir = dset.info["outdir"]
    # Residual map (or with noise from residual)
    res_map = cfg.get("res_map", cfg.get("map", True))
    mod_map = cfg.get("model_map", cfg.get("map", True))
    if res_map or mod_map:
        # Compute residual and either set it to the data or use it for noise
        if metamodel is None:
            raise ValueError(
                "Somehow trying to make a residual or model map with no model defined!"
            )
        dset_ind = metamodel.get_dataset_ind(dset.name)
        for i, imap in enumerate(dset.datavec.iter_solutions()):
            pred = metamodel.model_proj(dset_ind, i)
            if res_map:
                hdu = fits.PrimaryHDU(
                    data=np.asarray(imap.data - pred).T, header=imap.wcs.to_header()
                )
                hdul = fits.HDUList([hdu])
                hdul.writeto(
                    os.path.join(outdir, dset.name, f"{imap.name}_residual.fits"),
                    overwrite=True,
                )
            if mod_map:
                hdu = fits.PrimaryHDU(
                    data=np.asarray(pred).T, header=imap.wcs.to_header()
                )
                hdul = fits.HDUList([hdu])
                hdul.writeto(
                    os.path.join(outdir, dset.name, f"{imap.name}_truth.fits"),
                    overwrite=True,
                )

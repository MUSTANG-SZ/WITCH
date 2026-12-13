import glob
import os
from copy import deepcopy
from types import SimpleNamespace

import jax.numpy as jnp
import minkasi
import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve
from astropy.wcs import WCS
from jitkasi.group import Group
from jitkasi.tod import TODVec
from minkasi.tools import presets_by_source as pbs
from mpi4py import MPI
from scipy.ndimage import map_coordinates

import witch.utils as wu
from witch import grid
from witch.containers import MetaModel
from witch.dataset import BeamConvAndPrefac, DataSet, MetaData
from witch.fitter import print_once

from ...objective import chisq_objective
from . import mapmaking as mm
from .utils import from_minkasi, from_minkasi_tod, to_minkasi, update_minkasi


def get_files(dset_name: str, cfg: dict) -> list:
    todroot = cfg["paths"].get("data", cfg["paths"]["tods"])
    if not os.path.isabs(todroot):
        todroot = os.path.join(
            os.environ.get("WITCH_DATROOT", os.environ["HOME"]), todroot
        )
    todroot_dset = os.path.join(todroot, dset_name)
    if os.path.isdir(todroot_dset):
        todroot = todroot_dset
    tod_names = glob.glob(
        os.path.join(
            todroot,
            cfg["datasets"][dset_name].get("glob", cfg["paths"].get("glob", "*.fits")),
        )
    )
    bad_tod, _ = pbs.get_bad_tods(
        cfg["name"], ndo=cfg["paths"]["ndo"], odo=cfg["paths"]["odo"]
    )
    if "cut" in cfg["paths"]:
        bad_tod += cfg["paths"]["cut"]
    tod_names = minkasi.tods.io.cut_blacklist(tod_names, bad_tod)
    tod_names.sort()
    ntods = cfg["datasets"][dset_name].get("ntods", None)
    tod_names = tod_names[:ntods]
    return tod_names


def load_tods(dset_name: str, cfg: dict, fnames: list, comm: MPI.Intracomm) -> TODVec:
    # Point minkasi at this dataset's comm (mm.minkasi is the same module)
    if minkasi.have_mpi:
        update_minkasi(minkasi, comm)
    # Now load
    tods = []
    for fname in fnames:
        dat = minkasi.tods.io.read_tod_from_fits(fname)
        # Truncate after downsampling so the fitted TOD has a good FFT length: the noise
        # model's DCT is an FFT of length 2(n - 1). Truncating before instead gives
        # 23626 -> 2362 samples, and 2 * 2361 = 2 * 3 * 787 needs a slow Bluestein FFT.
        minkasi.tods.processing.downsample_tod(dat)
        minkasi.tods.processing.truncate_tod(dat)
        tod = minkasi.tods.Tod(dat)
        tods += [Group([from_minkasi_tod(deepcopy(tod))])]
    todvec = TODVec(tods, comm)
    return todvec


def get_info(dset_name: str, cfg: dict, todvec: TODVec) -> dict:
    # Setup minkasi noise
    noise_class = eval(str(cfg["datasets"][dset_name]["minkasi_noise"]["class"]))
    noise_args = tuple(eval(str(cfg["datasets"][dset_name]["minkasi_noise"]["args"])))
    noise_kwargs = eval(str(cfg["datasets"][dset_name]["minkasi_noise"]["kwargs"]))
    # make a template map with desired pixel size an limits that cover the data
    # todvec.lims is MPI-aware and will return global limits, not just
    # the ones from private TODs
    lims = todvec.lims.block_until_ready()
    lims = [np.float64(lim) for lim in np.array(lims)]
    pixsize = cfg.get("pix_size", 2.0 / wu.rad_to_arcsec)
    skymap = minkasi.maps.SkyMap(lims, pixsize)
    prefactor = eval(str(cfg["datasets"][dset_name]["prefactor"]))
    return {
        "mode": "tod",
        "objective": chisq_objective,
        "lims": lims,
        "pixsize": pixsize,
        "skymap": skymap,
        "minkasi_noise_class": noise_class,
        "minkasi_noise_args": noise_args,
        "minkasi_noise_kwargs": noise_kwargs,
        "xfer": cfg["datasets"][dset_name].get("xfer", ""),
        "prefactor": prefactor,
        "point_sources": cfg["datasets"][dset_name].get("point_sources", []),
    }


def make_metadata(dset_name: str, cfg: dict, info: dict) -> tuple[MetaData, ...]:
    dr = eval(str(cfg["coords"]["dr"]))
    r_map = eval(str(cfg["coords"]["r_map"]))
    beam = wu.beam_double_gauss(
        dr,
        eval(str(cfg["datasets"][dset_name]["beam"]["fwhm1"])),
        eval(str(cfg["datasets"][dset_name]["beam"]["amp1"])),
        eval(str(cfg["datasets"][dset_name]["beam"]["fwhm2"])),
        eval(str(cfg["datasets"][dset_name]["beam"]["amp2"])),
        max_npix=2 * int(r_map / dr),
    )
    return (
        BeamConvAndPrefac(
            beam, info["prefactor"], exclude=tuple(info["point_sources"])
        ),
    )


def preproc(dset: DataSet, cfg: dict, metamodel: MetaModel):
    _ = metamodel
    lims = dset.info["lims"]
    pixsize = dset.info["pixsize"]
    noise_class = dset.info["minkasi_noise_class"]
    noise_args = dset.info["minkasi_noise_args"]
    noise_kwargs = dset.info["minkasi_noise_kwargs"]
    outdir = dset.info["outdir"]
    thresh = cfg["datasets"][dset.name].get("mask", None)
    if thresh and type(thresh) is not int:
        thresh = 20  # TODO: dynamically set threshold
    if not cfg.get("noise_map", False):
        return
    print_once("Making noise map")
    noise_vec = to_minkasi(dset.datavec, False)  # We always take a mem hit here...
    noise_skymap = minkasi.maps.SkyMap(lims, pixsize)
    for i, tod in enumerate(noise_vec.tods):
        tod.info["dat_calib"] *= (-1) ** ((minkasi.myrank + minkasi.nproc * i) % 2)
    minkasi.barrier()
    noise_mapset = mm.make_maps(
        noise_vec,
        noise_skymap,
        noise_class,
        noise_args,
        noise_kwargs,
        os.path.join(outdir, dset.name, "noise"),
        0,
        cfg["datasets"][dset.name]["dograd"],
        thresh=thresh,
        return_maps=True,
    )
    if noise_mapset is None:
        raise ValueError("Noise mapset is none?")
    nmap = noise_mapset.maps[0].map
    kernel = Gaussian2DKernel(int(10 / (pixsize * wu.rad_to_arcsec)))
    nmap = convolve(nmap, kernel)
    flags = wu.get_radial_mask(nmap, pixsize * wu.rad_to_arcsec, 60.0)
    print_once(
        "Noise in central 1 arcmin is {:.2f}uK".format(np.std(nmap[flags]) * 1e6)
    )


def postproc(dset: DataSet, cfg: dict, metamodel: MetaModel):
    _ = metamodel
    skymap = dset.info["skymap"]
    noise_class = dset.info["minkasi_noise_class"]
    noise_args = dset.info["minkasi_noise_args"]
    noise_kwargs = dset.info["minkasi_noise_kwargs"]
    outdir = dset.info["outdir"]
    thresh = cfg["datasets"][dset.name].get("mask", None)
    if thresh and type(thresh) is not int:
        thresh = 20  # TODO: dynamically set threshold
    # Make signal maps
    if cfg.get("sig_map", cfg.get("map", True)):
        todvec_minkasi = to_minkasi(dset.datavec, cfg["mem_starved"])
        print_once("Making signal map")
        # First make the signal map and use it to re-estimate the TOD noise
        # Note that we don't want to mask here as otherwise that will leak into
        # the noise reestimation
        mapset = mm.make_maps(
            todvec_minkasi,
            skymap,
            noise_class,
            noise_args,
            noise_kwargs,
            os.path.join(outdir, dset.name, "signal"),
            cfg["datasets"][dset.name]["npass"],
            cfg["datasets"][dset.name]["dograd"],
            return_maps=True,
        )
        if mapset is None:
            raise ValueError("No mapset returned!")
        todvec = dset.datavec
        if cfg["mem_starved"]:
            todvec = from_minkasi(todvec_minkasi, dset.datavec.comm)
        else:
            # Recompute each group's noise from the corresponding residual TODs
            # Minkasi's flattened TOD order matches TODVec.iter_tods()
            residuals = []
            for tod, tod_minkasi in zip(todvec.iter_tods(), todvec_minkasi.tods):
                mat = 0 * tod_minkasi.info["dat_calib"].copy()
                for m in mapset.maps:
                    m.map2tod(tod_minkasi, mat)
                mat -= np.mean(mat, axis=-1)[..., None]  # Avoid overflow
                residuals.append(tod.data - jnp.array(mat))
            offset = 0
            for group in todvec:
                group_data = tuple(residuals[offset : offset + len(group)])
                offset += len(group)
                group.recompute_noise(
                    group_data,
                    *dset.noise_args,
                    **dset.noise_kwargs,
                )
        if thresh:
            # If masking, remake the signal map with the mask applied.
            mm.make_maps(
                todvec_minkasi,
                skymap,
                noise_class,
                noise_args,
                noise_kwargs,
                os.path.join(outdir, dset.name, "signal"),
                cfg["datasets"][dset.name]["npass"],
                cfg["datasets"][dset.name]["dograd"],
                thresh=thresh,
            )
        if cfg.get("ntods_map", False):
            if minkasi.nproc > 1:
                print(
                    "Warning: running bunched TOD mapmaking with mpi is not reccomeneded. The bundles will be NPROC x NTODS_MAP and may lead to hanging code."
                )
            step = int(cfg.get("ntods_map", 1))
            todvec_copy = dset.datavec.copy(deep=True)
            flat_tods = list(todvec_copy.iter_tods())
            for i in range(int(np.ceil(len(flat_tods) / step))):
                cur_tods = flat_tods[i * step : (i + 1) * step]
                cur_vec = TODVec([Group([tod]) for tod in cur_tods], todvec_copy.comm)
                cur_vec = to_minkasi(cur_vec, cfg["mem_starved"])
                mm.make_maps(
                    cur_vec,
                    skymap,
                    noise_class,
                    noise_args,
                    noise_kwargs,
                    os.path.join(outdir, dset.name, "signal_{}".format(i)),
                    cfg["datasets"][dset.name]["npass"],
                    cfg["datasets"][dset.name]["dograd"],
                    return_maps=False,
                )
                del cur_tods
                del cur_vec
            print("DONE INDV TODS")
            del todvec_copy
        del todvec_minkasi
    else:
        print_once(
            "Not making signal map, this means that your starting noise may be more off"
        )


def postfit(dset: DataSet, cfg: dict, metamodel: MetaModel):
    lims = dset.info["lims"]
    pixsize = dset.info["pixsize"]
    skymap = dset.info["skymap"]
    minkasi_noise_class = dset.info["minkasi_noise_class"]
    minkasi_noise_args = dset.info["minkasi_noise_args"]
    minkasi_noise_kwargs = dset.info["minkasi_noise_kwargs"]
    thresh = cfg["datasets"][dset.name].get("mask", None)
    if thresh and type(thresh) is not int:
        thresh = 20  # TODO: dynamically set threshold
    outdir = dset.info["outdir"]
    # Residual map (or with noise from residual)
    if cfg.get("res_map", cfg.get("map", True)):
        # Compute residual and either set it to the data or use it for noise
        if metamodel is None:
            raise ValueError(
                "Somehow trying to make a residual map with no model defined!"
            )
        dataset_ind = metamodel.get_dataset_ind(dset.name)
        todvec_minkasi = to_minkasi(dset.datavec, False)
        # Make signal res map
        for i, tod in enumerate(todvec_minkasi.tods):
            pred = metamodel.model_proj(dataset_ind, i)
            tod.set_noise(
                minkasi_noise_class,
                tod.info["dat_calib"] - pred,
                *minkasi_noise_args,
                **minkasi_noise_kwargs,
            )
        print_once("Making signal map with residual noise")
        mm.make_maps(
            todvec_minkasi,
            skymap,
            minkasi_noise_class,
            minkasi_noise_args,
            minkasi_noise_kwargs,
            os.path.join(outdir, dset.name, "signal_res_noise"),
            cfg["datasets"][dset.name]["npass"],
            cfg["datasets"][dset.name]["dograd"],
            thresh=thresh,
        )
        # Make residual maps
        for i, tod in enumerate(todvec_minkasi.tods):
            pred = metamodel.model_proj(dataset_ind, i)
            tod.info["dat_calib"] -= np.array(pred)
            tod.set_noise(
                minkasi_noise_class, *minkasi_noise_args, **minkasi_noise_kwargs
            )
        print_once("Making residual map")
        mm.make_maps(
            todvec_minkasi,
            skymap,
            minkasi_noise_class,
            minkasi_noise_args,
            minkasi_noise_kwargs,
            os.path.join(outdir, dset.name, "residual"),
            cfg["datasets"][dset.name]["npass"],
            cfg["datasets"][dset.name]["dograd"],
            thresh=thresh,
        )
        # Make Model maps
        if cfg.get("model_map", False):
            print_once("Making model map")
            if metamodel is None:
                raise ValueError(
                    "Somehow trying to make a model map with no model defined!"
                )
            model_skymap = minkasi.maps.SkyMap(lims, pixsize)
            dataset_ind = metamodel.get_dataset_ind(dset.name)
            # to_minkasi copies the data so dset.datavec is untouched
            model_todvec = to_minkasi(dset.datavec, False)
            for i, tod in enumerate(model_todvec.tods):
                # Keep the noise from the real data so the model is filtered like the data map
                tod.set_noise(
                    minkasi_noise_class,
                    tod.info["dat_calib"],
                    False,
                    *minkasi_noise_args,
                    **minkasi_noise_kwargs,
                )
                tod.info["dat_calib"] = np.ascontiguousarray(
                    np.array(metamodel.model_proj(dataset_ind, i))
                )
            mm.make_maps(
                model_todvec,
                model_skymap,
                minkasi_noise_class,
                minkasi_noise_args,
                minkasi_noise_kwargs,
                os.path.join(outdir, dset.name, "model"),
                cfg["datasets"][dset.name]["npass"],
                cfg["datasets"][dset.name]["dograd"],
                thresh=thresh,
            )
            # The beam is sampled at coords.dr, so evaluate there and interpolate onto the map pixels (see model_on_skymap)
            dr = float(eval(str(cfg["coords"]["dr"])))
            model_skymap.map = model_on_skymap(metamodel, dataset_ind, model_skymap, dr)
            if minkasi.myrank == 0:
                model_skymap.write(
                    os.path.join(outdir, dset.name, "model", "truth.fits")
                )


def resampled_wcs(
    wcs: WCS, shape: tuple[int, int], pix: float, margin: int = 4
) -> tuple[WCS, tuple[int, int]]:
    """
    A grid with pixels of another size covering a map's footprint (plus a margin), with the same projection and
    reference point.
    Parameters
    ----------
    wcs : WCS
        The map's WCS (minkasi layout: map[i, j] is FITS pixel (i, j), i along RA).
    shape : tuple[int, int]
        The map's shape.
    pix : float
        Pixel size of the new grid, arcsec.
    margin : int, default: 4
        Extra pixels of the new grid on each side.
    Returns
    -------
    new : WCS
        WCS of the new grid.
    new_shape : tuple[int, int]
        Its shape, same layout as the map.
    """
    scale = np.abs(np.diag(wcs.celestial.pixel_scale_matrix)) * 3600 / pix
    new = wcs.deepcopy()
    new.wcs.cdelt = np.asarray(wcs.wcs.cdelt) / scale
    # FITS: intermediate coordinate (p + 1 - crpix) cdelt for 0-based pixel p. Put the map's lower edge (its pixel
    # -0.5) at the new grid's pixel margin - 0.5
    new.wcs.crpix = 0.5 + margin - (0.5 - np.asarray(wcs.wcs.crpix)) * scale
    new_shape = tuple(int(np.ceil(n * s)) + 2 * margin for n, s in zip(shape, scale))
    return new, new_shape


def model_on_skymap(
    metamodel: MetaModel,
    dataset_ind: int,
    skymap: minkasi.maps.SkyMap,
    dr: float | None = None,
) -> np.ndarray:
    """
    The model as a dataset sees it (with its metadata: beam and prefactor) evaluated on the pixels of a minkasi
    skymap, without any mapmaking filtering ("truth" map). The beam is sampled at the fit grid's pixel size
    (coords.dr), so if the skymap's pixels differ from `dr` the model is evaluated on a dr grid covering the skymap
    and interpolated onto its pixels (cubic spline; the beamed model is smooth on the scale of dr).
    Parameters
    ----------
    metamodel : MetaModel
        The metamodel; its models' grids are swapped for the skymap's and restored.
    dataset_ind : int
        Index of the dataset whose metadata to apply.
    skymap : minkasi.maps.SkyMap
        Map whose WCS and shape to use.
    dr : float | None, default: None
        The fit grid's pixel size (coords.dr) in arcsec. None: the skymap's pixels are taken to be that size.
    Returns
    -------
    np.ndarray
        The model on the skymap pixels, shape skymap.map.shape.
    """
    pix = float(np.abs(skymap.wcs.celestial.pixel_scale_matrix[0, 0])) * 3600
    if dr is not None and not np.isclose(pix, dr, rtol=1e-6):
        wcs, shape = resampled_wcs(skymap.wcs, skymap.map.shape, dr)
        fine = model_on_skymap(
            metamodel, dataset_ind, SimpleNamespace(wcs=wcs, map=np.empty(shape))
        )
        ii, jj = np.indices(skymap.map.shape)
        ra, dec = skymap.wcs.wcs_pix2world(ii, jj, 0)
        pi, pj = wcs.wcs_world2pix(ra, dec, 0)
        return map_coordinates(fine, [pi, pj], order=3, mode="nearest")
    x, y, _, x0, y0 = grid.make_grid_from_wcs(
        skymap.wcs,
        skymap.map.shape[0],
        skymap.map.shape[1],
        1.0,  # placeholder LOS axis (2 samples), replaced by the fit grid's below
        1.0,
        # Model structures are offsets from the fit grid origin, not the map center
        x0=float(metamodel.models[0].xyz[3]) / wu.rad_to_arcsec,
        y0=float(metamodel.models[0].xyz[4]) / wu.rad_to_arcsec,
    )
    orig_grids = [deepcopy(tm.xyz) for tm in metamodel.models]
    try:
        # Keep each model's own LOS axis: the LOS integral weights its samples by the model's dz (coords.dz), so any
        # other z sampling scales the model (a fixed 2" axis made the truth 2x too deep for dz = 4")
        for tm, og in zip(metamodel.models, orig_grids):
            tm.xyz = (x, y, og[2], x0, y0)
        return np.asarray(metamodel.model_grid(dataset_ind))
    finally:
        for tm, og in zip(metamodel.models, orig_grids):
            tm.xyz = og

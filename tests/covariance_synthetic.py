"""
Deterministic synthetic ACT/Planck-like maps for the covariance tests, and the option sets that
are compared with the original covariance pipeline (see `scripts/make_covariance_reference.py`).
"""

from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

SHAPE = (120, 120)  # (ny, nx), 0.5 arcmin CAR
CENTRE = (30.0, -20.0)  # RA, Dec of the map centre in degrees
# Tile centres and edges avoid pixel edges and centres: pixell versions round those ties differently
WIDTH = 0.245  # cluster tile width in degrees, 29.4 pixels
OFFSET = 0.27  # background tile offsets in degrees
NSPLIT = 4
# name: (instrument, array, freq, beam sigma in pixels, white noise per split in uK, scan)
BANDS = {
    "act_f090": ("act", "pa5", 98, 2.0, 40.0, "dr6v2"),
    "act_f150": ("act", "pa4", 150, 1.4, 60.0, "dr6v2"),
    "planck_f100": ("planck", "npipe", 100, 4.0, 120.0, "npipe"),
}
BACKGROUND = [
    (CENTRE[0] + dra, CENTRE[1] + ddec)
    for dra, ddec in (
        (-OFFSET, OFFSET),
        (OFFSET, OFFSET),
        (-OFFSET, -OFFSET),
        (OFFSET, -OFFSET),
    )
]
# Option sets: (original pipeline config, WITCH Settings kwargs, whitening per band)
OPTION_SETS: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, tuple]]] = {
    "a3016": (
        {
            "apod_pix": 8,
            "smooth_total": 1,
            "smooth_total_pix": 1.25,
            "noise_type": "inst",
        },
        {"apod_pix": 8, "smooth_total_pix": 1.25, "noise_type": "inst"},
        {},
    ),
    "options": (
        {
            "apod_pix": 5,
            "smooth_total": 0,
            "noise_type": "all",
            "rad_avg_noise": 1,
            "rad_avg_signal": 1,
            "rad_avg_total": 1,
            "rad_avg_bsize": 1500,
            "use_cluster_only_for_noise": True,
            "whiten_act": True,
            "whiten_planck": True,
        },
        {
            "apod_pix": 5,
            "smooth_total_pix": 0.0,
            "noise_type": "all",
            "rad_avg_noise": True,
            "rad_avg_signal": True,
            "rad_avg_total": True,
            "rad_avg_bsize": 1500,
            "use_cluster_only_for_noise": True,
        },
        {
            "act_f090": (6000, 8000),
            "act_f150": (6000, 8000),
            "planck_f100": (5000, 6000, 6000),
        },
    ),
}
ORIGINAL_DEFAULTS = {
    "system_type": "real",
    "noise_type": "inst",
    "apod_pix": 20,
    "rad_avg_noise": 0,
    "rad_avg_signal": 0,
    "rad_avg_total": 0,
    "rad_avg_bsize": 200,
    "smooth_noise": 0,
    "smooth_signal": 0,
    "smooth_total": 1,
    "smooth_noise_pix": 1.25,
    "smooth_signal_pix": 1.25,
    "smooth_total_pix": 1.25,
    "apply_region_weight": False,
    "cluster_region_noise_rescale": False,
    "cluster_region_noise_rescale_lmin": 500,
    "apply_transfer_to_tpsd": False,
    "rescale_by_transfer": False,
    "whiten_planck": False,
    "whiten_act": False,
    "use_cluster_only_for_noise": False,
}


def header() -> fits.Header:
    """
    CAR header of the synthetic maps, ACT-like (CRVAL at 0, 0 and RA decreasing with x), with
    `CENTRE` at the centre of pixel `SHAPE // 2`.

    Returns
    -------
    header : fits.Header
        The header.
    """
    h = fits.Header()
    cdelt = 0.5 / 60
    h.update(
        {
            "CTYPE1": "RA---CAR",
            "CTYPE2": "DEC--CAR",
            "CDELT1": -cdelt,
            "CDELT2": cdelt,
            "CRVAL1": 0.0,
            "CRVAL2": 0.0,
            "CRPIX1": SHAPE[1] // 2 + 1 + CENTRE[0] / cdelt,
            "CRPIX2": SHAPE[0] // 2 + 1 - CENTRE[1] / cdelt,
            "CUNIT1": "deg",
            "CUNIT2": "deg",
            "BUNIT": "uK",
        }
    )
    return h


def _field(sigma_beam: float, sky_ft: np.ndarray) -> np.ndarray:
    """
    The shared sky smoothed by a Gaussian beam.

    Parameters
    ----------
    sigma_beam : float
        Beam sigma in pixels.
    sky_ft : np.ndarray
        Fourier transform of the sky.

    Returns
    -------
    field : np.ndarray
        The beam smoothed sky.
    """
    ky = np.fft.fftfreq(SHAPE[0])[:, None]
    kx = np.fft.fftfreq(SHAPE[1])[None, :]
    beam = np.exp(-2 * np.pi**2 * sigma_beam**2 * (kx**2 + ky**2))
    return np.fft.ifft2(sky_ft * beam).real


def write_inputs(
    root: Path, seed: int = 0, sky_amp: float = 0.05, flat_depth: bool = False
) -> dict[str, dict[str, Any]]:
    """
    Write coadd, split and inverse variance maps of every band, float32 like ACT products.
    The bands share a red sky (smoothed by their beams) and have white noise whose depth varies
    across the map and between splits. Each coadd is the inverse variance weighted split mean.

    Parameters
    ----------
    root : Path
        Directory to write to, one subdirectory per band.
    seed : int, default: 0
        Random seed.
    sky_amp : float, default: 0.05
        Amplitude of the shared sky, 0 for white noise only.
    flat_depth : bool, default: False
        Make the noise depth the same everywhere (still different between splits).

    Returns
    -------
    bands : dict[str, dict[str, Any]]
        Band configs as in a WITCH config (`map`, `ivar`, `splits`, `instrument`, `array`,
        `freq`, `scan`), with paths relative to `root`.
    """
    rng = np.random.default_rng(seed)
    ky = np.fft.fftfreq(SHAPE[0])[:, None]
    kx = np.fft.fftfreq(SHAPE[1])[None, :]
    power = 1.0 / (kx**2 + ky**2 + 1e-3) ** 1.5
    sky_ft = np.fft.fft2(rng.standard_normal(SHAPE)) * np.sqrt(power) * sky_amp
    ramp = 0.0 if flat_depth else 0.5 * np.linspace(0, 1, SHAPE[1])[None, :]
    depth = (1.0 + ramp) * np.ones(SHAPE)
    hdr = header()
    out = {}
    for name, (inst, array, freq, beam, sigma, scan) in BANDS.items():
        (root / name).mkdir(parents=True, exist_ok=True)
        sky = _field(beam, sky_ft)
        maps, ivars = [], []
        for k in range(NSPLIT):
            ivar = depth * (1 + 0.3 * k) / sigma**2
            maps.append(sky + rng.standard_normal(SHAPE) / np.sqrt(ivar))
            ivars.append(ivar)
        ivar_tot = np.sum(ivars, axis=0)
        coadd = np.sum([m * v for m, v in zip(maps, ivars)], axis=0) / ivar_tot
        files = {"coadd_map": coadd, "coadd_ivar": ivar_tot}
        files |= {f"set{k}_map": m for k, m in enumerate(maps)}
        files |= {f"set{k}_ivar": v for k, v in enumerate(ivars)}
        for tag, data in files.items():
            fits.writeto(
                root / name / f"{tag}.fits",
                data.astype(np.float32),
                hdr,
                overwrite=True,
            )
        out[name] = {
            "map": f"{name}/coadd_map.fits",
            "ivar": f"{name}/coadd_ivar.fits",
            "splits": [
                {"map": f"{name}/set{k}_map.fits", "ivar": f"{name}/set{k}_ivar.fits"}
                for k in range(NSPLIT)
            ],
            "instrument": inst,
            "array": array,
            "freq": freq,
            "scan": scan,
        }
    return out


def original_config(
    root: Path, bands: dict[str, dict[str, Any]], options: dict[str, Any]
) -> dict:
    """
    Config of the original pipeline (`cov_maker.py`) for these inputs.

    Parameters
    ----------
    root : Path
        Directory the inputs were written to.
    bands : dict[str, dict[str, Any]]
        From `write_inputs`.
    options : dict[str, Any]
        Overrides of `ORIGINAL_DEFAULTS`.

    Returns
    -------
    config : dict
        The config.
    """
    datasets = {
        name: {
            "instrument": b["instrument"],
            "array": b["array"],
            "frequency": b["freq"],
            "scan": b["scan"],
            "covariance": {
                "data_dir": str(root),
                "coadd": {"map": b["map"], "ivar": b["ivar"]},
                "splits": b["splits"],
            },
        }
        for name, b in bands.items()
    }
    return {
        "covariance_regions": {
            "cluster": {"ra": CENTRE[0], "dec": CENTRE[1], "width": WIDTH},
            "background": [
                {"ra": ra, "dec": dec, "width": WIDTH} for ra, dec in BACKGROUND
            ],
        },
        "covariance_datasets": list(bands),
        "datasets": datasets,
        **ORIGINAL_DEFAULTS,
        **options,
    }

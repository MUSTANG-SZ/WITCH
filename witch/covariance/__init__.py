"""
Total covariance of map tiles in Fourier space, for `witch.noise.NoiseMapCov`.

The covariance of every pair of bands on the cluster tile is the mean over background tiles of the
windowed cross spectra of the coadds (CMB, foregrounds and instrument noise together), optionally
split into noise (from split residuals) and signal, smoothed and whitened. See
`bundle.make_covariance` for the steps and `bundle.Settings` for the options.

Adapted from the ACT covariance pipeline in Noise-Covariance-Modification-for-WITCH.
Needs `pixell` (the `act` extra).
"""

from .bundle import (
    Band,
    Settings,
    check_bundle,
    cluster_chi2,
    make_covariance,
    reusable,
    save_bundle,
    tile_layout,
    tile_spectra,
)
from .geometry import Layout
from .plots import (
    plot_beams,
    plot_covariance,
    plot_footprint,
    plot_modes,
    plot_passbands,
    plot_stamps,
    plot_tiles,
)

__all__ = [
    "Band",
    "Layout",
    "Settings",
    "check_bundle",
    "cluster_chi2",
    "make_covariance",
    "plot_beams",
    "plot_covariance",
    "plot_footprint",
    "plot_modes",
    "plot_passbands",
    "plot_stamps",
    "plot_tiles",
    "reusable",
    "save_bundle",
    "tile_layout",
    "tile_spectra",
]

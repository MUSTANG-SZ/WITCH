"""
Tile geometry for the covariance estimate: the cluster tile and the background tiles share one
odd shape on the native pixel grid of the maps.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.io import fits
from pixell import enmap, wcsutils
from typing_extensions import Self

Region = list[list[float]]
Geometry = tuple[tuple[int, ...], object]
# Neighbours of the cluster tile used by `auto_background`, as steps along (y, x) in pixels
NEIGHBOURS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]


def bundle_tile(bundle: Mapping[str, Any]) -> Geometry:
    """
    The cluster tile of a covariance bundle.

    Parameters
    ----------
    bundle : Mapping[str, Any]
        From `bundle.make_covariance` or `numpy.load`, also one of the original pipeline.

    Returns
    -------
    tile : Geometry
        `(shape, wcs)` of the tile.
    """
    shape = tuple(int(n) for n in bundle["shape"])
    return shape, wcsutils.WCS(fits.Header.fromstring(str(bundle["wcs_header"])))


@dataclass(frozen=True)
class Layout:
    """
    The cluster tile and its background tiles.

    Attributes
    ----------
    cluster : Geometry
        `(shape, wcs)` of the cluster tile.
    background : list[Geometry]
        The background tiles, all with the cluster tile's shape.
    labels : list[str]
        Label of each background tile.
    """

    cluster: Geometry
    background: list[Geometry]
    labels: list[str]

    @property
    def tiles(self) -> list[Geometry]:
        """The background tiles followed by the cluster tile."""
        return [*self.background, self.cluster]

    @property
    def centres(self) -> np.ndarray:
        """`(ra, dec)` of the centre of each background tile in degrees, shape `(ntile, 2)`."""
        return np.array(
            [
                np.rad2deg(enmap.pix2sky(*g, (np.array(g[0]) - 1) / 2))[::-1]
                for g in self.background
            ]
        )

    @classmethod
    def from_bundle(cls, bundle: Mapping[str, Any]) -> Self:
        """
        The layout a covariance bundle was made with.

        Parameters
        ----------
        bundle : Mapping[str, Any]
            From `bundle.make_covariance` or `numpy.load`.

        Returns
        -------
        layout : Layout
            The layout, including background tiles that were dropped by the KS test.
        """
        shape, wcs = bundle_tile(bundle)
        centres = np.deg2rad(np.asarray(bundle["background"])[:, ::-1]).T
        steps = np.rint(enmap.sky2pix(shape, wcs, centres).T) - np.array(shape) // 2
        return cls(
            (shape, wcs),
            [(shape, shift_wcs(wcs, *step)) for step in steps],
            [str(label) for label in bundle["background_labels"]],
        )


def shift_wcs(wcs, dy: float, dx: float):
    """
    WCS of a map that starts `(dy, dx)` pixels after another on the same grid.

    Parameters
    ----------
    wcs : astropy.wcs.WCS
        The WCS.
    dy, dx : float
        Offset of the new first pixel.

    Returns
    -------
    shifted : astropy.wcs.WCS
        A shifted copy.
    """
    wcs = wcs.deepcopy()
    wcs.wcs.crpix -= np.array([dx, dy])
    return wcs


def make_region(ra: float, dec: float, width: float) -> Region:
    """
    Sky box of a covariance region.

    Parameters
    ----------
    ra, dec : float
        Centre in degrees.
    width : float
        Width along RA and Dec in coordinate degrees (not scaled by cos(Dec)).

    Returns
    -------
    region : list[list[float]]
        `[[dec_min, ra_min], [dec_max, ra_max]]` in radians, as `pixell.enmap` boxes are.
    """
    ra, dec, width = np.deg2rad([ra, dec, width])
    return [[dec - width / 2, ra - width / 2], [dec + width / 2, ra + width / 2]]


def covariance_region_geometries(
    filename: str, sky_regions: Sequence[Region]
) -> list[Geometry]:
    """
    Odd-sized native-grid tiles for the background regions and the cluster region.
    The cluster region (the last one) sets the tile shape, trimmed by a pixel on each even axis
    so the tile has a central pixel. Each background tile is centred on its region's centre.

    Parameters
    ----------
    filename : str
        Reference map whose pixel grid the tiles are cut from.
    sky_regions : Sequence[Region]
        Background regions followed by the cluster region, see `make_region`.

    Returns
    -------
    geometries : list[Geometry]
        `(shape, wcs)` of each tile, in the order of `sky_regions`.

    Raises
    ------
    ValueError
        If the cluster region covers no pixels or a region has no valid centre.
    """
    shape, wcs = enmap.read_map_geometry(filename)
    shape = shape[-2:]
    require_sky_coverage(filename, sky_regions[-1:])
    bounds = enmap.subinds(shape, wcs, sky_regions[-1], cap=False)
    # Reverse-axis slices stop one pixel before the lowest included pixel
    reverse_axes = bounds[2] < 0
    cluster_start = np.minimum(bounds[0], bounds[1]) + reverse_axes
    box_shape = np.abs(bounds[1] - bounds[0])
    if np.any(box_shape == 0):
        raise ValueError(
            "The cluster covariance region must cover at least one pixel per axis."
        )
    tile_shape = box_shape - (box_shape % 2 == 0)
    half_shape = tile_shape // 2
    starts = []
    for box in sky_regions:
        center = enmap.sky2pix(shape, wcs, np.mean(box, axis=0))
        if not np.isfinite(center).all():
            raise ValueError("A covariance region has an invalid sky center.")
        starts.append(np.rint(center).astype(int) - half_shape)
    starts[-1] = np.clip(
        starts[-1], cluster_start, cluster_start + box_shape - tile_shape
    )
    return [
        enmap.slice_geometry(
            shape,
            wcs,
            tuple(
                slice(int(lo), int(lo + size)) for lo, size in zip(start, tile_shape)
            ),
            nowrap=True,
        )
        for start in starts
    ]


def tile_inside(filename: str, geometry: Geometry) -> bool:
    """
    Whether a tile can be copied from a map without padding.

    Parameters
    ----------
    filename : str
        The map.
    geometry : Geometry
        `(shape, wcs)` of the tile, on the map's pixel grid.

    Returns
    -------
    inside : bool
        True if the map covers the tile (RA may wrap on a full-sky cylindrical map).

    Raises
    ------
    ValueError
        If the tile is not on the map's pixel grid.
    """
    shape, wcs = enmap.read_map_geometry(filename)
    tile_shape, tile_wcs = geometry
    if not wcsutils.is_compatible(wcs, tile_wcs):
        raise ValueError(
            f"{filename} is not aligned to the reference covariance pixel grid."
        )
    pixel_period = round(360 / abs(wcs.wcs.cdelt[0])) if wcsutils.is_cyl(wcs) else 0
    wraps_ra = pixel_period > 0 and shape[-1] >= pixel_period
    lo, hi = enmap.pixbox_of(wcs, tile_shape, tile_wcs)
    inside = (lo >= 0) & (hi <= shape[-2:])
    return bool(inside[0] and (wraps_ra or inside[1]))


def require_covariance_coverage(filename: str, geometries: Sequence[Geometry]) -> None:
    """
    Check that each tile can be copied from a map without padding.

    Parameters
    ----------
    filename : str
        The map.
    geometries : Sequence[Geometry]
        The tiles.

    Raises
    ------
    ValueError
        If a tile is off the map's grid or not covered by it.
    """
    for index, geometry in enumerate(geometries):
        if not tile_inside(filename, geometry):
            raise ValueError(
                f"{filename} does not cover covariance tile {index + 1}. "
                "Check the FITS WCS or use a larger cutout."
            )


def require_sky_coverage(filename: str, regions: Sequence[Region]) -> None:
    """
    Reject maps whose footprint misses a requested sky box.

    Parameters
    ----------
    filename : str
        The map, with an equatorial RA/Dec WCS.
    regions : Sequence[Region]
        Sky boxes, see `make_region`.

    Raises
    ------
    ValueError
        If the map has no RA/Dec WCS or does not cover a box.
    """
    shape, wcs = enmap.read_map_geometry(str(filename))
    ra_axis, dec_axis = wcs.wcs.ctype
    if not (ra_axis.startswith("RA---") and dec_axis.startswith("DEC--")):
        raise ValueError(f"{filename} has no equatorial RA/Dec FITS WCS.")
    ny, nx = shape[-2:]
    wraps_ra = wcsutils.is_cyl(wcs) and nx >= round(360 / abs(wcs.wcs.cdelt[0]))
    for (south, west), (north, east) in regions:
        corners = [[south, south, north, north], [west, east, west, east]]
        y, x = enmap.sky2pix(shape, wcs, corners, bcheck=True)
        inside_y = np.all(np.isfinite(y) & (y >= -0.5) & (y <= ny - 0.5))
        inside_x = np.all(np.isfinite(x)) and (
            wraps_ra or np.all((x >= -0.5) & (x <= nx - 0.5))
        )
        if not (inside_y and inside_x):
            ra, dec = np.rad2deg([(west + east) / 2, (south + north) / 2])
            raise ValueError(
                f"{filename} does not cover the full requested sky box "
                f"centered at RA={ra:.6f} deg, Dec={dec:.6f} deg. "
                "Check the FITS WCS or use a larger cutout."
            )


def compass(dy: int, dx: int, wcs) -> str:
    """
    Compass label of a neighbouring tile, from the directions of RA and Dec on the pixel grid.

    Parameters
    ----------
    dy, dx : int
        Step from the cluster tile along the pixel y and x axes, each -1, 0 or 1.
    wcs : astropy.wcs.WCS
        WCS of the grid, its CDELT signs set which way RA and Dec increase.

    Returns
    -------
    label : str
        One of N, NE, E, SE, S, SW, W, NW (east is increasing RA).
    """
    north = dy * np.sign(wcs.wcs.cdelt[1])
    east = dx * np.sign(wcs.wcs.cdelt[0])
    return {1: "N", 0: "", -1: "S"}[int(north)] + {1: "E", 0: "", -1: "W"}[int(east)]


def auto_background(
    cluster: Geometry,
    filenames: Sequence[str],
    gap: int = 0,
    exclude: Sequence[str] = (),
) -> tuple[list[Geometry], list[str]]:
    """
    The neighbouring tiles of the cluster tile on a 3x3 grid (as in Hincks et al. 2022) that every
    map covers with positive weight.

    Parameters
    ----------
    cluster : Geometry
        `(shape, wcs)` of the cluster tile.
    filenames : Sequence[str]
        The inverse variance maps of every band. A tile is kept only if each covers it and is
        positive everywhere in it.
    gap : int, default: 0
        Pixels between neighbouring tiles.
    exclude : Sequence[str], default: ()
        Compass labels of tiles to drop, see `compass`.

    Returns
    -------
    geometries : list[Geometry]
        The kept tiles.
    labels : list[str]
        Their compass labels.
    """
    tile_shape, tile_wcs = cluster
    unknown = set(exclude) - {compass(dy, dx, tile_wcs) for dy, dx in NEIGHBOURS}
    if unknown:
        raise ValueError(f"Unknown background tiles to exclude: {sorted(unknown)}")
    geometries, labels = [], []
    for dy, dx in NEIGHBOURS:
        label = compass(dy, dx, tile_wcs)
        if label in exclude:
            continue
        step = np.array([dy, dx]) * (np.array(tile_shape) + gap)
        geometry = (tuple(tile_shape), shift_wcs(tile_wcs, *step))
        if all(
            tile_inside(f, geometry) and np.all(read_tile(f, geometry) > 0)
            for f in filenames
        ):
            geometries.append(geometry)
            labels.append(label)
    return geometries, labels


def read_tile(filename: str, geometry: Geometry) -> enmap.ndmap:
    """
    Read a tile of a map, keeping only the first (temperature) component of a stack.

    Parameters
    ----------
    filename : str
        The map.
    geometry : Geometry
        `(shape, wcs)` of the tile.

    Returns
    -------
    tile : enmap.ndmap
        The 2D tile in float64.

    Raises
    ------
    ValueError
        If the map has fewer than 2 dimensions.
    """
    imap = enmap.read_map(str(filename), geometry=geometry)
    if imap.ndim < 2:
        raise ValueError(f"{filename} is not a map.")
    imap = imap.reshape((-1,) + imap.shape[-2:])[0] if imap.ndim > 2 else imap
    # FITS maps are often float32, differences of splits need float64
    return imap.astype(np.float64)

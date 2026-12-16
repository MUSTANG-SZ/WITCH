"""
Cut ACT (or any CAR) maps and inverse variance maps to a sky box on their native pixel grid, for
the covariance estimation of `witch.covariance`.

Example, the A3016-3017 tile and its 8 automatic background tiles:
    python scripts/make_act_cutouts.py --around 36.342 -42.008 2.0 \
        --product act_..._coadd_map_srcfree.fits cut/coadd_map.fits \
        --product act_..._coadd_ivar.fits cut/coadd_ivar.fits
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from pixell import enmap

from witch.covariance.geometry import require_sky_coverage


def around_box(ra: float, dec: float, width: float, margin: float) -> np.ndarray:
    """
    Box holding a tile and its 8 neighbours, the area `Settings(background=None)` needs.

    Parameters
    ----------
    ra, dec : float
        Centre of the cluster tile in degrees.
    width : float
        Tile width in coordinate degrees.
    margin : float
        Extra width on each side in degrees, for `gap` and pixel rounding.

    Returns
    -------
    box : np.ndarray
        `[[ra_min, dec_min], [ra_max, dec_max]]` in degrees.
    """
    half = 1.5 * width + margin
    return np.array([[ra - half, dec - half], [ra + half, dec + half]])


def write_cutout(
    source: Path, output: Path, box: np.ndarray, temperature_only: bool
) -> None:
    """
    Write the part of a map inside a box, keeping its units and polarisation convention.

    Parameters
    ----------
    source : Path
        Input FITS map.
    output : Path
        Output FITS file.
    box : np.ndarray
        `[[dec_min, ra_min], [dec_max, ra_max]]` in radians.
    temperature_only : bool
        Keep only Stokes I of an I, Q, U map.
    """
    cutout = enmap.read_map(str(source), box=box)
    if temperature_only and cutout.ndim == 3 and cutout.shape[0] == 3:
        cutout = cutout[0]
    header = cutout.wcs.to_header(relax=True)
    source_header = fits.getheader(source)
    for key in ("BUNIT", "POLCCONV"):
        if key in source_header:
            header[key] = source_header[key], source_header.comments[key]
    header["SRCFILE"] = source.name
    output.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(output, np.asarray(cutout), header, overwrite=True)
    print(f"Wrote {output}")


def main() -> None:
    """Parse the arguments, check every input covers the box, then write the cutouts."""
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument(
        "--box",
        nargs=4,
        type=float,
        metavar=("RA_MIN", "DEC_MIN", "RA_MAX", "DEC_MAX"),
        help="sky bounds in degrees, in increasing order",
    )
    where.add_argument(
        "--around",
        nargs=3,
        type=float,
        metavar=("RA", "DEC", "WIDTH"),
        help="the cluster tile and its 8 neighbours, for automatic background tiles",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.1,
        help="extra degrees on each side with --around",
    )
    parser.add_argument(
        "--product",
        action="append",
        nargs=2,
        type=Path,
        required=True,
        metavar=("SOURCE_FITS", "OUTPUT_FITS"),
        help="an input map and its cutout, repeat for more files",
    )
    parser.add_argument(
        "--temperature-only",
        action="store_true",
        help="keep only Stokes I of I, Q, U maps",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace existing cutouts"
    )
    parser.add_argument(
        "--debug", action="store_true", help="only cut the first product"
    )
    args = parser.parse_args()

    if args.around is not None:
        args.box = around_box(*args.around, args.margin).ravel()
    west, south, east, north = args.box
    if not np.isfinite(args.box).all() or not (
        west < east < west + 360 and -90 <= south < north <= 90
    ):
        parser.error("the box needs increasing finite RA and Dec bounds in degrees")
    box = np.deg2rad([[south, west], [north, east]])

    products = args.product[:1] if args.debug else args.product
    sources = {source.resolve() for source, _ in products}
    outputs = {output.resolve() for _, output in products}
    if sources & outputs or len(outputs) != len(products):
        parser.error("output paths must be distinct and differ from the source paths")
    for source, output in products:
        if output.exists() and not args.overwrite:
            parser.error(f"{output} exists, use --overwrite to replace it")
        require_sky_coverage(source, [box])
    for source, output in products:
        write_cutout(source, output, box, args.temperature_only)


if __name__ == "__main__":
    main()

import warnings
from collections.abc import Sequence
from copy import deepcopy
from typing import Optional

import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from . import core
from . import utils as wu
from .containers import Model, Parameter, Structure
from .grid import transform_grid
from .powerlaw import profile_to_broken_power


def array_to_tuple(arr):
    if isinstance(arr, list) or type(arr) is np.ndarray:
        return tuple(array_to_tuple(item) for item in arr)
    else:
        return arr


def bin_map(hdu, rbins, x0=None, y0=None, cunit=None):
    """
    Radially bin a map into rbins. Code adapted from CLASS

    Parameters
    ----------
    hdu : fits.HDUList
        hdu containing map to bin
    rbins : NDArray[np.floating]
        Bin edges in radians
    cunit : Union[None, np.floating], Default: None
        Pixel units. If None, will atempt to infer from imap

    Returns
    -------
    bin1d : NDArray[np.floating]
        Mean of the pixels in each bin, 0 for empty bins.
        The last bin runs from `rbins[-1]` out to the edge of the map.
    var1d : NDArray[np.floating]
        Variance of the pixels in each bin, 0 for empty bins.
    """

    if cunit is None:
        try:
            cunit = hdu[0].header["CUNIT1"].lower()
        except KeyError as e:
            raise e

    if (
        cunit.lower() == "rad"
        or cunit.lower() == "radian"
        or cunit.lower() == "radians"
    ):
        pixunits = 1
    elif (
        cunit.lower() == "deg"
        or cunit.lower() == "degree"
        or cunit.lower() == "degrees"
    ):
        pixunits = wu.rad_to_deg
    elif (
        cunit.lower() == "arcmin"
        or cunit.lower() == "arcminute"
        or cunit.lower() == "arcminutes"
    ):
        pixunits = wu.rad_to_arcmin
    elif (
        cunit.lower() == "arcsec"
        or cunit.lower() == "arcsecond"
        or cunit.lower() == "arcseconds"
    ):
        pixunits = wu.rad_to_arcsec
    else:
        raise ValueError("Error: cunit {} is not a valid pixel unit".format(cunit))

    pixsize = np.abs(hdu[0].header["CDELT1"]) / pixunits
    x0 = hdu[0].header["CRVAL1"] / pixunits
    y0 = hdu[0].header["CRVAL2"] / pixunits

    if np.abs(hdu[0].header["CDELT1"]) != np.abs(hdu[0].header["CDELT2"]):
        warnings.warn(
            "Warning: non-square pixels: RA: {} Dec{}".format(
                np.abs(hdu[0].header["CDELT1"]), np.abs(hdu[0].header["CDELT2"])
            )
        )

    # The offset is redundent if the binning center is taken to be the map center but frequently it is not
    x = np.linspace(
        -hdu[0].data.shape[1] / 2 * pixsize + hdu[0].header["CRVAL1"] / pixunits,
        hdu[0].data.shape[1] / 2 * pixsize + hdu[0].header["CRVAL1"] / pixunits,
        hdu[0].data.shape[1],
    )
    y = np.linspace(
        -hdu[0].data.shape[0] / 2 * pixsize + hdu[0].header["CRVAL2"] / pixunits,
        hdu[0].data.shape[0] / 2 * pixsize + hdu[0].header["CRVAL2"] / pixunits,
        hdu[0].data.shape[0],
    )

    X, Y = np.meshgrid(x, y)
    rad = np.hypot(X - x0, Y - y0)
    return wu.radial_bin(hdu[0].data, rad, np.append(rbins, np.inf))


def get_rbins(
    model: Model,
    rmax: float,
    struct_num: int,
    sig_params: list[int],
    default: tuple[int, ...],
    width: float = 20.0,
) -> tuple[int, ...]:
    """
    Function which returns a good set of rbins for a non-parametric fit given the significance of the underlying parametric model.

    Parameters
    ----------
    model : container.Model
        Parametric model to calculate rbins on.
    rmax : float
        Maximum radius of the rbins
    struct_num : int
        Structure within model to calculate rbins on
    sig_params: list[str]
        Parameters to consider for computing significance.
        Only first match will be used.
    default: tuple[int, ...]
        Default rbins to be returned if generation fails.
    width : float, default: 20.0
        Minimum bin width. The first three bins are this wide, the rest are log spaced
        out to `rmax` but no narrower.

    Returns
    -------
    rbins: tuple[int, ...]
        rbins for nonparametric fit
    """
    sig = 0
    for par in model.structures[struct_num].parameters:
        if par.name in sig_params:
            # A parameter that was never fit has err = 0
            sig = par.val / par.err if np.all(par.err != 0) else 0
            break
    if np.all(sig == 0):
        warnings.warn(
            "Warning: model does not contain any valid significance parameters {}. Returning default bins.".format(
                sig_params
            )
        )
        return default

    if sig < 10:
        warnings.warn(
            "Warning, significance {} too low to calculate bins. Returning default bins.".format(
                sig
            )
        )
        return default

    rbins = [0, width, 2 * width]
    rmin = 3 * width
    nrbins = int(np.floor(sig / 5)[0] - 3)

    if nrbins == 1:
        rbins = np.array(rbins)
        rbins = np.append(rbins, rmax)

        return tuple(rbins.ravel())

    logrange = np.logspace(np.log10(rmin), np.log10(rmax), nrbins)
    step = logrange[1] - logrange[0]

    while step < width:
        rbins.append(rmin)
        rmin += width
        nrbins -= 1
        logrange = np.logspace(np.log10(rmin), np.log10(rmax), nrbins)
        step = logrange[1] - logrange[0]
        if rmin > rmax or nrbins < 1:
            return tuple(rbins)
    rbins = np.array(rbins)
    rbins = np.append(rbins, logrange)

    return tuple(rbins)


def reset_rounds(model: Model, n_rounds: int) -> Model:
    """
    Copy of a model set up for a new fit of `n_rounds` rounds, starting from the first.
    Each parameter is fit in every round if it was fit in the last round of `model`.

    Parameters
    ----------
    model : Model
        The model to copy.
    n_rounds : int
        Number of rounds of the new fit.

    Returns
    -------
    model : Model
        The copy, it shares no parameters with `model`.
    """
    structures = deepcopy(model.structures)
    for struct in structures:
        for par in struct.parameters:
            par.fit = (par.fit[-1],) * n_rounds
    return Model(
        model.name,
        structures,
        model.xyz,
        model.dz,
        n_rounds,
        0,
        model.to_run,
        model.cov,
        model.chisq,
    )


def para_to_non_para(
    model,
    n_rounds: Optional[int],
    to_copy: list[str],
    rmax: float,
    struct_num: int,
    sig_params: list[int],
    default: tuple[int, ...],
    mm_cfg: dict,
    width: float = 20.0,
    rbins: Optional[Sequence[float]] = None,
) -> Model:
    """
    Function which approximately converts cluster profiles into a non-parametric form. Note this is
    only approximate and should be fit afterwords.

    Parameters
    ----------
    model : Model
        The parametric model to start from.
    n_rounds: Optional int | None
        Number of rounds to fit for output model. If none, copy from self
    to_copy : list[str]
        List of structures, by name, to copy.
    rmax : float
        Maximum radius of the rbins
    struct_num : int
        Structure within model to calculate rbins on
    sig_params: list[str]
        Parameters to consider for computing significance.
        Only first match will be used.
    default: tuple[int, ...]
        Default rbins to be returned if generation fails.
    mm_cfg: dict
        MetaModel config, parameter_map will be modified if need be.
    width : float, default: 20.0
        Minimum bin width, see `get_rbins`.
    rbins : Optional[Sequence[float]], default: None
        Bin edges to use instead of the ones from `get_rbins`. They are the nodes the
        pressure is fit at (see `powerlaw.broken_power`), except that an edge at 0 becomes
        a node halfway to the next edge.

    Returns
    -------
    Model : Model
        Model with a non-parametric representation of input model
    Raises
    ------
    ValueError
        If there are no models to copy
    """
    cur_model = deepcopy(
        model
    )  # Make a copy of model, we don't want to lose structures
    i = 0  # Make sure we keep at least one struct
    to_remove = []
    for structure in cur_model.structures:
        if structure.structure not in to_copy:
            to_remove.append(structure.name)

    if len(to_remove) == len(cur_model.structures):
        raise ValueError("Error: no model structures in {}".format(to_copy))
    for struct in to_remove:
        cur_model.remove_struct(struct)
    pressure = core.model3D(
        cur_model.xyz,
        tuple(cur_model.n_struct),
        tuple(cur_model.n_rbins),
        jnp.ravel(jnp.array(cur_model.pars)),
    )
    # Spherically average about the grid origin, where the non-parametric structure sits.
    x, y, z, *_ = transform_grid(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, cur_model.xyz)
    rad = np.asarray(jnp.broadcast_to(jnp.sqrt(x**2 + y**2 + z**2), pressure.shape))
    pixsize = np.abs(cur_model.xyz[1][0][1] - cur_model.xyz[1][0][0]).item()
    edges = np.arange(0, rad.max() + pixsize, pixsize)
    rs, _ = wu.radial_bin(rad, rad, edges)  # Mean radius in each bin, 0 if empty
    prof, _ = wu.radial_bin(pressure, rad, edges)
    rs, prof = rs[rs > 0], prof[rs > 0]

    if rbins is None:
        rbins = get_rbins(cur_model, rmax, struct_num, sig_params, default, width)
    # The bin edges are the nodes the pressure is fit at. log10(0) can't be a node, a bin from
    # the center gets its node halfway to its outer edge instead: inside the first node the
    # profile continues the power law beyond it, which overshoots a flattening core.
    rbins = np.sort(np.array(rbins, dtype=float))
    if rbins[0] <= 0 and len(rbins) > 1:
        rbins = np.append(rbins[1] / 2, rbins[1:])
    if np.any(rbins >= rad.max()):
        warnings.warn(
            f"Dropping rbins {rbins[rbins >= rad.max()]}, they are outside the grid"
        )
        rbins = rbins[rbins < rad.max()]
    if len(rbins) < 2:
        raise ValueError(
            f"Need at least two nodes above 0 inside the grid, got {rbins}"
        )
    logp = profile_to_broken_power(rs, prof, rbins)

    if n_rounds is None:
        n_rounds = model.n_rounds
    if not isinstance(n_rounds, int):
        raise ValueError("Non int n_rounds")

    def par(name: str, val: ArrayLike, fit: bool) -> Parameter:
        val = jnp.atleast_1d(jnp.array(val, dtype=float))
        prior = jnp.array((-np.inf, np.inf), dtype=float)
        return Parameter(name, (fit,) * n_rounds, val, jnp.zeros_like(val), prior)

    # TODO: miscentering, dx and dy are not fit
    parameters = [par("rbins", rbins, False), par("logp", logp, True)]
    parameters += [par(name, 0.0, False) for name in ("dx", "dy", "dz")]

    structure = Structure(
        "nonpara_power", "nonpara_power", parameters, n_rbins=len(rbins)
    )
    structures = list(model.structures)
    if "parameter_map" in mm_cfg:
        # The replaced structure's parameters no longer exist, untie them
        gone = f"{model.name}.{structures[struct_num].name}."
        pmap = [
            [p for p in pm if not p.startswith(gone)] for pm in mm_cfg["parameter_map"]
        ]
        mm_cfg["parameter_map"] = [pm for pm in pmap if len(pm) > 1]
    structures[struct_num] = structure

    return Model(
        name=model.name,
        structures=tuple(structures),
        xyz=model.xyz,
        dz=model.dz,
        n_rounds=n_rounds,
        cur_round=0,
        to_run=model.to_run,
    )

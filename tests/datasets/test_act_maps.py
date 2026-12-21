"""
Single ACT map datasets: the loader's array layout, WCS alignment and zero-mean option, and the
per-map offsets (the `offset` structure, its projection and the config hook that adds them).
"""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from mpi4py import MPI

from witch.cfg_loader import _add_offset_models, _offset_noise_kwargs
from witch.containers import MetaModel, Parameter, Structure
from witch.dataset import DataSetData
from witch.external.act_map import funcs as af
from witch.fitter import _fit_names
from witch.noise import NoiseCMBMap
from witch.objective import chisq_objective
from witch.utils import NullComm

NX, NY = 20, 16  # Deliberately not square, FITS data is indexed (y, x)
CRVAL = (44.6, 13.3)
OFFSETS = {"a": 3.0, "b": -2.0}
AMP = 5.0


def _wcs() -> WCS:
    """CAR WCS of the test maps: 30" pixels with the reference pixel at the centre."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---CAR", "DEC--CAR"]
    w.wcs.crval = CRVAL
    w.wcs.crpix = [NX / 2 + 0.5, NY / 2 + 0.5]
    w.wcs.cdelt = [-0.5 / 60, 0.5 / 60]
    w.wcs.cunit = ["deg", "deg"]
    return w


def _write(path: Path, name: str, dat: np.ndarray, ivar: np.ndarray) -> None:
    """Write a map and ivar pair named for the loader's default globs (`*_map.fits`, `*_ivar.fits`)."""
    hdr = _wcs().to_header()
    fits.PrimaryHDU(dat, header=hdr).writeto(path / f"{name}_map.fits")
    fits.PrimaryHDU(ivar, header=hdr).writeto(path / f"{name}_ivar.fits")


def _cfg(path: Path, offsets=True, n_rounds: int = 2) -> dict:
    """Config for a gaussian source fit to the maps in `path`, with `offsets` on the act maps."""
    gauss = {"dx": 20.0, "dy": -10.0, "sigma": 90.0, "amp": 1.0}
    return {
        "paths": {"maps": str(path)},
        "coords": {
            "r_map": "300.0",
            "dr": "15.0",
            "x0": str(np.deg2rad(CRVAL[0])),
            "y0": str(np.deg2rad(CRVAL[1])),
        },
        "n_rounds": n_rounds,
        "datasets": {
            "act": {"offsets": offsets},
            "m2": {},
        },
        "metamodel": {"models": ["model"]},
        "model": {
            "structures": {
                "src": {
                    "structure": "gaussian",
                    "parameters": {
                        k: {"value": v, "to_fit": k == "amp"} for k, v in gauss.items()
                    },
                }
            }
        },
    }


def _dataset(path: Path, cfg: dict) -> DataSetData:
    """Load the maps in `path` with the ACT loader into a map dataset fit by chi-squared."""
    mapset = af.load_maps("act", cfg, af.get_files("act", cfg), MPI.COMM_WORLD)
    return DataSetData("act", "map", chisq_objective, mapset, (), None, (), {})


@pytest.fixture
def maps(tmp_path: Path) -> Path:
    """Two maps with different weights, each holding a ramp so their means differ."""
    xx = np.arange(NX)[None, :] * np.ones((NY, 1))
    _write(tmp_path, "a", 1.0 + 0.1 * xx, 1.0 + (xx % 3))
    _write(tmp_path, "b", -0.5 - 0.05 * xx, 2.0 * np.ones((NY, NX)))
    return tmp_path


def test_layout_and_positions(tmp_path: Path) -> None:
    """The loaded arrays are transposed so axis 0 is x, and `imap.xy[i, j]` is the sky position of FITS pixel (x=i, y=j)."""
    # A map whose value encodes its FITS (y, x) index
    yy, xx = np.mgrid[:NY, :NX]
    dat = yy * 100.0 + xx
    ivar = 1.0 + (xx % 3)
    _write(tmp_path, "t", dat, ivar)
    cfg = _cfg(tmp_path, offsets=False)
    cfg["datasets"]["act"]["zero_mean"] = False
    imap = next(_dataset(tmp_path, cfg).datavec.iter_data())

    # Axis 0 is x, also for non-square maps
    assert imap.data.shape == (NX, NY)
    np.testing.assert_array_equal(np.asarray(imap.data), dat.T)
    np.testing.assert_array_equal(np.asarray(imap.ivar), ivar.T)

    # The positions, in radians, are astropy's for the same pixels
    ra, dec = (np.rad2deg(np.asarray(a)) for a in imap.xy)
    ix, iy = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    ra_ref, dec_ref = _wcs().wcs_pix2world(ix, iy, 0)
    np.testing.assert_allclose(ra, ra_ref, atol=1e-4)
    np.testing.assert_allclose(dec, dec_ref, atol=1e-4)


@pytest.mark.parametrize(
    "offsets, zero_mean, subtracted",
    [
        (False, None, True),
        (True, None, False),
        (True, True, True),
        (False, False, False),
    ],
)
def test_zero_mean(
    maps: Path, offsets: bool, zero_mean: bool | None, subtracted: bool
) -> None:
    """
    The loader removes each map's ivar weighted mean when `zero_mean` is set, and by default
    only when there are no offsets to fit it; otherwise the data is untouched.
    """
    cfg = _cfg(maps, offsets=offsets)
    if zero_mean is not None:
        cfg["datasets"]["act"]["zero_mean"] = zero_mean
    for imap in _dataset(maps, cfg).datavec.iter_data():
        raw = fits.getdata(maps / f"{imap.name}_map.fits")
        ivar = fits.getdata(maps / f"{imap.name}_ivar.fits")
        mean = np.sum(raw * ivar) / np.sum(ivar)
        expected = raw.T - mean if subtracted else raw.T
        np.testing.assert_allclose(np.asarray(imap.data), expected, atol=1e-12)


def _metamodel(path: Path, **kw) -> tuple[MetaModel, dict]:
    """Metamodel of the gaussian plus the offsets that `_add_offset_models` adds."""
    cfg = _cfg(path, **kw)
    dset = _dataset(path, cfg)
    _add_offset_models(cfg, (dset,), NullComm())
    return MetaModel.from_config(NullComm(), cfg, (dset,)), cfg


def _index(mm: MetaModel, name: str) -> int:
    """Index in `mm.parameters` of the gaussian amplitude or of the offset of map `name`."""
    if name == "amp":
        return list(mm.par_names).index("amp")
    model = next(i for i, m in enumerate(mm.models) if m.name == "act_offsets")
    (k,) = mm.models[model].offset_index(name)
    return mm.parameter_map[model][k]


def _set(mm: MetaModel, amp: float, offsets: dict[str, float]) -> MetaModel:
    """Copy of `mm` with the gaussian amplitude and the offsets set."""
    pars = np.array(mm.parameters)
    pars[_index(mm, "amp")] = amp
    for name, val in offsets.items():
        pars[_index(mm, name)] = val
    return deepcopy(mm).update(jnp.array(pars), mm.errs, mm.cov, mm.chisq)


def test_add_offset_models(maps: Path):
    """`offsets: True` adds one free offset structure per map, only to its dataset, starting at the map's mean."""
    mm, cfg = _metamodel(maps)

    # The model map is made explicit so the offsets only go to their dataset
    assert cfg["metamodel"]["models"] == ["model", "act_offsets"]
    assert cfg["metamodel"]["model_map"] == {
        "act": ["model", "act_offsets"],
        "m2": ["model"],
    }

    # Each offset starts at the ivar weighted mean of its (not mean subtracted) map
    structs = cfg["act_offsets"]["structures"]
    assert list(structs) == ["offset_a", "offset_b"]
    for imap in mm.datasets[0].datavec.iter_data():
        par = structs[f"offset_{imap.name}"]["parameters"]["offset"]
        mean = float(jnp.sum(imap.data * imap.ivar) / jnp.sum(imap.ivar))
        assert par["value"] == pytest.approx(mean)
        assert par["to_fit"] == [True, True]
        assert structs[f"offset_{imap.name}"]["maps"] == [imap.name]

    # The metamodel names them once in the output path
    assert mm.par_names == ("dx", "dy", "sigma", "amp", "offset", "offset")
    assert [s.name for s in mm.models[1].structures] == ["offset_a", "offset_b"]
    assert _fit_names(mm) == ["amp", "offset"]

    # Only offset structures take a list of maps
    par = Parameter("offset", (True,), jnp.zeros(1), jnp.zeros(1), jnp.zeros(2))
    assert Structure("o", "offset", [par], maps="a*").maps == ("a*",)
    assert Structure("o", "offset", [par]).maps is None
    gauss = [
        Parameter(n, (False,), jnp.zeros(1), jnp.zeros(1), jnp.zeros(2))
        for n in ("dx", "dy", "sigma", "amp")
    ]
    with pytest.raises(ValueError, match="only offset structures take maps"):
        Structure("g", "gaussian", gauss, maps=("a",))


def test_add_offset_models_options(maps: Path):
    """Per round `to_fit`, reuse of an existing offset model, and the cases that get no offsets."""
    # A list sets `to_fit` per round
    cfg = _cfg(maps, offsets=[False, True])
    dset = _dataset(maps, cfg)
    _add_offset_models(cfg, (dset,), NullComm())
    for struct in cfg["act_offsets"]["structures"].values():
        assert struct["parameters"]["offset"]["to_fit"] == [False, True]

    # An existing offset model (e.g. from a saved config) is reused as it is
    before = deepcopy(cfg)
    _add_offset_models(cfg, (dset,), NullComm())
    assert cfg == before

    # No offsets, nothing changes
    cfg = _cfg(maps, offsets=False)
    before = deepcopy(cfg)
    _add_offset_models(cfg, (_dataset(maps, cfg),), NullComm())
    assert cfg == before

    # A dataset with no maps on any rank gets no offsets
    cfg = _cfg(maps)
    _add_offset_models(cfg, (), NullComm())
    assert "act_offsets" not in cfg and "act_offsets" not in cfg["metamodel"]["models"]

    # A constant per TOD is a common mode, offsets are for maps only
    cfg = _cfg(maps)
    cfg["datasets"] = {"act": {"offsets": True}}
    tods = SimpleNamespace(name="act", mode="tod", datavec=None)
    with pytest.raises(ValueError, match="only for map datasets"):
        _add_offset_models(cfg, (tods,), NullComm())


def test_offset_projection_and_gradient(maps: Path):
    """Each offset adds a constant to every pixel of its own map, with a gradient of 1 there and 0 elsewhere."""
    mm, _ = _metamodel(maps)
    base = _set(mm, AMP, {"a": 0.0, "b": 0.0})
    off = _set(mm, AMP, OFFSETS)
    for i, imap in enumerate(mm.datasets[0].datavec.iter_data()):
        # Added to every pixel of its own map only, also far outside the model grid
        diff = off.model_proj(0, i) - base.model_proj(0, i)
        np.testing.assert_allclose(diff, OFFSETS[imap.name], rtol=1e-12)

        # The gradient with respect to each offset is 1 on its own map and 0 on the others
        grad = off.model_grad_proj(0, i)
        for name in OFFSETS:
            want = 1.0 if name == imap.name else 0.0
            np.testing.assert_array_equal(grad[_index(off, name)], want)

        # Central finite differences of the projection for every fitted parameter
        for k in np.flatnonzero(np.array(off.to_fit)):
            h = 1e-3
            up, dn = (
                _set(mm, AMP, OFFSETS).update(
                    off.parameters.at[k].add(s), off.errs, off.cov, off.chisq
                )
                for s in (h, -h)
            )
            fd = (up.model_proj(0, i) - dn.model_proj(0, i)) / (2 * h)
            np.testing.assert_allclose(grad[k], fd, atol=1e-8)

    # The grid model knows nothing about the offsets
    np.testing.assert_array_equal(off.model_grid(0), base.model_grid(0))


def test_offset_fit(maps: Path):
    """The model is linear in amp and the offsets, so one Newton step from the objective recovers them."""
    mm, _ = _metamodel(maps)
    truth = _set(mm, AMP, OFFSETS)
    for i, imap in enumerate(mm.datasets[0].datavec.iter_data()):
        imap.data = truth.model_proj(0, i)
    _, grad, curve = chisq_objective(mm, 0)
    fit = np.flatnonzero(np.array(mm.to_fit))
    step = np.linalg.solve(np.asarray(curve)[np.ix_(fit, fit)], np.asarray(grad)[fit])
    pars = np.array(mm.parameters)
    pars[fit] += step
    np.testing.assert_allclose(pars, np.asarray(truth.parameters), atol=1e-9)


def test_offsets_replace_noise_mean_prior():
    """With offsets the CMB noise model no longer marginalises the mean, unless told to."""
    on, off = {"offsets": True}, {"offsets": False}

    # mean_sigma defaults to 0 with offsets, an explicit one is kept, and nothing changes without
    assert _offset_noise_kwargs(on, NoiseCMBMap, {}) == {"mean_sigma": 0.0}
    kept = {"mean_sigma": 5.0, "dl": None}
    assert _offset_noise_kwargs(on, NoiseCMBMap, kept) == kept
    assert _offset_noise_kwargs(off, NoiseCMBMap, {}) == {}

    # Noise models without a mean prior are left alone
    assert _offset_noise_kwargs(on, af.maps.NoiseWhite, {}) == {}

    # Sims pass the same kwargs to `sample`
    ivar = jnp.ones((6, 5))
    (noise,) = NoiseCMBMap.sample(
        jax.random.key(0), (jnp.zeros((6, 5)),), (ivar,), 0.5 / 60, mean_sigma=0.0
    )
    assert noise.shape == (6, 5) and np.all(np.isfinite(noise))

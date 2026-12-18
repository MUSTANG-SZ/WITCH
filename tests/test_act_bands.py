"""ACT datasets with several bands: loading, per-band metadata, the covariance hook and a fit."""

from copy import copy, deepcopy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from astropy.io import fits
from astropy.wcs import WCS

pytest.importorskip("pixell")

from tests import covariance_synthetic as syn
from witch import fitter
from witch.cfg_loader import load_cfg
from witch.containers import MetaModel
from witch.dataset import BeamConvAndPrefac
from witch.external.act_map import bands as ab
from witch.external.act_map import funcs as af
from witch.objective import chisq_objective

NAMES = ("act_f090", "act_f150")
BEAMS = {
    "act_f090": {"fwhm1": "122", "amp1": 1.0, "fwhm2": "122", "amp2": 0.0},
    "act_f150": {"fwhm1": "84", "amp1": 0.9, "fwhm2": "150", "amp2": 0.1},
}
PREFACTORS = {"act_f090": "-2.0", "act_f150": "-2.0 * 0.6"}
TRUTH = {"dx": 20.0, "dy": -10.0, "sigma": 90.0, "amp": 500.0}
FUNCS = {
    "get_files": "amf.get_files",
    "load": "amf.load_maps",
    "get_info": "amf.get_info",
    "make_metadata": "amf.make_metadata",
    "preproc": "amf.preproc",
    "postproc": "amf.postproc",
    "postfit": "amf.postfit",
}


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Directory with the synthetic coadds and splits of every band."""
    path = tmp_path_factory.mktemp("bands")
    syn.write_inputs(path)
    return path


def _band(name: str) -> dict:
    """The full config of a band, as it has to be written out in a WITCH config."""
    _, array, freq, *_ = syn.BANDS[name]
    return {
        "map": f"{name}/coadd_map.fits",
        "ivar": f"{name}/coadd_ivar.fits",
        "beam": dict(BEAMS[name]),
        "prefactor": PREFACTORS[name],
        "array": array,
        "freq": freq,
    }


def _cfg(root: Path, out: Path, bands: tuple[str, ...] = NAMES, **dset) -> dict:
    """
    A config for a gaussian source in the given bands.

    Parameters
    ----------
    root : Path
        Directory with the maps.
    out : Path
        Directory for the outputs.
    bands : tuple[str, ...], default: NAMES
        Bands of the dataset `act`.
    **dset
        Settings added to the dataset.

    Returns
    -------
    cfg : dict
        The config.
    """
    act = {
        "cov_bundle": None,
        "covariance": {"width": syn.WIDTH, "apod_pix": 5},
        "bands": {name: _band(name) for name in bands},
        "noise": {
            "class": "wn.NoiseMapCov",
            "args": "[]",
            "kwargs": "{'path': cfg['datasets']['act']['cov_bundle'], 'bands': 'self.name'}",
        },
        "funcs": FUNCS,
    }
    return {
        "name": "test",
        "n_rounds": 1,
        "paths": {"maps": str(root), "outroot": str(out)},
        "coords": {
            "r_map": "900.0",
            "dr": "15.0",
            "x0": f"({syn.CENTRE[0]} * u.deg).to(u.radian).value",
            "y0": f"Angle('{syn.CENTRE[1]} degrees').to(u.radian).value",
        },
        "datasets": {"act": act | dset},
        "fitting": {"maxiter": 20, "chitol": 1e-5},
        "metamodel": {"models": ["model"]},
        "model": {
            "structures": {
                "src": {
                    "structure": "gaussian",
                    "parameters": {
                        k: {"value": v, "to_fit": True} for k, v in TRUTH.items()
                    },
                }
            }
        },
        "imports": {
            "astropy.units": "u",
            "astropy.coordinates": ["Angle"],
            "witch.noise": "wn",
            "witch.external.act_map.funcs": "amf",
        },
    }


def _with_pars(metamodel: MetaModel, pars: np.ndarray) -> MetaModel:
    """A copy of the metamodel with its parameters replaced (`update` works in place)."""
    mm = copy(metamodel)
    return mm.update(jnp.asarray(pars), mm.errs, mm.cov, mm.chisq)


def test_bands_are_cut_to_the_covariance_tile(root: Path, tmp_path: Path) -> None:
    """One group in the config's band order, on the bundle's tile, at the right sky positions."""
    cfg = _cfg(root, tmp_path, NAMES[::-1], zero_mean=False)
    (dataset,), *_ = load_cfg(cfg)
    (group,) = dataset.datavec
    assert [m.name for m in group] == list(NAMES[::-1])
    with np.load(cfg["datasets"]["act"]["cov_bundle"]) as bundle:
        assert tuple(bundle["shape"]) == group[0].data.shape[::-1]
    for imap in group:
        ra, dec = (np.rad2deg(np.asarray(a)) for a in imap.xy)
        for key, values in (("map", imap.data), ("ivar", imap.ivar)):
            full, header = fits.getdata(
                root / imap.name / f"coadd_{key}.fits", header=True
            )
            x, y = WCS(header).all_world2pix(ra, dec, 0)
            ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
            np.testing.assert_allclose(x, ix, atol=1e-6)
            np.testing.assert_allclose(y, iy, atol=1e-6)
            np.testing.assert_array_equal(np.asarray(values), full[iy, ix])


def test_matches_separate_single_maps(root: Path, tmp_path: Path) -> None:
    """
    Each band's model and gradient equal those of the single map loader with that band's beam and
    prefactor, and without cross-band covariance the objective is the sum of the single map ones.
    """
    cfg = _cfg(root, tmp_path / "out")
    load_cfg(cfg)
    with np.load(cfg["datasets"]["act"]["cov_bundle"]) as f:
        bundle = dict(f)
    for key in ("cov", "signal_cov", "noise_cov"):
        bundle[key] = bundle[key] * np.eye(2)[:, :, None, None]
    path = tmp_path / "diagonal.npz"
    np.savez(path, **bundle)
    cfg = _cfg(root, tmp_path / "out", cov_bundle=str(path), covariance=None)
    *_, joint = load_cfg(cfg)

    total = [0.0, 0.0, 0.0]
    for i, name in enumerate(NAMES):
        imap = joint.datasets[0].datavec[0][i]
        cut = tmp_path / name
        cut.mkdir()
        header = imap.wcs.to_header()
        for key in ("data", "ivar"):
            tag = {"data": "map", "ivar": "ivar"}[key]
            values = np.asarray(getattr(imap, key)).T
            fits.writeto(cut / f"{name}_{tag}.fits", values, header)
        single_cfg = _cfg(cut, tmp_path / "out")
        noise = single_cfg["datasets"]["act"]["noise"] | {
            "kwargs": f"{{'path': '{path}', 'bands': ['{name}']}}"
        }
        single_cfg["datasets"]["act"] = {
            "beam": BEAMS[name],
            "prefactor": PREFACTORS[name],
            "noise": noise,
            "funcs": FUNCS,
        }
        *_, single = load_cfg(single_cfg)
        np.testing.assert_array_equal(joint.model_proj(0, i), single.model_proj(0, 0))
        np.testing.assert_array_equal(
            joint.model_grad_proj(0, i), single.model_grad_proj(0, 0)
        )
        np.testing.assert_array_equal(
            joint.model_grid(0, name), np.asarray(single.model_grid(0))
        )
        total = [t + np.asarray(v) for t, v in zip(total, chisq_objective(single, 0))]
    for got, want in zip(chisq_objective(joint, 0), total):
        np.testing.assert_allclose(got, want, rtol=1e-9)
    with pytest.raises(ValueError, match="different metadata"):
        joint.model_grid(0)


def test_objective_gradient(root: Path, tmp_path: Path) -> None:
    """With cross-band covariance and different beams, grad = -1/2 dchi2/dp by finite differences."""
    *_, mm = load_cfg(_cfg(root, tmp_path))
    start = np.asarray(mm.parameters) * np.array([1.1, 0.9, 1.05, 0.95])

    def chi2(pars: np.ndarray) -> float:
        return float(chisq_objective(_with_pars(mm, pars), 0, True, False, False)[0])

    _, grad, _ = chisq_objective(_with_pars(mm, start), 0)
    for k, h in enumerate((1e-2, 1e-2, 1e-2, 1e-1)):
        step = np.eye(len(start))[k] * h
        numeric = (chi2(start + step) - chi2(start - step)) / (2 * h)
        np.testing.assert_allclose(float(grad[k]), -numeric / 2, rtol=1e-5)


def test_fit_recovers_source(root: Path, tmp_path: Path) -> None:
    """A fit to a bright simulated source recovers it and writes one set of maps per band."""
    cfg = _cfg(root, tmp_path, offsets=True) | {"sim": True, "fit": True}
    datasets, outdir, _, mm = load_cfg(cfg)
    truth = np.asarray(mm.parameters)[:4]
    start = np.asarray(mm.parameters) * np.array([1.2, 0.8, 1.1, 0.9, 1.0, 1.0])
    fitted = fitter.fit_loop(_with_pars(mm, start), cfg, fitter.comm)
    # One offset per band besides the source
    assert len(fitted.parameters) == 6
    np.testing.assert_allclose(fitted.parameters[2:4], truth[2:], rtol=0.02)
    np.testing.assert_allclose(fitted.parameters[:2], truth[:2], atol=2.0)
    fitter._postfit(datasets, fitted, cfg, outdir)
    for i, name in enumerate(NAMES):
        model = fits.getdata(Path(outdir) / "act" / f"{name}_truth.fits")
        np.testing.assert_allclose(model.T, fitted.model_proj(0, i), rtol=1e-12)
        assert (Path(outdir) / "act" / f"{name}_residual.fits").exists()


def test_bundle_is_made_once(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """A null `cov_bundle` makes a bundle and tile plot, reused until the settings change."""
    cfg = _cfg(root, tmp_path)
    _, outdir, *_ = load_cfg(cfg)
    path = Path(cfg["datasets"]["act"]["cov_bundle"])
    assert path.parent == tmp_path / "test" / "covariance"
    assert path.with_suffix(".png").exists()
    assert not list(path.parent.glob("*.part"))
    made = path.stat().st_mtime_ns
    saved = yaml.safe_load((Path(outdir) / "config.yaml").read_text())

    again = _cfg(root, tmp_path)
    load_cfg(again)
    assert again["datasets"]["act"]["cov_bundle"] == str(path)
    assert path.stat().st_mtime_ns == made

    changed = _cfg(root, tmp_path)
    changed["datasets"]["act"]["covariance"]["exclude"] = "E"
    load_cfg(changed)
    assert changed["datasets"]["act"]["cov_bundle"] != str(path)

    # The saved config names the bundle, and there is a warning if its settings were edited
    assert saved["datasets"]["act"]["cov_bundle"] == str(path)
    capsys.readouterr()
    load_cfg(deepcopy(saved))
    assert "WARNING" not in capsys.readouterr().out
    saved["datasets"]["act"]["covariance"]["apod_pix"] = 4
    load_cfg(saved)
    assert "WARNING: can't confirm" in capsys.readouterr().out
    assert path.stat().st_mtime_ns == made


def test_null_band_is_dropped(root: Path, tmp_path: Path) -> None:
    """A band set to null is left out, so a config can drop a band of its base."""
    cfg = _cfg(root, tmp_path)
    cfg["datasets"]["act"]["bands"]["act_f150"] = None
    (files,) = af.get_files("act", cfg)
    assert [b.name for b in files.bands] == ["act_f090"]
    assert list(cfg["datasets"]["act"]["bands"]) == ["act_f090"]


def test_joint_map_uses_one_band(root: Path, tmp_path: Path) -> None:
    """Only the band named by `joint_map.band` goes to the joint mapper, and it has to be named."""
    pytest.importorskip("minkasi.needlet.joint")
    from witch.external.joint.funcs import act_pairs

    cfg = _cfg(root, tmp_path, zero_mean=False)
    cfg["joint_map"] = {"method": "needlet", "datasets": ["act"]}
    with pytest.raises(ValueError, match="joint_map.band"):
        af.get_files("act", deepcopy(cfg))
    cfg["joint_map"]["band"] = "act_f150"
    datasets, _, _, mm = load_cfg(cfg)
    bands = {"act": ab.joint_map_band("act", cfg)}
    ((data, ivar),) = act_pairs(datasets, mm, fitter.comm, "signal", bands)
    imap = datasets[0].datavec[0][1]
    assert imap.name == "act_f150"
    np.testing.assert_array_equal(data, np.asarray(imap.data).T)
    np.testing.assert_array_equal(ivar, np.asarray(imap.ivar).T)
    ((resid, _),) = act_pairs(datasets, mm, fitter.comm, "residual", bands)
    np.testing.assert_allclose(data - resid, mm.model_proj(0, 1).T, atol=1e-9)

    # A dataset with one band needs no name, nor does one without bands
    single = {"joint_map": {}, "datasets": {"a": {"bands": {"x": {}}}, "b": {}}}
    assert ab.joint_map_band("a", single) == "x"
    assert ab.joint_map_band("b", single) is None


@pytest.mark.parametrize(
    ("dset", "band", "match"),
    [
        ({}, {"beam": None}, r"act_f150 is missing \['beam'\]"),
        ({}, {"split": []}, r"act_f150 has unknown settings \['split'\]"),
        ({"prefactor": "1.0"}, {}, r"\['prefactor'\] can't be combined"),
        ({"bands": {}}, {}, "no band"),
    ],
)
def test_band_config_errors(dset: dict, band: dict, match: str) -> None:
    """Nothing is inherited: each band has to spell out its own settings."""
    last = {k: v for k, v in (_band("act_f150") | band).items() if v is not None}
    cfg = {"bands": {"act_f090": _band("act_f090"), "act_f150": last}} | dset
    with pytest.raises(ValueError, match=match):
        ab.check_bands("act", cfg)


def test_metadata_maps_survive_jit() -> None:
    """The maps a metadata applies to are kept through flattening, which `jax.jit` does."""
    md = BeamConvAndPrefac(jnp.ones((2, 2)), jnp.array(1.0), maps=("a*",))
    back = jax.tree_util.tree_map(lambda x: x, md)
    assert back.maps == ("a*",)
    assert back.check_map("a1") and not back.check_map("b")
    assert BeamConvAndPrefac(md.beam, md.prefactor).check_map("")

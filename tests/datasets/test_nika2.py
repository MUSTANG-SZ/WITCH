"""
NIKA2 datasets: finding the TOD files, loading them from the calibrated XDR files, and the
prefactor and beam made from the configured multi-gaussian beam.
"""

import os
from copy import deepcopy
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from jitkasi.group import Group
from jitkasi.tod import TOD, TODVec
from mpi4py import MPI

from witch.dataset import BeamConvAndPrefac
from witch.external.nika2 import funcs as nf
from witch.external.nika2.io import _unwrap_deg, read_xdr
from witch.utils import rad_to_arcsec

XDR = "/mnt/welch/NIKA2/id34/stru_scan20201029s119_2mm_tot.xdr"


def test_unwrap_deg():
    """RA stored as negative wrapped degrees is moved to [0, 360), and a field across RA = 0 stays together."""
    # As in the id34 xdr files
    ra = np.array([-223.2, -223.0, -222.9])
    np.testing.assert_allclose(_unwrap_deg(ra), ra + 360)

    # Across 0 the values aren't split by 360 degrees
    ra = np.array([359.9, 0.05, 0.1])
    assert np.ptp(_unwrap_deg(ra)) < 1.0


@pytest.mark.skipif(not os.path.exists(XDR), reason="id34 NIKA2 data not available")
def test_read_xdr():
    """The id34 scan loads as finite calibrated TODs in Jy/beam with pointing on the field."""
    dat = read_xdr(XDR)
    assert dat is not None

    # Finite calibrated data with pointing of the same shape
    ndet, nsamp = dat["dat_calib"].shape
    assert ndet > 100 and nsamp > 1000
    assert np.all(np.isfinite(dat["dat_calib"]))
    assert dat["dx"].shape == dat["dat_calib"].shape
    assert dat["dy"].shape == dat["dat_calib"].shape

    # The id34 field is at RA ~137 deg, Dec ~0.17 deg
    assert np.rad2deg(np.median(dat["dx"])) == pytest.approx(136.9, abs=0.2)
    assert np.rad2deg(np.median(dat["dy"])) == pytest.approx(0.17, abs=0.2)

    # Calibration metadata
    assert dat["calinfo"]["units"] == "Jy/beam"
    assert dat["calinfo"]["band"] == "2mm"
    assert dat["dt"] > 0


def _touch(root: Path, *names: str) -> None:
    """Create empty files with the given names in `root`."""
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        (root / name).write_text("")


def test_get_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    The 2 mm XDR files are found under the TOD path, relative to WITCH_DATROOT unless absolute,
    in a subdirectory named after the dataset if there is one, sorted, without the cut ones and
    at most `ntods` of them.
    """
    monkeypatch.setenv("WITCH_DATROOT", str(tmp_path))
    scans = [f"stru_scan20201029s{n}_2mm_tot.xdr" for n in (121, 119, 120)]
    _touch(tmp_path / "id34", *scans, "stru_scan20201029s119_1mm_tot.xdr", "notes.txt")
    cfg = {
        "paths": {"tods": "id34"},
        "datasets": {"nika2": {}},
    }

    # By default the 2 mm scans, sorted, relative to WITCH_DATROOT
    files = nf.get_files("nika2", cfg)
    assert [Path(f).name for f in files] == sorted(scans)
    assert all(Path(f).parent == tmp_path / "id34" for f in files)

    # Cut scans are left out and ntods keeps the first ones
    cfg["paths"]["cut"] = [scans[1]]
    cfg["datasets"]["nika2"]["ntods"] = 1
    assert [Path(f).name for f in nf.get_files("nika2", cfg)] == [scans[2]]

    # paths.data takes precedence over paths.tods, and its subdirectory named after the
    # dataset is searched instead, with the dataset's own glob
    _touch(tmp_path / "other" / "nika2", "stru_scan20201030s7_1mm_tot.xdr", scans[0])
    cfg = {
        "paths": {"tods": "id34", "data": str(tmp_path / "other")},
        "datasets": {"nika2": {"glob": "stru_scan*_1mm_tot.xdr"}},
    }
    (found,) = nf.get_files("nika2", cfg)
    assert found == str(
        tmp_path / "other" / "nika2" / "stru_scan20201030s7_1mm_tot.xdr"
    )


def _xdr_dat(ndet: int, nsamp: int) -> dict:
    """What `read_xdr` returns for a TOD: data and pointing in radians."""
    rng = np.random.default_rng(0)
    ra = np.deg2rad(136.9) + np.linspace(0, 1e-3, nsamp)[None, :] + np.zeros((ndet, 1))
    return {
        "dat_calib": rng.standard_normal((ndet, nsamp)),
        "dx": ra,
        "dy": np.full((ndet, nsamp), np.deg2rad(0.17)),
        "dt": 0.05,
    }


def test_load_tods(monkeypatch: pytest.MonkeyPatch):
    """
    XDR files load as one TOD per group, cut to a good FFT length; files with no good detectors
    are skipped and other file types are refused.
    """
    # TODs are cut to n samples with n - 1 a product of primes up to 11 (the noise model's DCT is
    # an FFT of length 2 (n - 1)): 1001 samples stay as they are (1000 = 2^3 5^3), 1003 are cut
    # to 1001 (1002 = 2 3 167 and 1001 = 7 11 13 aren't good)
    files = {"a.xdr": _xdr_dat(4, 1001), "b.xdr": _xdr_dat(4, 1003), "bad.xdr": None}
    # A copy each time, as the loader cuts the arrays in the dict in place
    monkeypatch.setattr(
        nf, "read_xdr", lambda fname, max_nan_frac: deepcopy(files[fname])
    )
    cfg = {"datasets": {"nika2": {}}}

    # The file with no good detectors is skipped, the others are cut to 1001 samples
    todvec = nf.load_tods("nika2", cfg, ["a.xdr", "bad.xdr", "b.xdr"], MPI.COMM_WORLD)
    tods = list(todvec.iter_data())
    assert len(tods) == 2
    for tod, fname in zip(tods, ["a.xdr", "b.xdr"], strict=True):
        assert tod.data.shape == (4, 1001)
        np.testing.assert_array_equal(tod.data, files[fname]["dat_calib"][:, :1001])
        np.testing.assert_array_equal(tod.x, files[fname]["dx"][:, :1001])

    # With `downsample` the TODs are downsampled by 10 before the cut: 1001 -> 100 samples, and
    # 99 = 3^2 11 is good
    cfg_down = {"datasets": {"nika2": {"downsample": True}}}
    (tod,) = nf.load_tods("nika2", cfg_down, ["a.xdr"], MPI.COMM_WORLD).iter_data()
    assert tod.data.shape == (4, 100)

    # Raw IMBFITS files and unknown files are refused
    with pytest.raises(NotImplementedError, match="IMBFITS"):
        nf.load_tods("nika2", cfg, ["scan-imb.fits"], MPI.COMM_WORLD)
    with pytest.raises(ValueError, match="Unrecognized"):
        nf.load_tods("nika2", cfg, ["scan.fits"], MPI.COMM_WORLD)


def _todvec() -> TODVec:
    """One small TOD on the id34 field."""
    ndet, nsamp = 4, 200
    t = np.linspace(0, 2 * np.pi, nsamp)[None, :]
    x = np.deg2rad(136.9) + 60 * np.sin(t) / rad_to_arcsec + np.zeros((ndet, 1))
    y = np.deg2rad(0.17) + 60 * np.cos(t) / rad_to_arcsec + np.zeros((ndet, 1))
    tod = TOD(jnp.zeros((ndet, nsamp)), jnp.asarray(x), jnp.asarray(y))
    return TODVec([Group([tod])], MPI.COMM_WORLD)


def test_beam_prefactor_and_metadata():
    """
    The prefactor can use the configured beam's peak normalised solid angle and the colour
    correction, and the metadata convolves with that beam, cut to the grid, times the prefactor.
    """
    # Main beam and error beam: FWHM 11" and 30", the error beam at 5% of the peak
    fwhms, amps = np.array([11.0, 30.0]), np.array([1.0, 0.05])
    cfg = {
        "coords": {
            "r_map": "20.0",
            "dr": "2.0",
        },
        "datasets": {
            "nika2": {
                "beam": {
                    "fwhms": "[11.0, 30.0]",
                    "amps": "[1.0, 0.05]",
                },
                "colour_corr": 0.97,
                "prefactor": "beam_omega * colour_corr",
                "point_sources": ["ps"],
                "minkasi_noise": {
                    "class": "minkasi.mapmaking.noise.NoiseSmoothedSVD",
                    "args": "[]",
                    "kwargs": "{'fwhm': 10}",
                },
            }
        },
    }

    # A gaussian with a peak of 1 has a solid angle of 2 pi sigma^2 = pi FWHM^2 / (4 ln 2), the
    # beam's is the sum over its gaussians divided by their summed peak
    omega = np.sum(amps * np.pi * fwhms**2 / (4 * np.log(2))) / np.sum(amps)
    info = nf.get_info("nika2", cfg, _todvec())
    assert info["beam_omega"] == pytest.approx(omega)
    assert info["prefactor"] == pytest.approx(omega * 0.97)

    # Without a colour correction it is 1
    del cfg["datasets"]["nika2"]["colour_corr"]
    assert nf.get_info("nika2", cfg, _todvec())["prefactor"] == pytest.approx(omega)

    # One beam convolution with the prefactor, leaving out the point sources
    (metadata,) = nf.make_metadata("nika2", cfg, info)
    assert isinstance(metadata, BeamConvAndPrefac)
    assert float(metadata.prefactor) == info["prefactor"]
    assert tuple(metadata.exclude) == ("ps",)

    # The beam, 1.5 x 30" = 45" in radius, is cut to the 40" grid, and sums to 1
    assert metadata.beam.shape == (20, 20)
    assert float(jnp.sum(metadata.beam)) == pytest.approx(1.0)

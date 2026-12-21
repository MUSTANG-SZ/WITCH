"""NIKA2 TOD loading from the calibrated XDR files."""

import os

import numpy as np
import pytest

from witch.external.nika2.io import _unwrap_deg, read_xdr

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

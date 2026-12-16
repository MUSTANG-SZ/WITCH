"""
Instrument passbands and the uK_CMB to Jy/sr conversion they imply.

The passbands of the ACT DR6 arrays (pa4-pa6) and the Planck NPIPE channels are stored in
`witch/data/passbands` as `freq_<array>_f<freq>.npy` (GHz) and `passband_<array>_f<freq>.npy`
(transmission), with the frequency zero padded to three digits (e.g. `pa5_f098`).
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy import constants as const
from astropy import units as u

PASSBAND_DIR = Path(__file__).resolve().parents[1] / "data" / "passbands"
T_CMB = 2.725 * u.K


def freq_str(freq: float | str) -> str:
    """
    Frequency label used in the passband file names.

    Parameters
    ----------
    freq : float | str
        Band frequency in GHz, e.g. 98 or "150".

    Returns
    -------
    label : str
        The integer frequency zero padded to three digits, e.g. "098".
    """
    return f"{int(float(freq)):03d}"


@lru_cache(maxsize=32)
def load_passband(array: str, freq: float | str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a stored passband.

    Parameters
    ----------
    array : str
        Array or instrument label, e.g. "pa5" or "npipe".
    freq : float | str
        Band frequency in GHz as used in the file names, e.g. 98 for pa5 f090.

    Returns
    -------
    freq_ghz : np.ndarray
        Frequencies in GHz.
    transmission : np.ndarray
        Transmission at `freq_ghz`.

    Raises
    ------
    FileNotFoundError
        If there is no passband for this array and frequency.
    """
    tag = f"{array}_f{freq_str(freq)}"
    fnames = [PASSBAND_DIR / f"{kind}_{tag}.npy" for kind in ("freq", "passband")]
    missing = [str(f) for f in fnames if not f.exists()]
    if missing:
        raise FileNotFoundError(f"No passband for {tag}, missing {missing}")
    return tuple(np.load(f) for f in fnames)


def flux_factor(array: str, freq: float | str) -> float:
    r"""
    Passband averaged conversion from uK_CMB to Jy/sr.
    This is $\int \tau(\nu) \partial B_\nu / \partial T \, d\nu / \int \tau(\nu) d\nu$ at
    $T_{CMB} = 2.725$ K, with $\tau$ the passband.

    Parameters
    ----------
    array : str
        Array or instrument label, e.g. "pa5" or "npipe".
    freq : float | str
        Band frequency in GHz as used in the passband file names.

    Returns
    -------
    flux_factor : float
        Jy/sr per uK_CMB.
    """
    freq_ghz, transmission = load_passband(array, freq)
    nu = freq_ghz * u.GHz
    x = (const.h * nu.to(1 / u.s)) / (const.k_B * T_CMB)
    dbdt = (
        2
        * const.k_B**3
        * T_CMB**2
        * x**4
        * np.exp(x)
        / ((const.c * const.h) ** 2 * (np.exp(x) - 1) ** 2)
    ).to(u.Jy / u.K) / u.sr
    num = np.trapezoid(y=transmission * dbdt, x=nu)
    norm = np.trapezoid(y=transmission, x=freq_ghz) * u.GHz
    return float((num / norm).to(u.Jy / u.uK / u.sr).value)

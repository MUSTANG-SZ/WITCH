# A399-401: reproducing Hincks et al. 2022

These configs fit the four models of [Hincks et al. 2022](https://arxiv.org/abs/2107.04611) to their ACT+Planck
Compton-y map of Abell 399 and Abell 401. They use the paper's covariance choices and, after reweighting, its priors.
They are a test of the measured-covariance noise model (`NoiseMapCov`, see "ACT maps with a measured covariance" in
`docs/getting_started.md`) against a published result.

| Config                    | Model in the paper              |
|---------------------------|---------------------------------|
| `A399-401.yaml`           | Ellip-β, no bridge (the base of the others) |
| `A399-401_mesa.yaml`      | Ellip-β+mesa, the paper's best model |
| `A399-401_circ_mesa.yaml` | Circ-β+mesa                     |
| `A399-401_3ellip.yaml`    | 3×Ellip-β                       |

## Data

Download the y-map `act_planck_sr_br_1.0_s19_y_map.fits` from
[LAMBDA](https://lambda.gsfc.nasa.gov/product/act/actadv_sr_br_1_info.html)
([direct link](https://lambda.gsfc.nasa.gov/data/suborbital/ACT/ACT_adv/release/act_planck_sr_br_1.0_s19_y_map.fits)).
Put it in a directory as `y_map.fits` (a copy or a link).

The map comes without an inverse variance map, but the ACT loader needs one. `NoiseMapCov` doesn't use it, so write a
map of ones on the same pixels next to it:

```python
import numpy as np
from astropy.io import fits

data, header = fits.getdata("y_map.fits", header=True)
fits.writeto("ones.fits", np.ones_like(data), header)
```

**Set `paths.maps` in `A399-401.yaml` to that directory.** The other three configs inherit it. Outputs go to
`$WITCH_OUTROOT/A399-401` (your home directory if `WITCH_OUTROOT` is not set).

## Running

Install with the ACT extra (`pip install ".[act]"`, for `pixell`). The MCMC was run on an NVIDIA GPU: add the `gpu`
extra and set `JAX_PLATFORMS=cuda` (see Installation in `docs/getting_started.md`).

1. Fit and sample each model. Every run does the LM fit and then 4 MH chains of 40000 steps:

    ```
    for c in "" _mesa _circ_mesa _3ellip; do witcher configs/A399-401/A399-401$c.yaml; done
    ```

    The first run makes the covariance bundle in `$WITCH_OUTROOT/A399-401/covariance`, and the others reuse it.
    The plot of the tiles saved next to the bundle should show the 7 background tiles the paper used, without
    the E tile, which has dust in it.

2. Get the bridge significance W. `scripts/analysis/compare_bridge.py` fits each bridge model and the same model without its
   bridge. The bridge models have several local minima, so their fits start from several values:

    ```
    python scripts/analysis/compare_bridge.py configs/A399-401/A399-401_mesa.yaml --start l0=540,740,900 --start w0=480,650,780 --out w/ellip_mesa.json
    python scripts/analysis/compare_bridge.py configs/A399-401/A399-401_circ_mesa.yaml --start l0=420,720,1000 --start w0=420,840 --out w/circ_mesa.json
    python scripts/analysis/compare_bridge.py configs/A399-401/A399-401_3ellip.yaml --start r_1_b=500,960 --start r_2_b=400,768 --out w/3ellip.json
    ```

3. Compare with Table 2 of the paper:

    ```
    python scripts/analysis/check_hincks_fit.py $WITCH_OUTROOT/A399-401/acty --w w --fig pulls.png
    ```

    This converts the samples to the paper's parameters and weights them to its priors. These are flat in the peak y,
    r_c and the axis ratio R, with 0.4 < R < 1, −90° < θ < 0 and the mesa shorter than the distance between the
    clusters. It then prints each parameter against the paper's, with R-hat, ESS, χ²/dof and W.

On an RTX A6000, each LM fit takes about a minute, and the MCMC takes 4 to 90 minutes per model (below).

## What to expect

Three of the models converge (R-hat ≤ 1.015, ESS ≥ 336) and reproduce Table 2: all 48 of their parameters lie within
0.7σ of the paper's. The error bars are 0.74 to 1.35 times the paper's, with a median of 0.96. Much of that spread
comes from the paper rounding its errors to one digit.

| Model        | max R-hat | min ESS | largest pull vs Table 2 | MCMC time |
|--------------|-----------|---------|-------------------------|-----------|
| Ellip-β      | 1.004     | 698     | 0.4σ                    | 57 min    |
| Circ-β+mesa  | 1.005     | 744     | 0.7σ                    | 4 min     |
| Ellip-β+mesa | 1.015     | 336     | 0.6σ                    | 59 min    |
| 3×Ellip-β    | 1.70      | 9       | 3.2σ                    | 88 min    |

|                              | Hincks+2022 | WITCH |
|------------------------------|-------------|-------|
| W, Ellip-β+mesa vs no bridge | 43.4        | 47.0  |
| W, 3×Ellip-β vs no bridge    | 33.2        | 35.9  |
| χ²/dof                       | 1.01        | 1.000 |

Things that will look wrong but are expected:

- **3×Ellip-β does not converge.** This is a property of the model, not of your setup. The bridge's beta model
  slides along the line between the clusters while A399's β rises from about 1 to 3 to make room for it. That
  direction of the likelihood is flat: χ² along the chains stays within what 19 parameters allow. Converging it
  would take 1.5 to 2 million MH steps per chain. Its best fit and W come from the LM fits, which do agree with the
  paper.
- **W is about 8% higher than the paper's for both models.** The paper leaves some choices unstated, and they move W.
  The largest is how the tile means enter the smoothing of the covariance: it moves W of the mesa between 41.4
  and 49.1, either side of the paper's 43.4.
- **The paper's positions are one pixel (0.5′) off** in RA and Dec, as if pixels counted from 0 had been converted
  to the sky as if counted from 1. `check_hincks_fit.py` takes that out before comparing.
- The paper also fits a plane to the background. Here the background is a constant, which the noise model
  marginalises. A plane moved W by 0.6 when tested.

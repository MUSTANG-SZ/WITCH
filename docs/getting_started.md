# Getting Started

This is not a comprehensive guide to all of the capabilities of `WITCH`
but hopefully it should be enough to get a basic setup working.
Useful things that will not be covered in this guide are:

* How to add new datasets to `WITCH`
* Every single configuration file option
* Joint fitting
* Tuning the MCMC samplers
* Adding new substructures
* How to build your model
* How each dataset works

those topics and more will be covered in other guides down the line.

## Installation

Installing `WITCH` is very easy, simply clone the repository and
run `pip install .` from the root of the repository.
A [pypi](https://pypi.org/) release is on the todo list so this will get
even easier down the line.

Some datasets and features need optional extras, installed with e.g. `pip install ".[act]"`:

* `act`: `pixell`, for ACT maps and their measured covariance (`witch.covariance`).
* `gpu`: JAX with CUDA, to run on an NVIDIA GPU. Run `witcher` with `JAX_PLATFORMS=cuda` to make sure the GPU is used.
  Setting `MPI4JAX_USE_CUDA_MPI=0` silences `mpi4jax`'s warning if your MPI is not CUDA aware.
* `camb`: CAMB, to make CMB spectra for `NoiseCMBMap`.
* `minkasi`: `minkasi`, for MUSTANG-2 TODs.

## Environment Setup

!!! warning

    There is some backwards compatibility for older file organization schemes
    in parts of `WITCH`, they wil not be covered here and are not reccomended
    going forward.

Technically you can organize your files however you like and provide `WITCH`
with absolute paths, but it is quite convenient to use the expected environment
variables to do this instead. This is because it facilitates sharing configuration
files across multiple users and compute resources far easier.

First you need to decide two things: where your input data will live and where the outputs will be placed.
It is often useful to place the input data in a directory that is readable by your collaborators and, if possible,
backed up (ie: not scratch), you can always regenerate outputs but requiring the input data is potentially non-trivial.

Once you decide these two things set the relevant environment variables like so:

```
export WITCH_DATROOT=WHERE_YOU_WANT_INPUTS
export WITCH_OUTROOT=WHERE_YOU_WANT_OUTPUTS
```

you most likely will want to place those lines in you `.bashrc` or equivalent (or in your job scripts on a cluster).

Next you will want to place your input files in the correct place in `$WITCH_DATROOT`,
technically the exact search path within is up to the dataset implementation but the recommended default is that
the files for a given dataset live in: `$WITCH_DATROOT/DATA_ROOT/DATASET/`, where `DATA_ROOT` is a path specified
in the configuration file by the `data` field in the `paths` section (example later on) and `DATASET` is the name of
the dataset you are working with. The data files can be placed in that directory, with the structure within the directory
being dictated by the specific dataset.

`WITCH` will handle building a path within your output directory for you and will print it out for convenience as needed,
but you can customize some specifics by setting this `outroot` and `subdir` fields in the `paths` section of the configuration file.
With those set you outputs will be found in a path along the lines of `$WITCH_OUTROOT/OUTROOT/NAME/MODEL_NAME/SUBDIR`, where
`NAME` and `MODEL_NAME` are specified elsewhere in the configuration file and will be discussed in the next section.

## Building a Basic Configuration File

!!! info

    A full reference to the configuration file is under construction,
    here we just discuss what is needed for a simple setup.

A key feature of the `WITCH` configuration file is that any configuration file may reference a `base`
configuration. Any fields populated in the `base` configuration will be known when loading the actual configuration
file and any fields included in both will be overwriten by the actual configuration.
This can be done any number of times, so the `base` configuration can reference its own `base` configuration if you wish.

This is useful for placing portions of the configuration that are largely static in a file that doesn't need to be changed
and then referencing it in downstream files that modify various things for testing
(ie: configurations for different modeling assumptions).

Lets first build up a typical `base` configuration file,
starting with some very basic information that we can can use as defaults for the downstream configurations:


```yaml
name: "RXJ1347" # The name of the cluster/project
fit: True # If True fit the cluster, overridden by command line
sub: True # If True subtract the model in the posfit stage 
n_rounds: 4 # How many rounds of fitting to try
sim: False # Set to True of we are running a simulation
```

Next lets add in the paths section, the important fields here were disused above:

```yaml
paths:
    data: "RXJ1347" # Usually we will want the data in a directory
    outroot: "" # The default for this is an empty string
    subdir: "" # Same here
```

The next two sections allow us to define things that can be referenced by the rest of the configuration.
The variables defined in the `constants` section can be accessed via the `constants` dictionary in later fields,
all of the constants are passed through `eval` so some basic math is possible.
The `imports` section allows us to import modules that can be used elsewhere in the configuration file.
The syntax equivalent to `import module.a as b` is `module.a: m` and `from module import a, b` is `module: [a, b]`.
Below is an example of these two sections:

```yaml
constants:
  Te: 5.0
  freq: "90e9"
  z: 0.451
imports:
  astropy.units: u
  astropy.coordinates: [Angle]
  witch.external.minkasi.funcs: mf
  jitkasi.noise: jn
```

The next section that is useful to include is the coordinate grid, all of the fields
in the section are passed through `eval` so you can include some math if you wish.
The coordinate grid is the set of points at which the model is evaluated.
This is not the same as the map (if such a thing is relevant to your dataset).
The model called anywhere outside the grid will evaluate to 0, so make sure the grid covers the model
where there is significant power. Smaller grids have the advantage of better performance.
`dr` sets the x/y grid size and should not be smaller than half the pixel size to avoid sub-pixel interpolation errors.
`dz` is the line of sight spacing and only needs to be set small enough to avoid excess uncertainty in the numerical integration.
`x0` and `y0` should be set to the center of the cluster (or other feature of interest) and defines the grid center,
all model space references will be made with respect to this point.
An example of this section with units annotated can be seen below:

```yaml
coords:
  r_map: "3.0*60" # Radial size of grid in arcseconds
  dr: "1.0" # Pixel size of grid in x and y in arcseconds
  dz: 1.0 # Pixel size along the LOS, if not provided dr is used
  x0: "(206.8776*u.degree).to(u.radian).value" # RA of grid origin in radians
  y0: "(-11.7528*u.degree).to(u.radian).value" # Dec of grid origin in radians
```

Two other sections commonly used desired in the `base` unit are those that control the settings
for the Levenberg–Marquardt fit and the MCMC.
The details of these algorithms and how to tune them will be discussed in a later guide, the settings
you will usually want are:

```yaml
# Setting for the Levenberg–Marquardt fitter
fitting:
  maxiter: 10 # Maximum fit iterations per round of fitting
  chitol: 1e-5 # Change in chisq that we consider to be converged
# Settings for the MCMC, see the sections below for all of the options of each sampler
mcmc:
  run: True # If this is false the chains will not be run
  method: mh # The sampler, mh (Metropolis-Hastings, the default) or hmc (Hamiltonian Monte Carlo)
  num_steps: 10000 # The number of samples in each chain
  num_chains: 4 # The number of independent chains
  burn_in: 0.1 # The fraction of each chain to discard
```

to better understand what these fields are read the documentation for [`run_lmfit`](https://mustang-sz.github.io/WITCH/latest/reference/fitting/#witch.fitting.run_lmfit), [`run_mh`](https://mustang-sz.github.io/WITCH/latest/reference/metropolis_hastings/#witch.metropolis_hastings.run_mh) and [`run_mcmc`](https://mustang-sz.github.io/WITCH/latest/reference/fitting/#witch.fitting.run_mcmc) (the Hamiltonian sampler).

### Metropolis-Hastings MCMC

The default sampler is Metropolis-Hastings (MH).
Unless `lm: False` is set it runs after the Levenberg–Marquardt rounds and starts from the best fit.
Only parameters that are being fit (`to_fit`) are sampled.

```yaml
mcmc:
  run: True
  method: mh            # mh (default) or hmc
  lm: True              # False skips the LM rounds and samples from the starting parameters
  num_steps: 10000      # Samples per chain
  num_chains: 4         # Number of independent chains
  burn_in: 0.1          # Fraction of each chain to discard
  seed: 0               # Chain i uses seed + i
  proposal: cov         # cov: correlated steps from the LM covariance, diag: independent steps
  prior_type: uniform   # uniform: flat within `priors`, normal: gaussian around the fit with width errs
  prior_err_scale: 1.0  # Scales errs (diag proposal width, normal prior) and the cov proposal
  bound: 2              # Fallback proposal scale for unbounded priors with the diag proposal
  joint: True           # True: joint likelihood over all datasets (MPI aware, chains run serially)
                        # False: independent chains in threads using a single dataset
  dataset_index: 0      # Dataset to use when joint is False
  chain_mode: serial    # serial: one chain after the other, vmap: all chains in lockstep, faster on GPUs (joint only)
```

The `cov` proposal uses the covariance from the LM fit, scaled by `2.38/sqrt(n_fit)`, and falls back to the `diag` proposal if it is unusable (e.g. `lm: False` where no covariance exists).
Run it as usual with `witcher config.yaml`, or `mpirun -n 4 witcher config.yaml` for MPI.
The median and standard deviation of the post burn-in samples are written to the final parameters and errors.
Outputs in the output directory are `samples_mcmc.npz` (`samples` with the fit parameters as columns, plus `chains` with shape `(num_chains, num_steps, n_par)`, `acceptance_rates`, `par_names` and `to_fit`), `par_results_mcmc.dill`, `results_mcmc.yaml` and `corner.png`.
Acceptance rates are printed at the end of the run; aim for roughly 20-40%, and lower `prior_err_scale` if it is much smaller.
The standalone `scripts/analysis/manual_mcmc.py` script is kept for legacy use.

### Hamiltonian Monte Carlo

`method: hmc` runs a single Hamiltonian Monte Carlo (HMC) chain instead, with its own settings:

```yaml
mcmc:
  run: True
  method: hmc
  num_steps: 5000    # Samples in the chain
  num_leaps: 10      # Leapfrog steps per sample
  step_size: 0.02    # Size of each leapfrog step
  sample_which: -1   # Which parameters to sample, see the `run_mcmc` docs
  burn_in: 0.1       # Fraction of the chain to discard
  max_tries: 20      # See the `run_mcmc` docs
```

MH was not always the default: configs written before it was need `method: hmc` to keep running HMC, since MH ignores
`num_leaps`, `step_size` and `sample_which`.

The final section that you will usually want in the `base` config is one that defines out datasets.
This can be quite complicated and will vary depending on your dataset.
This topic be covered extensively in its own guide so here we simply provide an annotated example:

```yaml
datasets:
  mustang2:
    # These fields need to be set regardless of the dataset
    # This can rely on the imports section
    noise: # Noise to use while fitting
      class: "jn.NoiseSmoothedSVD"
      args: "[]"
      kwargs: "{'fwhm':10}"
    funcs: # Functions needed to interact with your dataset
      # All of these need to exist and be importable
      # If you don't have them in a library add the relevant file to your $PYTHONPATH
      # Check docs for the needed signatures
      get_files: "mf.get_files"
      load_tods: "mf.load_tods"
      get_info: "mf.get_info"
      make_beam: "mf.make_beam"
      preproc: "mf.preproc"
      postproc: "mf.postproc"
      postfit: "mf.postfit"
    # Optional, default True. False leaves this dataset out of the fit (it adds nothing to the likelihood) but keeps
    # it loaded with its models, so its post-fit and joint maps still get the fitted model, e.g. an M2 only fit with
    # a joint M2 + ACT needlet map. Free parameters that only this dataset would constrain are refused at load time.
    fit: True
    # The rest are user specified and will depend on your dataset
    # These should only ever be needed in the function set in "funcs" above
    # Since they are only called from the specified "funcs" make sure the scope
    # of things referenced here is based on the module(s) that "funcs" is from.
    minkasi_noise:
      class: "minkasi.mapmaking.noise.NoiseSmoothedSVD" # Noise class to use
      args: "[]" # Arguments to pass to apply_noise
      kwargs: "{'fwhm':10}" # kwargs to pass to apply_noise
    # Defines the beam
    # All are passed through eval
    # Note that these define a double gaussian
    beam:
      fwhm1: "9.735" # FWHM in arcseconds of the first gaussian
      amp1: 0.9808 # Amplitude of the first gaussian
      fwhm2: "32.627" # FWHM in arcseconds of the second gaussian
      amp2: 0.0192 # Amplitude of the second gaussian
    dograd: False # If True then use gradient priors when mapmaking
    npass: 1 # How many passes of mapmaking to run
```

Putting all of this together we have the following `base` configuration file:

```yaml
name: "RXJ1347" # The name of the cluster/project
fit: True # If True fit the cluster, overridden by command line
sub: True # If True the cluster before mapmaking, overridden by command line
n_rounds: 4 # How many rounds of fitting to try
sim: False # Set to True of we are running a simulation
paths:
    data: "RXJ1347" # Usually we will want the data in a directory
    outroot: "" # The default for this is an empty string
    subdir: "" # Same here
constants:
  Te: 5.0
  freq: "90e9"
  z: 0.451
imports:
  astropy.units: u
  astropy.coordinates: [Angle]
  witch.external.minkasi.funcs: mf
  jitkasi.noise: jn
coords:
  r_map: "3.0*60" # Radial size of grid in arcseconds
  dr: "1.0" # Pixel size of grid in x and y in arcseconds
  dz: 1.0 # Pixel size along the LOS, if not provided dr is used
  x0: "(206.8776*u.degree).to(u.radian).value" # RA of grid origin in radians
  y0: "(-11.7528*u.degree).to(u.radian).value" # Dec of grid origin in radians
# Setting for the Levenberg–Marquardt fitter
fitting:
  maxiter: 10 # Maximum fit iterations per round of fitting
  chitol: 1e-5 # Change in chisq that we consider to be converged
# Settings for the MCMC
mcmc:
  run: True # If this is false the chains will not be run
  method: mh # The sampler, mh (Metropolis-Hastings, the default) or hmc (Hamiltonian Monte Carlo)
  num_steps: 10000 # The number of samples in each chain
  num_chains: 4 # The number of independent chains
  burn_in: 0.1 # The fraction of each chain to discard
datasets:
  mustang2:
    # These fields need to be set regardless of the dataset
    # This can rely on the imports section
    noise: # Noise to use while fitting
      class: "jn.NoiseSmoothedSVD"
      args: "[]"
      kwargs: "{'fwhm':10}"
    funcs: # Functions needed to interact with your dataset
      # All of these need to exist and be importable
      # If you don't have them in a library add the relevant file to your $PYTHONPATH
      # Check docs for the needed signatures
      get_files: "mf.get_files"
      load_tods: "mf.load_tods"
      get_info: "mf.get_info"
      make_beam: "mf.make_beam"
      preproc: "mf.preproc"
      postproc: "mf.postproc"
      postfit: "mf.postfit"
    # The rest are user specified and will depend on your dataset
    # These should only ever be needed in the function set in "funcs" above
    # Since they are only called from the specified "funcs" make sure the scope
    # of things referenced here is based on the module(s) that "funcs" is from.
    minkasi_noise:
      class: "minkasi.mapmaking.noise.NoiseSmoothedSVD" # Noise class to use
      args: "[]" # Arguments to pass to apply_noise
      kwargs: "{'fwhm':10}" # kwargs to pass to apply_noise
    # Defines the beam
    # All are passed through eval
    # Note that these define a double gaussian
    beam:
      fwhm1: "9.735" # FWHM in arcseconds of the first gaussian
      amp1: 0.9808 # Amplitude of the first gaussian
      fwhm2: "32.627" # FWHM in arcseconds of the second gaussian
      amp2: 0.0192 # Amplitude of the second gaussian
    dograd: False # If True then use gradient priors when mapmaking
    npass: 1 # How many passes of mapmaking to run
```

#### ACT maps with a measured covariance (`NoiseMapCov`)

For ACT (or any CAR) maps the noise model can be the covariance of the maps themselves, measured in empty sky around the
cluster. It holds everything that isn't the cluster, including the CMB, foregrounds and instrument noise, along with
the correlations between pixels and between bands. A dataset can have one band, such as a Compton-y map, or several
frequency bands fit together with their cross-band covariance.

**How the covariance is measured.** The cluster tile is a square of side `width` around `coords.x0, y0`, and the
background tiles are squares of the same size around it. By default these are the 8 neighbouring tiles, named by
compass direction (N, NE, E, ...). In each tile the maps are tapered at the edges, and their power and cross
spectra are computed in 2D Fourier space. These are averaged over the background tiles and smoothed. Bands with
`splits` also get a separate estimate of their noise from the differences between splits. All of this is saved as a
"covariance bundle", which the noise model reads. The full list of options is in `witch.covariance.Settings`. The
ones you are most likely to set are:

| Option             | Default    | Meaning                                                                  |
|--------------------|------------|--------------------------------------------------------------------------|
| `width`            | 2.0        | Side of every tile in degrees                                            |
| `background`       | auto       | The 8 neighbouring tiles, or a list of `{ra, dec}` tile centres          |
| `exclude`          | []         | Automatic tiles to leave out, e.g. `[E, NW]`                             |
| `apod_pix`         | 20         | Width of the taper at the tile edges in pixels                           |
| `smooth_method`    | relative   | How the spectra are smoothed, `relative` or `direct`                     |
| `smooth_total_pix` | 1.25       | Width of the smoothing in Fourier pixels, 0 for none                     |
| `noise_type`       | inst       | Which pairs of bands get a noise estimate from splits                    |
| `ks_min_p`         | null       | Drop background tiles that fail a normality test with p below this       |

**Units.** The covariance is in the units of the maps, whatever those are. The model is in Compton y and the band's
`prefactor` converts it to the units of the map: `get_da(z) * XMpc / me` for a y-map, times `y2K_CMB(freq, Te) * 1e6`
for a map in uK_CMB, as in the example below.

**Map offsets.** By default the noise model marginalises a constant offset in each map, so the maps' zero levels don't
matter. This is its `mean_sigma` argument, the width of the prior on each offset, which is infinite by default. If the
dataset fits its offsets instead (`offsets: True`), `WITCH` sets `mean_sigma` to 0.

**χ².** The taper means that χ² has about `n_bands * sum(w**2)` degrees of freedom over the tile, with `w` the taper,
rather than one per pixel. Noise that matches the covariance gives a reduced χ² near 1.

List the bands in `bands` instead of setting `beam`, `prefactor` and the file globs for the dataset.
Every band spells out all of its settings, nothing is shared between them:

```yaml
datasets:
  act:
    # The covariance bundle to use, null makes one from the maps below (needs pixell)
    cov_bundle: null
    # How to make it, see witch.covariance.Settings. Not used if cov_bundle is set
    covariance:
      width: 2.0 # Size of the cluster tile in degrees, centered on coords by default
      background: auto # The tiles around the cluster, or a list of {ra, dec}
      exclude: [] # Automatic tiles to leave out, e.g. [E, NW]
    bands:
      act_f090:
        # Relative to paths.maps. The maps have to cover the cluster and background tiles
        map: "pa5_f090/coadd_map_srcfree.fits"
        ivar: "pa5_f090/coadd_ivar.fits"
        beam: {fwhm1: "122", amp1: 1.0, fwhm2: "122", amp2: 0.0}
        prefactor: "float(wu.get_da(cfg['constants']['z'])*wu.y2K_CMB(97e9, cfg['constants']['Te'])*wu.XMpc/wu.me)*1e6"
      act_f150:
        map: "pa4_f150/coadd_map_srcfree.fits"
        ivar: "pa4_f150/coadd_ivar.fits"
        beam: {fwhm1: "84", amp1: 1.0, fwhm2: "84", amp2: 0.0}
        prefactor: "float(wu.get_da(cfg['constants']['z'])*wu.y2K_CMB(149e9, cfg['constants']['Te'])*wu.XMpc/wu.me)*1e6"
    noise:
      class: "wn.NoiseMapCov" # witch.noise
      args: "[]"
      kwargs: "{'path': cfg['datasets']['act']['cov_bundle'], 'bands': 'self.name'}"
    funcs: ... # The functions in witch.external.act_map.funcs, as for any ACT dataset
```

A band can also have `splits` (a list of `{map, ivar}`), `instrument`, `array`, `freq`, `scan` and `whiten`, which some
covariance settings need. If you use a `cov_bundle` made elsewhere the names of the bands have to be the ones in it.
To drop a band that is in your `base` set it to null.
A joint needlet map (`joint_map`) is at one frequency, so set `joint_map.band` to the band to map with the TODs.

The maps are cut to the cluster tile of the bundle, so the model grid (`coords.r_map`) should cover that tile.
They can be larger maps, even full-sky ones, as long as they cover the cluster and background tiles.
A map that comes without an inverse variance map, like most y-maps, can use a map of ones on the same pixels: `NoiseMapCov`
doesn't use it.
A bundle made by `WITCH` is saved in `outroot/name/covariance` and reused as long as the maps and settings are the same.
**Look at the plot of the tiles that is saved next to it**: background tiles with dust or other clusters in them bias the
covariance, and no automatic test finds all of them. `notebooks/act_covariance.ipynb` shows how to check the tiles and the noise level.
`configs/A399-401` (with a README that walks through reproducing Hincks et al. 2022) and `configs/J2336` are complete
examples with a single y-map.

This can be saved to a file somewhere, for conveniences sake lets assume the file is called `base.yaml`.
Now we are ready a write a downstream configuration file.

The most important field here is `base` since this tells `WITCH` where to find the base configuration file.
You can either provide an absolute path to the file or (often more conveniently) a path relative to the directory
that your downstream configuration is in.
In our example case here this field will simply be:

```yaml
base: base.yaml
```

Now we can overwrite anything from `base.yaml` in this configuration if we wish.

The main section you will usually want in each of your downstream configurations is one defining the model.
The general layout of the model section is as follows:

```yaml
model:
    unit_conversion: ... # A prefactor to apply to go from compton y to whatever your data is
    structures:
        structure1:
            structure: ... # The type of structure this is
            parameters:
                par1:
                    value: ... # The value of the parameter, if we are fitting it this is where we start
                    to_fit: ... # Whether or not to fit the parameter, this can be a single bool or a list with one value per round. False by default.
                    priors: ... # A two element list [low, high] of the bounds on the parameter, this is optional
                par2:
                    ...
        structure2:
            ...
```

To know what parameters a specific structure takes see [this documentation](https://mustang-sz.github.io/WITCH/latest/reference/structure/),
note that the names of the parameters in the configuration file do not need to match the function parameters but the order must be correct.

Below is an example model:

```yaml
model:
  unit_conversion: "float(wu.get_da(constants['z'])*wu.y2K_RJ(constants['freq'], constants['Te'])*wu.XMpc/wu.me)"
  structures:
    a10:
      structure: "a10"
      parameters:
        dx_1:
          value: 0.0
          to_fit: [True, True, False, True]
          priors: [-9.0, 9.0]
        dy_1:
          value: 0.0
          to_fit: [True, True, False, True]
          priors: [-9.0, 9.0]
        dz_1:
          value: 0.0
        theta:
          value: 0.0
        P0:
          value: 8.403
        c500:
          value: 1.177
        m500:
          value: "1.5e15"
          to_fit: True
        gamma:
          value: .3081
        alpha:
          value: 1.051
        beta:
          value: 5.4905
        z:
          value: 0.451
    ps_gauss:
      structure: "gaussian"
      parameters:
        dx_g:
          value: 0.0
          to_fit: [True, True, False, True]
          priors: [-9.0, 9.0]
        dy_g:
          value: 0.0
          to_fit: [True, True, False, True]
          priors: [-9.0, 9.0]
        sigma:
          value: 4
        amp_g:
          value: 0.002
          to_fit: [True, False, True, True]
```

A complete guide to how to think about and construct models is planned for the future but it is worth
briefly discussing the core ideas of how `WITCH` models things here.
The model is constructed in several stages:

* Stage -1: adds non parametric models to the grid. This is an advanced feature and not recommended for beginners.
* Stage 0: add 3d parametric models to the grid. This is typically where you would add cluster profiles (ie: A10s, isobetas, etc.).
* Stage 1: modify the 3d grid. This is where substructure like bubbles and shocks are added.
* At this point the model is integrated along the line of sight, reducing it to 2d.
* Stage 2: add 2d models to the model. This is can be used to add profiles that don't need to interact with cluster substructure.
  The `offset` structure is a special case: a constant in data units added to whole maps (picked by name with its `maps` patterns) after the beam and prefactor, for a map's arbitrary zero level. Setting `offsets: True` in a map dataset's config adds one per map and replaces subtracting each map's mean.
* At this point the model is convolved with the beam.
* Stage 3: add 2d models to the model that we didn't want to beam convolved. This is really only used for adding point sources.

So lets say you wanted to model a merging cluster pair with a shock in the merger and a AGN in one,
you would do this by adding two cluster profiles at Stage 0, adding the shock at Stage 1, and then adding the AGN
at Stage 3.

## Running `WITCH`

Once you have your configuration file to run `WITCH` all you need to do is call the `witcher` command like so:

```
witcher PATH_TO_CONFIG.yaml
```

depending on your dataset the outputs will vary but the key things to look out for is the fit parameters after each
round of fitting. For example below is the output from fitting a simple gaussian:

```
ps_gauss:
Round 1 out of 1
        ps_gauss:
                dx_g* [-9.0, 9.0] = [-0.09016553] ± [0.12899712] ([0.69897324] σ)
                dy_g* [-9.0, 9.0] = [-0.14666429] ± [0.12809413] ([1.1449728] σ)
                sigma* [1.0, 10.0] = [4.03847427] ± [0.06408161] ([63.02080388] σ)
                amp_g [0.0, 0.005] = [0.002] ± [0.] ([inf] σ)
chisq is 3578656.971706165
```

After each round of fitting the model will be saved using [`dill`](https://pypi.org/project/dill/) and
can be loaded with [`Model.load`](https://mustang-sz.github.io/WITCH/latest/reference/containers/#witch.containers.Model.load),
the path to each file will be printed after each round. A `yaml` file with the fit model parameters will also be saved
along side the `dill` file. If `mcmc.run` is True the chains are saved as `samples_mcmc.npz` in the output directory.
The output directory also contains a copy of the configuration file including all the fields from the `base` configuration.

The path to the output directory can sometimes be cumbersome as it includes the names of all fit parameters,
luckily the last thing printed by `witcher` is the path with all your outputs!
Any dataset specific outputs (ie: residual maps) will be in subdirectories labeled with the dataset name.

Standalone scripts are in `scripts/`: `data_prep/` makes inputs (map cutouts, CMB spectra, simulated skies), `configs/`
writes or updates config files, `analysis/` works on fits and their outputs, and `benchmarks/` times the code.

Analyses that need more than one fit are done by running `witcher` on each config and then a script on the outputs.
The scripts in `scripts/analysis/` take either a config or an output directory: `scripts/analysis/compare_bridge.py`, for
example, fits a config with and without its bridge between two clusters. `configs/A399-401/README.md` is a worked example
of the whole sequence: where to get the data, the order of the commands, and what the results should be.
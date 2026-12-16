## 11.16.0 (2026-12-16)

### Feat

- fitted per-map offsets, replacing map mean subtraction
- **nonpara**: fix the non-parametric mode, make it ~80x faster, fit log pressure at nodes

### Fix

- **configs**: MOOJ1142 nonpara configs use log pressure nodes and the metamodel format
- **nonpara**: keep the parametric fit's noise for the non-parametric rounds
- **tests**: fake TOD vector holds groups like TODVec

## 11.15.0 (2026-12-14)

### Fix

- vimming too fast makes typos
- nan handling

## 11.14.0 (2026-12-08)

### Feat

- joint fit dataset consistency, posterior predictive chi2 and Q_DMAP, with a notebook
- more configs for MOO1142
- add model dependant fit flag so that you can fit one dataset but joint mapmake
- add joint fitting backened by minkasi needlet to WITCH

### Fix

- make witch.external.joint a regular package so the docs can find it
- truth maps 2x too deep, integrate along the fit grid's line of sight
- joint needlet maps at the pixel ACT allows, M2 TODs as minkasi prepares them
- minkasi HasPrior import, add minkasi_comm context manager

## 11.13.0 (2026-12-08)

### Feat

- run MH chains in lockstep with a vmapped likelihood (phase 4)

### Perf

- run MH steps in compiled blocks (phase 2)

## 11.12.0 (2026-12-04)

### Feat

- remove NoiseWrapper and copy_noise

### Perf

- square-root noise filter for the chi-squared (phase 1)
- GPU benchmark baseline tooling (phase 0)

## 11.11.1 (2026-12-01)

### Fix

- truncate TODs to a good FFT length after downsampling

## 11.11.0 (2026-11-17)

### Feat

- add make_sim_sky script for minkasi needlet mapmaker simulations

### Refactor

- make_sim_sky uses the stored Planck 2018 lensed spectrum of witch.noise

## 11.10.0 (2026-11-13)

### Feat

- add htmlcov to gitignore

## 11.9.0 (2026-11-13)

### Feat

- NIKA2 multi-gaussian beam and beam-consistent Jy/beam conversion

## 11.8.0 (2026-11-13)

### Feat

- load calibrated NIKA2 TODs

### Fix

- give each TOD its own white noise realization in wnoise sims

## 11.7.1 (2026-11-13)

### Fix

- use a single 2.1' gaussian for the ACT beam in all configs
- stop beam_double_gauss truncating the secondary gaussian
- give each TOD its own white noise realization in wnoise sims

## 11.7.0 (2026-11-06)

### Feat

- add the MOOJ1142 joint fitting configs, X-ray default parameters and the A399-401 corner plot demo

## 11.6.0 (2026-11-06)

### Feat

- add a benchmark for MPI layouts of joint fits
- MOOJ1142 r_s fixed + alpha and beta free config
- store the Planck 2018 lensed TT spectrum, make CAMB optional, evaluate sim_noise_kwargs
- store the Planck 2018 lensed TT spectrum, make CAMB optional
- temporary ACT noise estimator

### Fix

- use self.wcs.cdelt in the sim base config, JAXWCS has no .wcs

## 11.5.0 (2026-11-06)

### Feat

- add act loading using JAXWCS and ACT map mean subtraction. Mean subtraction is useful since the ACT frequency maps near clusters tend not to be 0-mean while the M2 maps are, which leads to difficulty fitting. Note with the JAXWCS loading there is an awkwardness, jitkasi's WCSMap now takes a JAXWCS. Load map and ivar transposed so x is the first axis, transpose back when writing residual/truth maps
- move on to the next block of free parameters when a block converges
- add some checks on fit loop behavior

## 11.4.0 (2026-11-04)

### Feat

- write aic.yaml at the end of every fit, read it for model comparison

## 11.3.1 (2026-10-30)

### Fix

- use new JAXWCS

## 11.3.0 (2026-10-30)

### Feat

- add mesa_2d structure

## 11.2.1 (2026-10-29)

### Fix

- stop transposing ACT maps in load_maps
- raise when tied parameters disagree on to_fit or priors
- keep key order when saving config.yaml and results yaml
- don't let ivar = 0 pixels make map sim noise inf
- LM with TOD and map datasets in the same fit
- use safe inverse for the LM step so degenerate params don't give NaN steps
- resume checkpoints when datasets are split across MPI tasks
- stop LM rounds at the minimum instead of escalating lambda on noise-level steps
- cylindrical_beta_2d squared the radius twice and used the axis coordinate
- revert the np -> jnp replace in metamodel.py (a5113da)

## 11.2.0 (2026-10-27)

### Feat

- some configs for MOO1142
- hmc config
- more configs
- update mcmc config and reduce chisq threshold so fitting ever finishes

### Fix

- drop per-rank LM debug prints
- make postfit model maps actually contain the model
- clear jit caches before compiling after noise re-estimation
- only use J.(N r) gradient shortcut for noise models known to be symmetric
- run_mcmc (HMC) crashed on any real metamodel

### Perf

- reuse compiled per-TOD objective across LM calls
- replace searchsorted in bilinear_interp with index arithmetic
- reuse gradient and log prob across HMC leapfrog steps, dedupe LM invscale
- remove host syncs and eager metamodel copies from the MH loop
- only project and filter gradients of parameters being fit
- 1D line of sight table for spherical stage 0 structures
- evaluate gNFW profiles in log space
- reuse filtered residual for gradient and batch curvature filtering

## 11.1.0 (2026-10-19)

### Feat

- move dataset loading to cfg_loader from fitter. Claude also clean up some small discrepancies between loading code in fitter and cfg_loader
- add more rounds to param recovery test
- config-driven Metropolis-Hastings MCMC
- adding CI unit tests running on PSD
- print output during fitting for debuggin
- use more threads in test_rxj1347
- split out rxj_tod_recovery yaml as its own file
- more rounds of fitting and print out param recervy in test rxj1347
- add unit tests, including test_rxj1347_tod_recovery which uses simulated data to verify that WITCH returns correct parameters. Could be used to control PRs
- add tod chunking to overcome memory usage issues. This is a temporary patch
- more robust sample drawing
- documentation
- add chain sanitization and a sim gaussian file. Chain sanitization was implemented by gpt5.6
- add ability to change piror widths with gaussian prios.
- restore jit
- add metropolis hastings mcmc
- fix likelihood calculation
- turn off jit
- start tool for doing Monte Carlo resampling of ML parameters. Current issue: re-running joint_objective on a metamodel that has already been through joint_objective raises very opaque errors

### Fix

- avoid traced boolean indexing in cov proposal
- reenable output capture now that test works
- remove test of non-existant _read_model
- merge conflict and update jax requirement
- single iteration check could sometimes cause MPI issues
- plot path
- increase number of rounds and iters for LM fitting. In general this is now our recomendation
- serious bug involving not recomputing chisq after recomputing noise. This lead to subsquent rounds of fitting never having any acceptance
- bug with sample not actually changing X and use full cov to compute likelihoods
- reformating code

## 11.0.0 (2026-09-08)

### Fix

- switch to a more minimal dataset when fitting

## 10.13.1 (2026-09-08)

### Fix

- only mock mpi4py when unavailable to avoid dirtying test session

## 10.13.0 (2026-07-06)

### Feat

- example grid config yaml
- added grid search script for LM fitter (issue #212)

### Fix

- use value key for consistency, add to_fit=False for unspecified parameters, fix filename spaces

## 10.12.0 (2026-06-10)

### Feat

- add tool to make data splits and example configs

### Fix

- updating A10 config
- add base root back to MOOJ1142_base
- move tods in with other paths arguments

## 10.11.2 (2026-06-05)

### Fix

- include structure names in outpath (issue 180)

## 10.11.1 (2026-06-02)

### Fix

- update ACT0012 configs

## 10.11.0 (2026-05-19)

### Feat

- add saving parameters to dictionary

### Fix

- make dict types np arrays
- wrong pars passed to save_params

## 10.10.2 (2026-05-14)

### Fix

- cov no longer passed by _body_func

## 10.10.1 (2026-05-13)

### Fix

- clean up extraneous cov return in run_lmfit

## 10.10.0 (2026-05-13)

### Feat

- update configs to include X-ray priors

### Fix

- peak subcluster X-ray was missing actual subcluster

## 10.9.0 (2026-05-13)

### Feat

- add full cov saving to metamodel/model
- starting to add covariance tracking everywhere

## 10.8.0 (2026-05-13)

### Feat

- configs with compton-y
- updating MOOJ1142 configs

## 10.7.0 (2026-04-22)

### Feat

- updating moo1142 configs to include masking

## 10.6.0 (2026-04-21)

### Feat

- add example of changing parameters

## 10.5.0 (2026-04-21)

### Feat

- new MS0735 configs

## 10.4.0 (2026-04-21)

### Feat

- fix up the model plotting notebook and move it to supported tools

## 10.3.4 (2026-04-20)

### Fix

- remove masking from MS0735 base:

## 10.3.3 (2026-04-20)

### Fix

- add wcs info to snmap

## 10.3.2 (2026-04-16)

### Fix

- update more configs
- updating MOO1142 configs

## 10.3.1 (2026-04-16)

### Fix

- double applying flip to tods when mapmaking noise

## 10.3.0 (2026-04-08)

### Feat

- finish adding masking to witch

### Fix

- change naming of MS0735 file and updated configs

## 10.2.0 (2026-03-20)

### Feat

- up QSO mass so we can see it

### Fix

- fix QSO yamls

## 10.1.0 (2026-03-13)

### Feat

- update to metamodel
- finish qso and add config files
- starting QSO

### Fix

- get Lw12 in units of solar mass
- wrong order for jnp.where
- xyz in wrong order

## 10.0.0 (2026-03-13)

### Feat

- don't deepcopy metamodel
- add ps list to act
- add metadata for act maps
- add metadata application and mapping
- first pass at new metadata system for beam conv
- first pass at new metadata system for beam conv
- add metamodel config system
- working metamodel implementation required several breaking changes to model and dataset code
- first pass of metamodel
- add interface to choose which stages of the model to run

### Fix

- bools are ints in python, adjust checkpoint loader logic to match
- unit test typo
- nonpara fixes
- mcmc fixes
- remove tokens from mpi4jax calls
- Move prefactor into metadata, don't use invsafe when computing step, and many small fixes
- lots of fixes:
- xray metadata fixes
- reimplement para to non para conversion
- reimplement structure removal for metamodel
- reimplement model serialization for metamodel
- incorrect import name

### Refactor

- make each stage a seperate function

## 9.16.0 (2026-03-11)

### Feat

- no subcluster config for plot comparison
- Diotima configs
- AT2026dbl configs
- Abell 780 configs

### Fix

- wrong redshift for moo1142

## 9.15.0 (2026-02-20)

### Feat

- added unit tests for checkpoint functions, fixed _read_model
- **fitter.py**: reesimate noise after loading checkpoint

### Fix

- correct _read_checkpoint and reestimate noise with loaded models
- don't pickle datasets in checkpoints (contains unpicklable MPI objects)
- use globals() for imports in model.py, add _save_checkpoint function, downgrade to compatible versions
- **pyproject.toml**: changed jax, mpi4jax, and jitkasi requirements to allow local editable install
- use globals() for imports to fix eval namespace issue

## 9.14.0 (2026-02-19)

### Feat

- adding act stamping tools

## 9.13.1 (2026-02-19)

### Fix

- add post-proc loop when fit==false

## 9.13.0 (2026-02-19)

### Feat

- updated 1142 configs
- updating width to including pointing error from Charles
- update MOO1142 center position and beam shapes

## 9.12.0 (2025-12-22)

### Feat

- add MOOJ1142 joint yamls. Also add step size to joint unit tests
- add sig_params as arg for para_to_nonpara

### Fix

- bug with removing structs in para_to_non_para
- correctly pass noise in run_mcmc
- correctly pop dict keys in remove_struct
- error when only one map causing div by 0

## 9.11.0 (2025-12-03)

### Feat

- slightly changing moo1142 params

## 9.10.4 (2025-11-11)

### Fix

- remove fitter install and fix versioning

## 9.10.3 (2025-11-11)

### Fix

- pass in correct datavec and remove old line

## 9.10.2 (2025-10-31)

### Fix

- models cast to lsit in wrong place

## 9.10.1 (2025-10-31)

### Fix

- fix bugs when using non simmed data

## 9.10.0 (2025-10-31)

### Feat

- updating configs

## 9.9.1 (2025-08-07)

### Fix

- incorrect import name

## 9.9.0 (2025-07-30)

### Feat

- add joint fitting to mcmc code and some minor fixes
- add mpi support when joint fitting and fix reference to wrong model tuple in lmfit
- move to new dataset class in joint fitting
- print map noise and unjit fit_dataset for debug
- adding joint vs m2 only configs
- MOO1142 MCMC and also removing some TODOS
- limiting TODs for testing
- updated yamls for joint fitting
- Adding fitting over multiple models to _run_fit. Significant cleanup still to do. Known issue: some combintations of round-by-round to_fit will cause hangs. Included sim_unit will induce error
- moved unit_conversion from model to dataset. Beginning to allow multiple datasets
- print map noise and unjit fit_dataset for debug
- adding joint vs m2 only configs
- MOO1142 MCMC and also removing some TODOS
- limiting TODs for testing
- updated yamls for joint fitting
- Adding fitting over multiple models to _run_fit. Significant cleanup still to do. Known issue: some combintations of round-by-round to_fit will cause hangs. Included sim_unit will induce error
- merging main changes into joint_fitting. I think comm has been correctly handled

### Fix

- act beam had wrong amp
- no more default prefac
- add back in mcmc with no fit lost in merge
- remove no mcmc print
- imported nonpara function and fixed some typing
- rename power to powerlaw
- adjust type hints to allow for a flexible length tuple
- several joint fitting fixes, mostly typos and bad loops
- circular imports
- some typing fixes
- some typing fixes
- still more get_files problems
- missing get_files
- merge conflict
- bad dict
- bad dict

## 9.8.0 (2025-07-11)

### Feat

- streamlined step size tuning
- update unit tests
- step_size tuning
- add burn in
- adding a10

### Fix

- have update return a copy to avoid tracer leak
- divide grad by scale
- mpi issues on get_step_size
- tuning some hyper parameters for better step tuning
- wont crash with n_rounds=0
- not doing radtoarcsec for resid and model
- make sure scale isnt inf when we have no priors

### Perf

- reduce branching
- lots of minor optimizations and more clever interpolation criteria
- cache sample function

## 9.7.0 (2025-07-03)

### Feat

- bunched TOD fitting

## 9.6.0 (2025-06-27)

### Feat

- update non-para and add sig parameter to config

### Fix

- wrong args for postfit
- better parameter initialization for para_to_non_para
- some small bugs

## 9.5.0 (2025-06-09)

### Feat

- adding spherical isobeta

## 9.4.0 (2025-05-19)

### Feat

- adding y2uK_CMB
- adding ACT data fit and fixing units and grid for all act tests

### Fix

- removing ranges from corner

## 9.3.0 (2025-05-19)

### Feat

- more complicated sim with ACT data

## 9.2.0 (2025-04-29)

### Feat

- add fft deconv
- Updating README and unit_test yamls to better describe witcher usage
- nonpara unit
- working gnfw+isobeta subcluster
- more yamls
- subcluster
- nonpara support
- type hinting and doc strings
- add bin map
- add bin map. fix: reorder amps and pows
- deprint and rejit
- move binmap to its own function and add docs
- continuing work on para_to_non_para
- adding profile to broken power, which fits broken power to arbitrary profile
- spinout 3d pressure model as its own function as its useful elsewhere. May have to fix jitting
- adding para to non-para method
- fixed bug with remove_struct where certaint keys werent available
- maka DataSet a pytree
- add check that dataset is complete before starting any actual computations
- add dataclass to make dataset handling smoother
- add specification for datasets
- add objective for poisson dist
- add interface to have flexibility in the objective function

### Fix

- issue with process_tod args not matching postfit
- fit loop with objective functions
- re-jitting non-para
- Still using MJ_OUTROOT for outdir
- correctly look for nonpara
- adding get_files
- black
- wrong tuple
- circular import
- remove z
- z unused in nonpara
- cleanup imports
- some typing and import fixes

## 9.0.2 (2025-03-06)

### Fix

- put data path in paths section

## 9.0.1 (2025-02-13)

### Fix

- properly exit excess mpi procs and abstract out file list in prep for mpi planning when joint fitting

## 9.0.0 (2025-02-10)

### Feat

- add map based fitting

### Fix

- fix corner plot when mcmc is run with a subset of params

## 8.5.0 (2025-02-09)

### Feat

- removing prior check

### Fix

- handle unfit params properly
- wrong grad shape in _not_inf_grad

## 8.4.1 (2025-02-06)

### Fix

- some plot_r issues

## 8.4.0 (2025-02-03)

### Feat

- add uJy/beam units
- restore plot of non-thermal SZ effects
- Hydra A plotting
- adding transfer function smoothed model
- add rs dependant gnfw
- adding config option to change starting offset
- adding 1142 nonpara config and updating config formating
- modifying model to accept nonpara structures
- speed up by improving cast to tuple. Still error
- small changes to accomadate changes to broken_powerlaw
- large speedup of broken_powerlaw by passing cond list as static arg. TODO: nonpara_power computation of condlist doesnt work
- adding to nonpara and trying to speed up broken_power
- new centerings
- splitting eliptical and non-eliptical gnfw
- adding piecewise powerlaw
- adding more unit conversions
- initial attempt at map binning

### Fix

- pixel size was wrong
- pix size was wrong
- updating path specifications
- updating for refactor
- dont fit rbinds
- iterator in wrong loop:
- updating constainer properties to accomadate array parameter values
- yaml syntax
- broken_power now works

## 8.3.0 (2025-01-23)

### Feat

- switch to hmc
- add ability to add a fitting round and control over which pars mcmc samples
- mean sub, jaxify sampling, and make mcmc pars scale invarient
- add mcmc and some cleanup on fitter
- switch to backending everything in jax

### Fix

- add fudge factor to rescale chisq
- mean sub to avoid loss of precision
- use corrct paths for mcmc outputs
- missing tqdm in toml dependency list
- missing dependencies in .toml

## 8.2.1 (2025-01-17)

### Fix

- fix using wrong kT for ultra relativistic

## 8.2.0 (2025-01-16)

### Feat

- re-adding supfactor

## 8.1.2 (2025-01-06)

### Fix

- small fixes to minkasi postfit

## 8.1.1 (2025-01-03)

### Fix

- make sure todvec isnt converted to minkasi todvec before processing

## 8.1.0 (2024-12-16)

### Feat

- adding 2D cylindrical beta:

## 8.0.0 (2024-12-16)

### Feat

- added tool for updating config files
- abstract away beam interface
- abstract away assumption that we are using an minkasi based dataset
- switch to backending everything in jax

### Fix

- cast priors to array
- jax array when doing wn sims
- don;t try to hash tracers

## 7.0.0 (2024-12-16)

### Feat

- update to match colormap changes
- changed colormap handling to be more sensible
- add model map
- recompute model when xyz is updated
- add model plotting to fitter
- removing bowling from configs
- added noise estimation. Also started removing bowling
- get_radial_mask util
- return maps from make_maps
- add units to doc strings
- allow no model in config
- save final fit pars in a seperate yaml
- adding act fitting and non-witch formating
- files for checking r500 concordance
- r500_elip now corresponds to r500_sph
- ability to turn off structure when sim fitting
- adding cylindrical beta profile
- switching to plot_cluster. Need to clean this workbook up more
- adding lims and pix_size to model
- base plotting function
- add example of 2nd stage plotting
- changing cos powerlaw to simpler powerlaw
- plotting models is now ez
- adding aplpy plotting notebook
- switching presets by source to minkasi
- solve for signal map before fitting
- cache model computation
- let users specify imports in config file
- wnoise in cfg
- allow base config to be relative
- recursive configs and relative paths
- set coord units
- add serialization of model dclass
- repr for model
- add some convenience classes in prep for new fitter script
- switch to bilinear interp
- added unit tests
- adding itterative fitting
- print starting params for sims. Also switching to sci notation for params
- adding white noise option for sims
- do static argnums and argnum shift via function inspection
- adding no sub functionality
- adding downsampling to fitter and small parameter changes
- Added centering to make_grid_from_skymap
- spilt creation of model from indexing it onto a tod
- modify tod pixilization to work on any grid
- add in function to get grid from skymap
- faster get_chis
- new gaussian modeling
- new streamlined sampler
- adding mcmc check
- working towards being able to fix parameters
- deved constructor function for sampler
- adding a10 profile
- adding fix_r500 functionality
- add helper to profiling and make things more realistic

### Fix

- cyl_unit has wrong structure name
- writting on multiple threads:
- bug where it wouldnt model mapmake
- update grid_from_wcs to match make_grid
- removing debug print statements
- bug where it always made noise
- correcting units pixel to arcsec
- applying black
- raise error when we don't have MPI and handle having more procs than TODs
- adjust cylindical beta name in ORDER
- making function name and id string agree for cylindrical_beta
- changing parse args
- fix misnamed setattr
- small typing issues
- updating colormap to matplotlib 3.9.0
- missed a config_path reference
- formating
- applied black formating
- adding markdown
- clear naive map after each iter
- updating a10 pars
- formating
- r500 now uses fit value
- output cfg no longer has base dependency
- floats in config
- gradient priors are a ts model so they only need to be in the mapset
- make sure parameter value is float
- better printing and error messages
- handle grid in absolute coords and apply cosdec properly
- many small bugs
- also allow kwargs
- more npars issues :)
- ensure that samples outside of grid are 0
- do inspections after function def
- jnp.trapz depracation
- undoing default
- only change variables that are being fit
- Dont start at the right value when simming
- make sure grid is floats and return the modified arrays
- use jax syntax for setting arrays
- various indexing bugs, also switch to ij indexing
- make mcmc check consistent with sampler branch
- several minor fixes, mostly from merge errors but also use seperate ARGNUM_SHIFTS for the two cases
- fixing merge issue
- include da in smapler call
- finally sorted sim issues and other sim improvements
- restoring jit
- updating to work with minkasi refactor
- do sparse grid creation even when using a skymap
- fixing dr/r_map units
- updating imports to conform to new minkasi standards
- don't double divide r500
- don't allow negetive indices
- fixing variable name
- making compatible with minkasi update and small dr fix
- ARGNUM_SHIFT somehow wrong again
- make ntod cut MPI aware rather than per proc

### Refactor

- many changes to utils:
- move bowling to scratch
- model function now calls structure functions dynamically, introduces the concepts of structure stages
- removed depracted tod functions
- streamlined fitter and made it a part of the core library
- move some inspections around and add variables to make working with things dynamically easier

### Perf

- typing idx/idy for robustness
- removing dx/dy seems to help fitting
- expicitly commit arrays to devices
- prevent unneeded mem transfers

## 6.5.0 (2024-11-11)

### Feat

- update to match colormap changes

## 6.4.0 (2024-11-11)

### Feat

- changed colormap handling to be more sensible

## 6.3.3 (2024-10-15)

### Fix

- cyl_unit has wrong structure name

## 6.3.2 (2024-10-15)

### Fix

- writting on multiple threads:

## 6.3.1 (2024-10-15)

### Fix

- bug where it wouldnt model mapmake

## 6.3.0 (2024-10-14)

### Feat

- add model map
- recompute model when xyz is updated
- add model plotting to fitter

### Fix

- update grid_from_wcs to match make_grid

## 6.2.1 (2024-10-09)

### Fix

- removing debug print statements

## 6.2.0 (2024-10-09)

### Feat

- removing bowling from configs
- added noise estimation. Also started removing bowling
- get_radial_mask util
- return maps from make_maps

### Fix

- bug where it always made noise

## 6.1.1 (2024-10-08)

### Fix

- correcting units pixel to arcsec

## 6.1.0 (2024-10-08)

### Feat

- add units to doc strings

### Fix

- applying black

## 6.0.4 (2024-10-02)

### Fix

- raise error when we don't have MPI and handle having more procs than TODs

## 6.0.3 (2024-10-01)

### Fix

- adjust cylindical beta name in ORDER

## 6.0.2 (2024-09-26)

### Fix

- making function name and id string agree for cylindrical_beta

## 6.0.1 (2024-09-24)

### Fix

- changing parse args

## 6.0.0 (2024-09-24)

### Refactor

- many changes to utils:

## 5.8.1 (2024-09-19)

### Fix

- fix misnamed setattr

## 5.8.0 (2024-08-14)

### Feat

- allow no model in config

## 5.7.0 (2024-07-30)

### Feat

- save final fit pars in a seperate yaml

### Fix

- small typing issues

## 5.6.2 (2024-07-24)

### Fix

- updating colormap to matplotlib 3.9.0

## 5.6.1 (2024-07-23)

### Fix

- missed a config_path reference

## 5.6.0 (2024-07-23)

### Feat

- adding act fitting and non-witch formating

## 5.5.0 (2024-07-18)

### Feat

- files for checking r500 concordance
- r500_elip now corresponds to r500_sph

## 5.4.0 (2024-07-17)

### Feat

- ability to turn off structure when sim fitting

### Fix

- formating

## 5.3.0 (2024-07-15)

### Feat

- adding cylindrical beta profile

### Fix

- applied black formating

## 5.2.0 (2024-07-12)

### Feat

- switching to plot_cluster. Need to clean this workbook up more
- adding lims and pix_size to model
- base plotting function

### Fix

- adding markdown
- clear naive map after each iter
- updating a10 pars
- formating
- r500 now uses fit value
- output cfg no longer has base dependency

## 5.1.0 (2024-07-11)

### Feat

- add example of 2nd stage plotting
- changing cos powerlaw to simpler powerlaw

## 5.0.0 (2024-07-09)

### Refactor

- move bowling to scratch

## 4.3.0 (2024-07-01)

### Feat

- plotting models is now ez

## 4.2.0 (2024-06-17)

### Feat

- adding aplpy plotting notebook

## 4.1.2 (2024-06-14)

### Fix

- floats in config

## 4.1.1 (2024-06-13)

### Fix

- gradient priors are a ts model so they only need to be in the mapset
- make sure parameter value is float

## 4.1.0 (2024-06-12)

### Feat

- switching presets by source to minkasi

## 4.0.0 (2024-06-10)

### Feat

- solve for signal map before fitting
- cache model computation

### Refactor

- model function now calls structure functions dynamically, introduces the concepts of structure stages
- removed depracted tod functions

## 3.3.0 (2024-06-10)

### Feat

- let users specify imports in config file

### Fix

- better printing and error messages

## 3.2.1 (2024-06-09)

### Fix

- handle grid in absolute coords and apply cosdec properly

## 3.2.0 (2024-06-04)

### Feat

- wnoise in cfg

## 3.1.0 (2024-05-29)

### Feat

- allow base config to be relative

## 3.0.0 (2024-05-29)

### Feat

- recursive configs and relative paths
- set coord units
- add serialization of model dclass
- repr for model
- add some convenience classes in prep for new fitter script
- switch to bilinear interp
- added unit tests
- adding itterative fitting
- print starting params for sims. Also switching to sci notation for params
- adding white noise option for sims
- do static argnums and argnum shift via function inspection
- adding no sub functionality
- adding downsampling to fitter and small parameter changes

### Fix

- many small bugs
- also allow kwargs
- more npars issues :)
- ensure that samples outside of grid are 0
- do inspections after function def
- jnp.trapz depracation
- undoing default
- only change variables that are being fit
- Dont start at the right value when simming

### Refactor

- streamlined fitter and made it a part of the core library
- move some inspections around and add variables to make working with things dynamically easier

## 2.4.0 (2024-05-27)

### Feat

- switch to bilinear interp

## 2.3.1 (2024-03-14)

### Fix

- ensure that samples outside of grid are 0

## 2.3.0 (2024-03-08)

### Feat

- print starting params for sims. Also switching to sci notation for params

## 2.2.1 (2024-03-08)

### Fix

- do inspections after function def

## 2.2.0 (2024-03-07)

### Feat

- do static argnums and argnum shift via function inspection

### Fix

- jnp.trapz depracation

## 2.1.0 (2024-01-22)

### Feat

- Added centering to make_grid_from_skymap

## 2.0.4 (2024-01-21)

### Fix

- make sure grid is floats and return the modified arrays

## 2.0.3 (2024-01-21)

### Fix

- use jax syntax for setting arrays

## 2.0.2 (2024-01-19)

### Fix

- various indexing bugs, also switch to ij indexing

## 2.0.1 (2024-01-15)

### Fix

- make mcmc check consistent with sampler branch
- several minor fixes, mostly from merge errors but also use seperate ARGNUM_SHIFTS for the two cases

## 2.0.0 (2024-01-15)

### Feat

- spilt creation of model from indexing it onto a tod
- modify tod pixilization to work on any grid
- add in function to get grid from skymap
- faster get_chis
- new gaussian modeling
- new streamlined sampler
- adding mcmc check
- working towards being able to fix parameters
- deved constructor function for sampler

### Fix

- fixing merge issue
- include da in smapler call
- finally sorted sim issues and other sim improvements
- restoring jit
- updating to work with minkasi refactor
- do sparse grid creation even when using a skymap
- fixing dr/r_map units
- updating imports to conform to new minkasi standards

### Perf

- typing idx/idy for robustness
- removing dx/dy seems to help fitting

## 1.5.0 (2024-01-08)

### Feat

- adding a10 profile
- adding fix_r500 functionality

### Fix

- don't double divide r500
- don't allow negetive indices
- fixing variable name
- making compatible with minkasi update and small dr fix

## 1.4.0 (2023-10-16)

### Feat

- add helper to profiling and make things more realistic

### Fix

- ARGNUM_SHIFT somehow wrong again

### Perf

- expicitly commit arrays to devices
- prevent unneeded mem transfers

## 1.3.1 (2023-09-26)

### Fix

- make ntod cut MPI aware rather than per proc

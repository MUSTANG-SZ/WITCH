import glob
import inspect
import os
from collections.abc import Sequence
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
from mpi4py import MPI

import witch.fitter as fitter
import witch.utils as wu
from witch.containers import MetaModel
from witch.dataset import DataSet, DataSetData
from witch.fitter import *
from witch.fitter import _mpi_fsplit
from witch.objective import null_objective


def check_fit_datasets(cfg: dict, metamodel: MetaModel) -> None:
    """
    Check the datasets left out of the fit (`datasets.<name>.fit: False`): at least one dataset must be fit, and
    every free parameter must be constrained by a fitted dataset (through the models `metamodel.model_map` gives it,
    tied parameters included), since nothing else would constrain it. Only reads the config and the metamodel's
    parameter bookkeeping, which every rank has, so all ranks raise together.

    Parameters
    ----------
    cfg : dict
        The loaded config.
    metamodel : MetaModel
        The metamodel built from it.

    Raises
    ------
    ValueError
        If no dataset is fit, or a free parameter only enters datasets that are not.
    """
    fitted = [name for name, d in cfg["datasets"].items() if d.get("fit", True)]
    if len(fitted) == len(cfg["datasets"]):
        return
    if not fitted:
        raise ValueError(
            "Every dataset has fit: False, set the top level fit: False to skip fitting"
        )
    metacfg = cfg.get("metamodel", {})
    mlist = metacfg.get("models", ["model"])
    mmap = metacfg.get("model_map", {name: mlist for name in cfg["datasets"]})
    used = {
        int(i)
        for name in fitted
        for model in mmap[name]
        for i in metamodel.parameter_map[mlist.index(model)]
    }
    names = {}
    for model, par_map in zip(metamodel.models, metamodel.parameter_map):
        for i, s, p in zip(par_map, model.par_struct_names, model.par_names):
            names.setdefault(int(i), f"{model.name}.{s}.{p}")
    free = np.flatnonzero(np.asarray(metamodel.to_fit_ever))
    if unconstrained := [names[int(i)] for i in free if int(i) not in used]:
        raise ValueError(
            f"Free parameters {unconstrained} only enter datasets with fit: False "
            f"(fitted: {fitted}), fix them (to_fit: False) or fit those datasets"
        )


def _weighted_mean(item) -> float:
    """
    Mean of a data item weighted by its `ivar` if it has one, 0 if it has no weight.

    Parameters
    ----------
    item : Any
        A data item with `data` and optionally `ivar`, e.g. a `jitkasi` map.

    Returns
    -------
    mean : float
        The weighted mean.
    """
    data = np.asarray(item.data)
    weight = np.broadcast_to(np.asarray(getattr(item, "ivar", 1.0)), data.shape)
    total = weight.sum()
    return float((weight * data).sum() / total) if total > 0 else 0.0


def _offset_noise_kwargs(dset_cfg: dict, noise_class: type, kwargs: dict) -> dict:
    """
    With fitted offsets, a noise model that marginalises the map mean itself
    (a `mean_sigma` argument, e.g. `NoiseCMBMap`) leaves it to the offsets:
    `mean_sigma` defaults to 0, so the offsets get their real errors.

    Parameters
    ----------
    dset_cfg : dict
        The dataset's config, `cfg["datasets"][name]`.
    noise_class : type
        The dataset's noise class.
    kwargs : dict
        The noise kwargs from the config, an explicit `mean_sigma` is kept.

    Returns
    -------
    kwargs : dict
        The noise kwargs to use.
    """
    compute = getattr(noise_class, "compute", None)
    if (
        wu.fits_offsets(dset_cfg)
        and compute is not None
        and "mean_sigma" in inspect.signature(compute).parameters
    ):
        return {"mean_sigma": 0.0} | kwargs
    return kwargs


def _add_offset_models(
    cfg: dict, datasets: Sequence[DataSet], comm: MPI.Intracomm
) -> None:
    """
    For each dataset with `datasets.<name>.offsets` set, add a model `<name>_offsets`
    to `cfg` with one `offset` structure per map, mapped only to that dataset.
    The offsets are in data units and replace subtracting each map's mean
    (e.g. `zero_mean` of `act_map`) and the noise model's own mean prior
    (see `_offset_noise_kwargs`). They start at the ivar weighted mean of each map.
    `offsets` is the `to_fit` of the offsets: a bool or one bool per round.
    A config that already has a model called `<name>_offsets` is left as it is,
    so a config saved by an earlier run (or a hand written offset model) is reused.
    Collective: every rank of `comm` must call this.

    Parameters
    ----------
    cfg : dict
        The config, updated in place.
    datasets : Sequence[DataSet]
        The datasets loaded on this rank.
    comm : MPI.Intracomm
        Communicator over all ranks, the maps of a dataset can be split between them.

    Raises
    ------
    ValueError
        If offsets are requested for a TOD dataset, where a constant per TOD is a
        common mode the noise model removes.
    """
    metacfg = cfg.get("metamodel", {})
    models = metacfg.get("models", ["model"])
    wanted = [
        name
        for name, dcfg in cfg["datasets"].items()
        if wu.fits_offsets(dcfg) and f"{name}_offsets" not in models
    ]
    if not wanted:
        return
    local = {
        dset.name: (
            dset.mode,
            (
                [(item.name, _weighted_mean(item)) for item in dset.datavec.iter_data()]
                if dset.mode == "map"
                else []
            ),
        )
        for dset in datasets
        if dset.name in wanted
    }
    items, modes = {name: [] for name in wanted}, {}
    for part in comm.allgather(local):
        for name, (mode, its) in part.items():
            modes[name] = mode
            items[name] += its

    metacfg = cfg.setdefault("metamodel", metacfg)
    metacfg["model_map"] = metacfg.get(
        "model_map", {name: list(models) for name in cfg["datasets"]}
    )
    metacfg["models"] = models = list(models)
    n_rounds = max(1, cfg.get("n_rounds", 1))
    for name in wanted:
        if modes.get(name) == "tod":
            raise ValueError(
                f"{name}: offsets are only for map datasets, a constant per TOD is "
                "a common mode that the noise model removes"
            )
        # No maps loaded on any rank
        if not items[name]:
            continue
        fit = cfg["datasets"][name]["offsets"]
        fit = [bool(fit)] * n_rounds if isinstance(fit, bool) else list(fit)
        model = f"{name}_offsets"
        cfg[model] = {
            "structures": {
                f"offset_{item}": {
                    "structure": "offset",
                    "maps": [glob.escape(item)],
                    "parameters": {"offset": {"value": val, "to_fit": fit}},
                }
                for item, val in sorted(items[name])
            }
        }
        models.append(model)
        metacfg["model_map"][name] = [*metacfg["model_map"][name], model]


def load_cfg(cfg, args=None):
    """
    Set up datasets and the metamodel from a loaded config, exactly as the
    fitter does before fitting.

    Parameters
    ----------
    cfg : dict
        Config as returned by `witch.fitter.load_config`. Modified in place.
    args : argparse.Namespace, optional
        Parsed command line arguments. If given, `wnoise`, `nosub` and
        `nofit` override the config.

    Returns
    -------
    datasets : tuple[DataSet]
        Processed datasets living on this MPI task.
    outdir : str
        Output directory.
    dset_names : list[str]
        Names of all datasets in the config.
    metamodel : MetaModel
        The metamodel. The (possibly split) MPI communicator is stored in
        `witch.fitter.comm`.
    """
    if "MJ_TODROOT" in os.environ:
        if "WITCH_DATROOT" not in os.environ:
            print_once(
                "You are using MJ_TODROOT, this is depreciated in favor of WITCH_DATROOT. Setting WITCH_DATROOT to the value of MJ_TODROOT..."
            )
            os.environ["WITCH_DATROOT"] = os.environ["MJ_TODROOT"]
        else:
            print_once(
                "Both WITCH_DATROOT and MJ_TODROOT provided! MJ_TODROOT is depreciated, using WITCH_DATROOT..."
            )

    if "MJ_OUTROOT" in os.environ:
        if "WITCH_OUTROOT" not in os.environ:
            print_once(
                "You are using MJ_OUTROOT, this is depreciated in favor of WITCH_OUTROOT. Setting WITCH_OUTROOT to the value of MJ_OUTROOT..."
            )
            os.environ["WITCH_OUTROOT"] = os.environ["MJ_OUTROOT"]
        else:
            print_once(
                "Both WITCH_OUTROOT and MJ_OUTROOT provided! MJ_OUTROOT is depreciated, using WITCH_OUTROOT..."
            )

    # TODO: Serialize cfg to a data class (pydantic?)
    cfg["fit"] = cfg.get("fit", "model" in cfg)
    cfg["sim"] = cfg.get("sim", False)
    cfg["wnoise"] = cfg.get("wnoise", False)
    cfg["map"] = cfg.get("map", True)
    cfg["sub"] = cfg.get("sub", True)
    cfg["mem_starved"] = cfg.get("mem_starved", False)
    if args is not None:
        if args.wnoise:
            cfg["wnoise"] = True
        if args.nosub:
            cfg["sub"] = False
        if args.nofit:
            cfg["fit"] = False

    # Do imports
    for module, name in cfg.get("imports", {}).items():
        mod = import_module(module)
        if isinstance(name, str):
            globals()[name] = mod
        elif isinstance(name, list):
            for n in name:
                locals()[n] = getattr(mod, n)
        else:
            raise TypeError("Expect import name to be a string or a list")

    # Get the functions needed to work with our dataset
    dset_names = list(cfg["datasets"].keys())
    datasets = []
    outdir = None
    # First lets plan how to split things up among mpi tasks
    fnames = {}
    for dset_name in dset_names:
        get_files = eval(cfg["datasets"][dset_name]["funcs"]["get_files"])
        fnames[dset_name] = get_files(dset_name, cfg)
    # Update the fitter's comm so print_once and the fit loop use the split comm
    fnames, fitter.comm, comms_local = _mpi_fsplit(fnames, fitter.comm)
    comm = fitter.comm

    for dset_name in dset_names:
        # If this dataset doesn't live in this proc then skip
        if len(fnames[dset_name]) == 0:
            continue

        if "load_tods" in cfg["datasets"][dset_name]["funcs"]:
            cfg["datasets"][dset_name]["funcs"]["load"] = cfg["datasets"][dset_name][
                "funcs"
            ]["load_tods"]
        elif "load_maps" in cfg["datasets"][dset_name]["funcs"]:
            cfg["datasets"][dset_name]["funcs"]["load"] = cfg["datasets"][dset_name][
                "funcs"
            ]["load_maps"]
        get_files = eval(cfg["datasets"][dset_name]["funcs"]["get_files"])
        load = eval(cfg["datasets"][dset_name]["funcs"]["load"])
        get_info = eval(cfg["datasets"][dset_name]["funcs"]["get_info"])
        make_metadata = eval(cfg["datasets"][dset_name]["funcs"]["make_metadata"])
        preproc = eval(cfg["datasets"][dset_name]["funcs"]["preproc"])
        postproc = eval(cfg["datasets"][dset_name]["funcs"]["postproc"])
        postfit = eval(cfg["datasets"][dset_name]["funcs"]["postfit"])

        # Get data, info, and metadata
        datavec = load(dset_name, cfg, fnames[dset_name], comms_local[dset_name])
        info = get_info(dset_name, cfg, datavec)
        metadata = make_metadata(dset_name, cfg, info)

        # Setup noise
        noise_class = eval(str(cfg["datasets"][dset_name]["noise"]["class"]))
        noise_args = tuple(eval(str(cfg["datasets"][dset_name]["noise"]["args"])))
        noise_kwargs = _offset_noise_kwargs(
            cfg["datasets"][dset_name],
            noise_class,
            eval(str(cfg["datasets"][dset_name]["noise"]["kwargs"])),
        )

        # Init dataset
        dataset = DataSet(
            dset_name,
            get_files,
            load,
            get_info,
            make_metadata,
            preproc,
            postproc,
            postfit,
            comm,
            info,
        )

        # Init the data container. A dataset with fit: False stays in the metamodel (post-fit and joint maps) but
        # adds nothing to the objective
        fit_dset = cfg["datasets"][dset_name].get("fit", True)
        dataset.data = DataSetData(
            dset_name,
            info["mode"],
            info["objective"] if fit_dset else null_objective,
            datavec,
            metadata,
            noise_class,
            noise_args,
            noise_kwargs,
        )

        if "base" in cfg.keys():
            del cfg[
                "base"
            ]  # We've collated to the cfg files so no need to keep the base
        datasets += [dataset]

    datasets = tuple(datasets)
    _add_offset_models(cfg, datasets, comm)
    # Define the model and get stuff setup fitting
    if "metamodel" in cfg:
        metamodel = MetaModel.from_config(
            comm,
            cfg,
            tuple(dataset.data for dataset in datasets),
        )
    else:
        if "model" in cfg:
            raise ValueError(
                "No MetaModel defined but Model definition found. This appears to be a legacy configuration! Please update!"
            )
        metamodel = MetaModel(
            comm,
            tuple(),
            tuple(dataset.data for dataset in datasets),
            tuple(),
            tuple(),
            tuple(),
            jnp.zeros(0),
            jnp.zeros(0),
            jnp.zeros(0),
            jnp.zeros(0),
        )
        print_once("No metamodel defined, setting fit, sim, and sub to False")
        cfg["fit"] = False
        cfg["sim"] = False
        cfg["sub"] = False
    if cfg["fit"]:
        check_fit_datasets(cfg, metamodel)
    outdir = get_outdir(cfg, metamodel)
    cfg["outdir"] = outdir

    # Now process
    for dataset in datasets:
        os.makedirs(os.path.join(outdir, dataset.name), exist_ok=True)
        dataset.info["outdir"] = outdir
        comm.barrier()
        dataset.preproc(dataset, cfg, metamodel)
        comm.barrier()
        if dataset.mode == "tod":
            dataset.data.datavec = process_tods(cfg, dataset, metamodel)
        elif dataset.mode == "map":
            # Evaluated here, like the noise kwargs, so it can use the config imports
            sim_noise_kwargs = eval(
                str(cfg["datasets"][dataset.name].get("sim_noise_kwargs", "{}"))
            )
            dataset.data.datavec = process_maps(
                cfg, dataset, metamodel, sim_noise_kwargs
            )
        comm.barrier()
        dataset = jax.block_until_ready(dataset)
        dataset.postproc(dataset, cfg, metamodel)
    metamodel.datasets = tuple(dataset.data for dataset in datasets)

    return datasets, outdir, dset_names, metamodel

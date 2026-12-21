"""
The fit bookkeeping in fitter.py and cfg_loader.py: output dirs and archiving old runs, the order
of the fitting rounds, checkpoints, the default sampler, the noise re-estimate, datasets left out of
the fit, and white noise TOD sims.
"""

from copy import copy
from pathlib import Path
from types import SimpleNamespace

import dill
import jax.numpy as jnp
import jitkasi.noise as jn
import numpy as np
import pytest
from jitkasi.group import Group
from jitkasi.tod import TOD, TODVec
from mpi4py import MPI

from witch import fitter
from witch.cfg_loader import check_fit_datasets
from witch.containers import MetaModel
from witch.objective import null_objective
from witch.utils import NullComm


@pytest.fixture(autouse=True)
def _reset_written(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with no outputs recorded as written by this run."""
    monkeypatch.setattr(fitter, "_written", set())


def _touch(outdir: Path, *rels: str) -> None:
    """Create empty files at the given paths relative to `outdir`."""
    for rel in rels:
        path = outdir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")


def test_archive_old_outputs(tmp_path: Path) -> None:
    """Old fit outputs go to `old_runs/<timestamp>`, this run's files and other outputs stay."""
    # `_ours` returns its argument unchanged and remembers it by absolute path
    ours = str(tmp_path / "results_fit1.dill")
    assert fitter._ours(ours) == ours
    assert ours in fitter._written

    # Only the stale fit outputs are moved
    _touch(
        tmp_path,
        "results_fit0.dill",
        "par_results_fit0.dill",
        "aic.yaml",
        "checkpoints/round_0.pkl",
        "checkpoints/mcmc_step_100.pkl",
        "results_fit1.dill",  # Written by this run
        "residual.fits",  # Not a fit output
    )
    fitter._archive_old_outputs(str(tmp_path))
    (archive,) = (tmp_path / "old_runs").iterdir()
    moved = sorted(
        p.relative_to(archive).as_posix() for p in archive.rglob("*") if p.is_file()
    )
    assert moved == [
        "aic.yaml",
        "checkpoints/mcmc_step_100.pkl",
        "checkpoints/round_0.pkl",
        "par_results_fit0.dill",
        "results_fit0.dill",
    ]
    assert (tmp_path / "results_fit1.dill").exists()
    assert (tmp_path / "residual.fits").exists()
    assert not (tmp_path / "results_fit0.dill").exists()

    # With no leftover outputs no `old_runs` directory is made
    clean = tmp_path / "clean"
    _touch(clean, "residual.fits")
    fitter._archive_old_outputs(str(clean))
    assert not (clean / "old_runs").exists()


def test_outdir_separates_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fits to different datasets get different output directories."""
    monkeypatch.setenv("WITCH_OUTROOT", str(tmp_path))
    dirs = []
    for dsets in (["mustang2"], ["mustang2", "act"]):
        cfg = {
            "name": "x",
            "paths": {"outroot": "", "subdir": "s"},
            "datasets": dict.fromkeys(dsets),
            "sub": True,
            "fit": True,
            "sim": False,
        }
        dirs.append(fitter.get_outdir(cfg, None))
    assert dirs[0] != dirs[1]
    assert "mustang2+act" in dirs[1]


def test_round_masks_restores_the_current_round() -> None:
    """`_round_masks` reads the free parameters of every round and goes back to the round it was on."""
    per_round = [
        np.array([True, False]),
        np.array([True, False]),
        np.array([False, True]),
    ]

    class Stub:
        n_rounds = 3
        cur_round = 1
        to_fit = per_round[1]

        def set_round(self, r: int) -> "Stub":
            self.cur_round = r
            self.to_fit = per_round[r]
            return self

    stub = Stub()
    masks = fitter._round_masks(stub)
    assert all(np.array_equal(a, b) for a, b in zip(masks, per_round, strict=True))
    assert stub.cur_round == 1


# Blocks of rounds as (free parameter mask, number of rounds), then
# (round that finished, converged rounds in a row, the next round), with 2 converged rounds
# in a row ending a block
NEXT_ROUND = {
    # Unconverged rounds run one after the other until the rounds run out
    "no convergence": (
        [((True, False), 4)],
        [(0, 0, 1), (1, 0, 2), (2, 0, 3), (3, 0, None)],
    ),
    # With one block, converging ends the fit and skips the remaining rounds
    "one block converges": ([((True, False), 5)], [(2, 2, None), (2, 1, 3)]),
    # A converged block skips its remaining rounds and goes to the first round of the next block
    "next block": (
        [((True, False), 3), ((False, True), 2), ((True, True), 2)],
        [(1, 2, 3), (3, 2, 5), (5, 2, None)],
    ),
    # A block that never converges hands over to the next block when its rounds end
    "out of rounds": (
        [((True, False), 2), ((False, True), 2)],
        [(1, 0, 2), (3, 0, None)],
    ),
    # Only consecutive rounds with the same free parameters form a block
    "block comes back": (
        [((True, False), 2), ((False, True), 1), ((True, False), 2)],
        [(0, 2, 2), (2, 2, 3)],
    ),
}


@pytest.mark.parametrize("case", list(NEXT_ROUND))
def test_next_round(case: str) -> None:
    """`_next_round` runs every round of a block until it converges, then moves to the next block."""
    blocks, steps = NEXT_ROUND[case]
    masks = [np.array(mask) for mask, n in blocks for _ in range(n)]
    for r, n_converged, expected in steps:
        assert fitter._next_round(masks, r, n_converged, 2) == expected


def _filtered(metamodel) -> list[np.ndarray]:
    """The noise filter of every group applied to its own data."""
    return [
        np.asarray(d)
        for dataset in metamodel.datasets
        for group in dataset.datavec
        for d in group.apply_noise()
    ]


def test_reestimate_noise_subtracts_the_given_signal(tod_metamodel) -> None:
    """The noise is estimated with the `signal` metamodel removed, by default the metamodel's own."""
    mm = tod_metamodel()

    # Passing the metamodel itself is the default
    own = _filtered(fitter._reestimate_noise(mm))
    same = _filtered(fitter._reestimate_noise(mm, signal=mm))
    for a, b in zip(own, same, strict=True):
        np.testing.assert_array_equal(a, b)

    # A different signal model, e.g. the parametric fit for the non-parametric rounds
    other = copy(mm).update(mm.parameters * 3.0, mm.errs, mm.cov, mm.chisq)
    with_other = _filtered(fitter._reestimate_noise(mm, signal=other))
    of_other = _filtered(fitter._reestimate_noise(other))
    for a, b, c in zip(own, with_other, of_other, strict=True):
        np.testing.assert_array_equal(b, c)
        assert not np.allclose(a, b)


class _Saved:
    """Metamodel stand-in that saves itself and the checkpoint state like `MetaModel.save`."""

    def save(self, path: str, state: dict) -> None:
        with open(path, "wb") as f:
            dill.dump((self, state), f)


def test_checkpoint_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rank 0 saves a checkpoint that reads back as the next round to fit; other ranks write nothing."""
    cfg = {"name": "test_cluster", "constants": {"z": 0.5}}

    # Other ranks don't write
    monkeypatch.setattr(fitter, "comm", SimpleNamespace(Get_rank=lambda: 1))
    path = tmp_path / "round_2.pkl"
    fitter._save_checkpoint(str(path), _Saved(), cfg, stage="mcmc", round_num=2)
    assert not path.exists()

    # Rank 0 writes the metamodel with the config, stage, round and step
    monkeypatch.setattr(fitter, "comm", SimpleNamespace(Get_rank=lambda: 0))
    fitter._save_checkpoint(
        str(path), _Saved(), cfg, stage="mcmc", round_num=2, step_num=500
    )
    with open(path, "rb") as f:
        _, state = dill.load(f)
    assert state == {"cfg": cfg, "stage": "mcmc", "round": 2, "step": 500}

    # Reading it resumes from the round after the saved one
    metamodel, start_round, stage, read_cfg = fitter._read_checkpoint(str(path))
    assert isinstance(metamodel, _Saved)
    assert (start_round, stage, read_cfg) == (3, "mcmc", cfg)


def test_resume_from_checkpoint(
    tod_metamodel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    `load_progress` resumes the LM rounds after the checkpointed round, with its parameters and
    this run's data: -1 takes the latest round of the same kind of fit, N takes round N, a missing
    round starts over, and a checkpoint of another model is refused.
    """
    n_rounds = 12
    fitted = []  # (round, parameters at its start) of every round fit

    def fit_round(cfg, metamodel, r, nonpara=False, noise_signal=None):
        """Record the round, leave the parameters alone and report it unconverged."""
        fitted.append((r, np.array(metamodel.parameters)))
        return metamodel, 2, 1.0

    # Only the round bookkeeping runs: no fitting, objective, AIC refit or saved results
    monkeypatch.setattr(fitter, "_run_fit", fit_round)
    monkeypatch.setattr(
        fitter, "joint_objective", lambda mm, **kwargs: (jnp.asarray(0.0), None, None)
    )
    monkeypatch.setattr(fitter, "aic_refit", lambda cfg, mm, *args: mm)
    monkeypatch.setattr(fitter, "_save_model", lambda *args: None)

    def checkpoint(outdir: Path, name: str, round_num: int, scale: float, **kwargs):
        """Save a fit of the TOD metamodel with its parameters times `scale` as `name`."""
        mm = tod_metamodel(n_rounds=n_rounds, **kwargs)
        mm = mm.update(mm.parameters * scale, mm.errs, mm.cov, mm.chisq)
        (outdir / "checkpoints").mkdir(parents=True, exist_ok=True)
        path = str(outdir / "checkpoints" / name)
        fitter._save_checkpoint(path, mm, {}, stage="fit_round", round_num=round_num)
        return np.array(mm.parameters)

    def resume(outdir: Path, load_progress: int, nonpara: bool = False):
        """Run fit_loop on a fresh metamodel with `load_progress`."""
        fitted.clear()
        # The checkpoints are from an earlier run, not written by this one
        fitter._written.clear()
        fresh = tod_metamodel(n_rounds=n_rounds)
        cfg = {
            "outdir": str(outdir),
            "sim": False,
            "load_progress": load_progress,
            "fitting": {},
        }
        return fresh, fitter.fit_loop(fresh, cfg, MPI.COMM_WORLD, nonpara=nonpara)

    # -1 takes round 10 over round 2 (by number, not as text), and over round 11 of the
    # non-parametric fit, then fits the one round left
    outdir = tmp_path / "latest"
    checkpoint(outdir, "round_2.pkl", 2, 2.0)
    round_10 = checkpoint(outdir, "round_10.pkl", 10, 3.0)
    nonpara_11 = checkpoint(outdir, "round_11_nonpara.pkl", 11, 4.0)
    resume(outdir, -1)
    assert [r for r, _ in fitted] == [11]
    np.testing.assert_array_equal(fitted[0][1], round_10)

    # The non-parametric fit only resumes from its own checkpoints
    _, resumed = resume(outdir, -1, nonpara=True)
    assert fitted == []
    np.testing.assert_array_equal(resumed.parameters, nonpara_11)

    # N resumes after round N with its parameters, keeping this run's datasets
    outdir = tmp_path / "round"
    round_2 = checkpoint(outdir, "round_2.pkl", 2, 2.0)
    fresh, resumed = resume(outdir, 2)
    assert [r for r, _ in fitted] == list(range(3, n_rounds))
    np.testing.assert_array_equal(fitted[0][1], round_2)
    assert resumed.datasets is fresh.datasets

    # A missing round starts from round 0 with the starting parameters, and archives the
    # old checkpoints
    outdir = tmp_path / "missing"
    checkpoint(outdir, "round_2.pkl", 2, 2.0)
    fresh, _ = resume(outdir, 5)
    assert [r for r, _ in fitted] == list(range(n_rounds))
    np.testing.assert_array_equal(
        fitted[0][1], np.array(tod_metamodel(n_rounds=n_rounds).parameters)
    )
    assert list((outdir / "old_runs").rglob("round_2.pkl"))

    # A checkpoint of a model on another grid is refused
    outdir = tmp_path / "incompatible"
    checkpoint(outdir, "round_2.pkl", 2, 2.0, r_map=40.0)
    with pytest.raises(ValueError, match="incompatible"):
        resume(outdir, 2)


def test_mcmc_method(
    tod_metamodel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `mcmc` block samples with Metropolis-Hastings unless told otherwise, unknown samplers are refused."""
    cfg = {
        "outdir": str(tmp_path),
        "mcmc": {
            "num_steps": 20,
            "num_chains": 2,
        },
    }
    # The results files need the whole config, only the samples are checked here
    monkeypatch.setattr(fitter, "_save_model", lambda *args, **kwargs: None)

    # With no method the samples are MH's: only MH saves its separate chains, here 2 of 20 steps in 4 parameters
    fitter._run_mcmc(cfg, tod_metamodel(comm=MPI.COMM_WORLD))
    samples = np.load(tmp_path / "samples_mcmc.npz")
    assert samples["chains"].shape == (2, 20, 4)

    # A sampler that doesn't exist is an error, not the default
    cfg["mcmc"]["method"] = "gibbs"
    with pytest.raises(ValueError, match="gibbs"):
        fitter._run_mcmc(cfg, tod_metamodel(comm=MPI.COMM_WORLD))


def test_white_noise_sim_has_the_noise_of_the_data():
    """With `wnoise` the simulated TODs have the white noise level of each detector's data."""
    rng = np.random.default_rng(0)
    sigma = np.geomspace(0.1, 10, 10)[:, None]
    data = sigma * rng.standard_normal((10, 2000))
    tod = TOD(jnp.asarray(data), jnp.zeros_like(data), jnp.zeros_like(data))
    dataset = SimpleNamespace(
        name="test",
        datavec=TODVec([Group([tod])], MPI.COMM_WORLD),
        info={},
        noise_class=jn.NoiseSmoothedSVD,
        noise_args=(),
        noise_kwargs={"fwhm": 10.0},
    )
    metamodel = SimpleNamespace(
        get_dataset_ind=lambda name: 0,
        model_proj=lambda ind, i: jnp.zeros_like(data),
    )

    todvec = fitter.process_tods({"sim": True, "wnoise": True}, dataset, metamodel)

    sim = np.asarray(next(todvec.iter_data()).data)
    assert not np.allclose(sim, data)
    np.testing.assert_allclose(np.std(sim / sigma), 1, rtol=0.05)


def test_null_objective_is_zero():
    """The objective of a dataset left out of the fit adds nothing, with the shapes joint_objective sums."""
    npar = 4
    metamodel = MetaModel(
        NullComm(),
        (),
        (),
        (),
        (),
        (),
        jnp.ones(npar),
        jnp.zeros(npar),
        jnp.zeros((npar, npar)),
        jnp.asarray(0.0),
    )
    chisq, grad, curve = null_objective(metamodel, 0)
    assert float(chisq) == 0.0
    np.testing.assert_array_equal(grad, np.zeros(npar))
    np.testing.assert_array_equal(curve, np.zeros((npar, npar)))


def _model(name: str, pars: list[tuple[str, str]]) -> SimpleNamespace:
    """
    A stub model with the parameter bookkeeping check_fit_datasets reads.

    Parameters
    ----------
    name : str
        Model name.
    pars : list[tuple[str, str]]
        (structure, parameter) names.

    Returns
    -------
    SimpleNamespace
        With `name`, `par_struct_names` and `par_names`.
    """
    return SimpleNamespace(
        name=name,
        par_struct_names=[s for s, _ in pars],
        par_names=[p for _, p in pars],
    )


def _setup(
    act_fit: bool, act_amp_free: bool, m2_fit: bool = True
) -> tuple[dict, SimpleNamespace]:
    """
    Config and stub metamodel shaped like the MOOJ1142 joint config: the cluster model in both datasets, an M2 and
    an ACT point source, the ACT one's position tied to the M2 one's.

    Parameters
    ----------
    act_fit : bool
        datasets.act.fit.
    act_amp_free : bool
        Whether the ACT point source amplitude is free.
    m2_fit : bool, default: True
        datasets.mustang2.fit.

    Returns
    -------
    cfg : dict
        The config.
    metamodel : SimpleNamespace
        Stub with `models`, `parameter_map` and `to_fit_ever`.
    """
    cfg = {
        "datasets": {
            "mustang2": {"fit": m2_fit},
            "act": {"fit": act_fit},
        },
        "metamodel": {
            "models": ["cluster_model", "ps_model", "ps_act"],
            "model_map": {
                "mustang2": ["cluster_model", "ps_model"],
                "act": ["cluster_model", "ps_act"],
            },
        },
    }
    models = [
        _model("cluster_model", [("gnfw", "P0"), ("gnfw", "r_s")]),
        _model("ps_model", [("ps", "dx_g"), ("ps", "amp_g")]),
        _model("ps_act", [("ps", "dx_g"), ("ps", "amp_g")]),
    ]
    # metamodel slots: 0 P0, 1 r_s, 2 dx_g (shared by both point sources), 3 M2 amp_g, 4 ACT amp_g
    parameter_map = ((0, 1), (2, 3), (2, 4))
    to_fit = np.array([True, True, True, True, act_amp_free])
    return cfg, SimpleNamespace(
        models=models, parameter_map=parameter_map, to_fit_ever=to_fit
    )


def test_check_fit_datasets():
    """`datasets.<name>.fit: False` is refused when a free parameter is constrained only by the excluded data."""
    # Nothing to check when every dataset is fit
    check_fit_datasets(*_setup(act_fit=True, act_amp_free=True))

    # ACT out of the fit with its amplitude fixed: the tied position is constrained through
    # the M2 point source
    check_fit_datasets(*_setup(act_fit=False, act_amp_free=False))

    # A free parameter only the excluded dataset sees is refused, by its full name
    with pytest.raises(ValueError, match=r"ps_act\.ps\.amp_g") as err:
        check_fit_datasets(*_setup(act_fit=False, act_amp_free=True))
    assert "dx_g" not in str(err.value)

    # Leaving every dataset out of the fit is refused
    with pytest.raises(ValueError, match="Every dataset"):
        check_fit_datasets(*_setup(act_fit=False, act_amp_free=False, m2_fit=False))

"""
Tests for the non-parametric model (a power law between nodes): the profile against its
definition, its ends, gradients against finite differences, the radial binning used to
convert parametric models, and the conversion itself.
"""

from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from witch import core, grid, structure
from witch import utils as wu
from witch.containers import MetaModel, Model, Parameter
from witch.containers.metamodel import _compute_par_map_and_pars
from witch.fitter import _fit_names, _to_nonpara
from witch.grid import transform_grid
from witch.nonparametric import get_rbins, para_to_non_para
from witch.powerlaw import broken_power, profile_to_broken_power
from witch.utils import NullComm

# (rbins, logp, dx, dy, dz)
CASES = {
    "moo1142": (
        [10.0, 30.0, 60.0, 120.0, 180.0],
        [0.7, 0.4, -0.3, -1.4, -2.2],
        3.3,
        -2.7,
        4.0,
    ),
    "compact": ([5.0, 10.0, 25.0, 50.0], [1.2, 1.0, 0.2, -0.8], 1.5, -2.0, 3.0),
    "two_nodes": ([20.0, 40.0], [0.0, -0.9], 1.0, 2.0, 0.0),
}


def _reference(r, rbins, logp):
    """
    `powerlaw.broken_power` written out radius by radius from its definition.

    Parameters
    ----------
    r, rbins, logp
        See `powerlaw.broken_power`.

    Returns
    -------
    profile : np.ndarray
        The profile at `r`.
    """
    r, rbins, logp = (np.asarray(a, dtype=float) for a in (r, rbins, logp))
    lr, out = np.log10(rbins), np.empty(r.size)
    for j, rj in enumerate(r.ravel()):
        # The power law through nodes k and k + 1, also used beyond either end
        k = int(
            np.clip(np.searchsorted(rbins, rj, side="right") - 1, 0, len(rbins) - 2)
        )
        slope = (logp[k + 1] - logp[k]) / (lr[k + 1] - lr[k])
        out[j] = 10 ** (logp[k] + slope * (np.log10(max(rj, 1e-6 * rbins[0])) - lr[k]))
    return out.reshape(r.shape)


def _args(name):
    """
    Get the `nonpara_power` arguments for a case as jax arrays and floats.

    Parameters
    ----------
    name : str
        Key of `CASES`.

    Returns
    -------
    args : list
        `(rbins, logp, dx, dy, dz)`.
    """
    rbins, logp, *scalars = CASES[name]
    return [jnp.array(rbins), jnp.array(logp)] + scalars


def _line(r):
    """
    A grid that is a line of radii along x, centered on the origin.

    Parameters
    ----------
    r : ArrayLike
        Radii.

    Returns
    -------
    xyz : tuple
        The grid, see `containers.Model.xyz`.
    """
    zero = jnp.zeros((1, 1, 1))
    return (jnp.asarray(r, dtype=float)[:, None, None], zero, zero, 0.0, 0.0)


@pytest.mark.parametrize("name", list(CASES))
def test_nonpara_power_matches_definition(name):
    """
    The profile follows its definition from inside the first node to beyond the last one,
    on a grid offset from the cluster center as well.
    """
    rbins, logp, dx, dy, dz = _args(name)
    r = np.geomspace(0.3, 2000.0, 500)
    prof = structure.nonpara_power(rbins, logp, 0.0, 0.0, 0.0, _line(r)).ravel()
    np.testing.assert_allclose(prof, _reference(r, rbins, logp), rtol=1e-12)
    xyz = grid.make_grid(30.0, 2.0, 2.0, 2.0, 206.8 * 3600, -11.8 * 3600)
    x, y, z, *_ = transform_grid(dx, dy, dz, 1.0, 1.0, 1.0, 0.0, xyz)
    rad = jnp.sqrt(x**2 + y**2 + z**2)
    np.testing.assert_allclose(
        structure.nonpara_power(rbins, logp, dx, dy, dz, xyz),
        _reference(np.broadcast_to(rad, (30, 30, 30)), rbins, logp),
        rtol=1e-12,
    )


def test_broken_power_nodes_and_ends():
    """
    The profile goes through every node, is continuous across them, positive everywhere
    and goes to 0 far out, and is the same on any grid.
    """
    rbins, logp, *_ = _args("moo1142")
    np.testing.assert_allclose(broken_power(rbins, rbins, logp), 10**logp, rtol=1e-12)
    eps = 1e-9
    np.testing.assert_allclose(
        broken_power(rbins - eps, rbins, logp),
        broken_power(rbins + eps, rbins, logp),
        rtol=1e-8,
    )
    r = jnp.array([0.0, 1e-3, 5.0, 45.0, 150.0, 400.0, 1e5])
    prof = broken_power(r, rbins, logp)
    assert jnp.all(prof > 0) and jnp.all(jnp.isfinite(prof))
    assert prof[-1] < 1e-6 * prof[2]
    for r_map in (60.0, 200.0):
        xyz = grid.make_grid(r_map, 5.0, 5.0, 5.0, 0.0, 0.0)
        x, y, z, *_ = transform_grid(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, xyz)
        rad = jnp.sqrt(x**2 + y**2 + z**2)
        np.testing.assert_allclose(
            structure.nonpara_power(rbins, logp, 0.0, 0.0, 0.0, xyz),
            broken_power(rad, rbins, logp),
            rtol=1e-12,
        )


def test_broken_power_needs_decaying_tail():
    """
    A last power law that doesn't fall would not go to 0 at infinity: the profile is NaN
    so a fit rejects the step.
    """
    rbins, logp, *_ = _args("compact")
    r = jnp.linspace(1.0, 100.0, 50)
    for last in (logp[-2], logp[-2] + 0.5):
        assert jnp.all(jnp.isnan(broken_power(r, rbins, logp.at[-1].set(last))))
    assert jnp.all(jnp.isfinite(broken_power(r, rbins, logp)))


def _model(name, xyz, fast):
    """
    Wrap `core.model` for a single `nonpara_power` structure as a function of its flat
    parameters.

    Parameters
    ----------
    name : str
        Key of `CASES`.
    xyz : tuple
        Grid to evaluate on.
    fast : bool
        Whether to use the 1D LOS table.

    Returns
    -------
    f : Callable
        Maps the flat parameter vector to the projected model.
    pars : jax.Array
        The flat parameter vector of the case.
    """
    rbins, logp, *scalars = CASES[name]
    n_structs = tuple(int(s == "nonpara_power") for s in core.ORDER)
    n_rbins = tuple(len(rbins) * int(s == "nonpara_power") for s in core.ORDER)
    pars = jnp.array(rbins + logp + scalars, dtype=float)

    def f(p):
        old = core.FAST_LOS
        core.FAST_LOS = fast
        try:
            return core.model.__wrapped__(xyz, n_structs, n_rbins, 1.0, (True,) * 4, *p)
        finally:
            core.FAST_LOS = old

    return f, pars


# Every node has to be inside the grid, a node further out only sets the profile there.
# The LOS table's radial nodes move with dx and dy but are held fixed in the gradient (it
# would only differentiate the interpolation error), so finite differences see the change
# of the interpolation error too: largest at a node, where the slope breaks.
@pytest.mark.parametrize("name", ["compact", "two_nodes"])
@pytest.mark.parametrize("fast, tol", [(False, 1e-4), (True, 1e-3)])
def test_nonpara_grad_finite_difference(name, fast, tol):
    xyz = grid.make_grid(60.0, 1.0, 1.0, 1.0, 206.8 * 3600, -11.8 * 3600)
    f, pars = _model(name, xyz, fast)
    nb = len(CASES[name][0])
    # logp, dx and dy, the nodes are not fit
    idx = list(range(nb, 2 * nb)) + [2 * nb, 2 * nb + 1]
    jac = jax.jit(jax.jacfwd(f))(pars)
    for i in idx:
        h = 1e-6 * max(abs(float(pars[i])), 1.0)
        fd = (f(pars.at[i].add(h)) - f(pars.at[i].add(-h))) / (2 * h)
        err = jnp.linalg.norm(jac[..., i] - fd) / jnp.linalg.norm(fd)
        assert err < tol, f"parameter {i}: {err}"


def _old_bin_map(data, pixsize):
    """
    The pixel loop `utils.bin_map` used before vectorizing, kept as a reference.

    Parameters
    ----------
    data : np.ndarray
        Map to bin.
    pixsize : float
        Pixel size.

    Returns
    -------
    rs, bin1d, var1d
        See `utils.bin_map`.
    """
    x = np.linspace(
        -data.shape[1] / 2 * pixsize, data.shape[1] / 2 * pixsize, data.shape[1]
    )
    y = np.linspace(
        -data.shape[0] / 2 * pixsize, data.shape[0] / 2 * pixsize, data.shape[0]
    )
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)
    rs = np.append(np.arange(0, np.amax(R), pixsize), 999999)
    bin1d = np.zeros(len(rs) - 1)
    var1d = np.zeros(len(rs) - 1)
    for k in range(len(rs) - 1):
        pixels = [
            data[i, j]
            for i in range(len(y))
            for j in range(len(x))
            if rs[k] < R[i, j] <= rs[k + 1]
        ]
        if len(pixels):
            bin1d[k] = np.mean(pixels)
            var1d[k] = np.var(pixels)
    return rs[:-1], bin1d, var1d


@pytest.mark.parametrize("shape", [(40, 40), (31, 46)])
def test_bin_map_matches_loop(shape):
    data = np.random.default_rng(1).normal(size=shape)
    for new, ref in zip(wu.bin_map(data, 2.0), _old_bin_map(data, 2.0)):
        np.testing.assert_allclose(new, ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    "rbins, tol",
    [((20, 40, 60, 80, 100, 120, 140, 160, 180), 0.04), ((30, 90, 150), 0.18)],
)
def test_profile_to_broken_power_follows_a10(rbins, tol):
    """
    The conversion goes through the profile at the nodes and follows it in between, to
    within a few percent for 20" spacing.
    """
    r = np.geomspace(0.5, 400.0, 2000)
    prof = np.asarray(
        structure.a10(0, 0, 0, 0, 8.4, 1.18, 1.5e15, 0.31, 1.55, 5.49, 0.97, _line(r))
    ).ravel()
    rbins = jnp.array(rbins, dtype=float)
    logp = profile_to_broken_power(r, prof, rbins)
    np.testing.assert_allclose(10**logp, np.interp(rbins, r, prof), rtol=1e-4)
    est = np.asarray(broken_power(jnp.array(r), rbins, jnp.array(logp)))
    between = (r >= rbins[0]) & (r <= rbins[-1])
    assert np.max(np.abs(est[between] / prof[between] - 1)) < tol
    with pytest.raises(ValueError):
        profile_to_broken_power(r, prof, [10.0, 500.0])


def _parametric(n_rounds: int = 1) -> tuple[list[Model], dict, dict]:
    """
    A small a10 cluster and gaussian point source tied by their centers, like
    `unit_tests/non_para.yaml`.

    Parameters
    ----------
    n_rounds : int, default: 1
        Number of fitting rounds.

    Returns
    -------
    models : list[Model]
        The cluster and point source models.
    mm_cfg : dict
        Metamodel config with the parameter map.
    cfg : dict
        The config the models are made from.
    """
    a10 = dict(
        zip(["dx_1", "dy_1", "dz_1", "theta", "P0", "c500"], [0, 0, 0, 0, 8.4, 1.18])
    )
    a10 |= {"m500": 1.5e15, "gamma": 0.31, "alpha": 1.55, "beta": 5.49, "z": 0.97}
    gauss = {"dx_g": 0.0, "dy_g": 0.0, "sigma": 4.0, "amp_g": 2e-3}
    fit = ("m500", "amp_g")

    def struct(kind, pars):
        return {
            "structure": kind,
            "parameters": {
                k: {"value": v, "to_fit": k in fit} for k, v in pars.items()
            },
        }

    cfg = {
        "n_rounds": n_rounds,
        "coords": {"r_map": 60.0, "dr": 2.0, "x0": 0.0, "y0": 0.0},
        "cluster": {"structures": {"a10": struct("a10", a10)}},
        "ps": {"structures": {"gauss": struct("gaussian", gauss)}},
    }
    models = [Model.from_cfg(cfg, n, generate_name=False) for n in ("cluster", "ps")]
    mm_cfg = {
        "parameter_map": [
            ["cluster.a10.dx_1", "ps.gauss.dx_g"],
            ["cluster.a10.dy_1", "ps.gauss.dy_g"],
        ]
    }
    return models, mm_cfg, cfg


def test_metamodel_update_gives_square_cov_blocks():
    """
    Each model gets its own block of the metamodel covariance. It used to get its rows
    only, which broke rebuilding a metamodel from the models (as the conversion does).
    """
    models, mm_cfg, _ = _parametric()
    par_map, pars, errs, cov = _compute_par_map_and_pars(mm_cfg, models)
    metamodel = MetaModel(
        NullComm(), tuple(models), (), par_map, (), (), pars, errs, cov, jnp.array(0.0)
    )
    full = jnp.arange(len(pars) ** 2, dtype=float).reshape(len(pars), len(pars))
    metamodel = metamodel.update(pars, errs, full, jnp.array(0.0))
    for model, pm in zip(metamodel.models, par_map):
        np.testing.assert_array_equal(model.cov, full[np.ix_(pm, pm)])
    _compute_par_map_and_pars(mm_cfg, metamodel.models)


def test_para_to_non_para_unties_replaced_structure():
    """
    Converting a model drops the parameter map entries of the structure it replaces,
    which used to leave the metamodel referencing parameters that no longer exist.
    """
    models, mm_cfg, _ = _parametric()
    with pytest.warns(UserWarning):  # m500 was never fit so the bins are the default
        converted = para_to_non_para(
            models[0], 1, ["a10"], 50.0, 0, ["m500"], (0, 10, 20, 40), mm_cfg
        )
    assert mm_cfg["parameter_map"] == []
    assert converted.structures[0].structure == "nonpara_power"
    _compute_par_map_and_pars(mm_cfg, (converted, models[1]))
    assert jnp.all(jnp.isfinite(converted.model))


@pytest.mark.parametrize(
    "width, expected",
    [(10.0, np.arange(0.0, 181.0, 10.0)), (20.0, np.arange(0.0, 181.0, 20.0))],
)
def test_get_rbins_width(width, expected):
    """
    At high significance the bins are `width` wide out to `rmax`.
    """
    par = Parameter(
        "m500", (True,), np.array([1.46e15]), np.array([1.19e13]), np.array([0, np.inf])
    )
    model = SimpleNamespace(structures=[SimpleNamespace(parameters=[par])])
    rbins = get_rbins(model, 180.0, 0, ["m500"], (0,), width)
    np.testing.assert_allclose(rbins, expected)


def test_para_to_non_para_explicit_rbins():
    """
    Explicit bin edges replace the ones from `get_rbins`.
    """
    models, mm_cfg, _ = _parametric()
    convert = partial(para_to_non_para, models[0], 1, ["a10"], 50.0, 0, ["m500"], (0,))
    converted = convert(mm_cfg, rbins=(0, 15, 30))
    pars = {p.name: p for p in converted.structures[0].parameters}
    # The edge at 0 becomes a node halfway to the next edge
    np.testing.assert_allclose(pars["rbins"].val, [7.5, 15.0, 30.0])
    assert len(pars["logp"].val) == 3
    with pytest.raises(ValueError):  # One node has no slope
        convert(mm_cfg, rbins=(25,))


def test_to_nonpara_builds_fresh_metamodel():
    """
    The nonparametric metamodel used to be a copy of the parametric one, which kept its
    cached parameter names, priors and rounds, and shared the parameters of the models that
    are not converted. Here the nonparametric fit also has more rounds than the parametric one.
    """
    models, mm_cfg, cfg = _parametric(n_rounds=2)
    par_map, pars, errs, cov = _compute_par_map_and_pars(mm_cfg, models)
    para = MetaModel(
        NullComm(), tuple(models), (), par_map, (), (), pars, errs, cov, jnp.array(0.0)
    )
    _ = para.par_names, para.priors, para.n_rounds, para.to_fit_ever  # Fill the caches
    cfg |= {"metamodel": mm_cfg, "nonpara": {"convert": True, "n_rounds": 4}}
    cfg["cluster"]["nonpara"] = {
        "to_copy": ["a10"],
        "sig_params": ["m500"],
        "rmax": 50.0,
        "default": (0, 10, 20, 40),
    }
    with pytest.warns(UserWarning):  # m500 was never fit so the bins are the default
        nonpara = _to_nonpara(para, cfg)

    npar = len(nonpara.parameters)
    assert len(nonpara.par_names) == len(nonpara.priors[0]) == npar
    assert int(nonpara.n_rounds) == 4
    assert nonpara.models[0].structures[0].structure == "nonpara_power"
    nonpara.set_round(3)
    fit = {n.split(".")[-1] for n in np.array(nonpara.par_names)[nonpara.to_fit_idx]}
    assert fit == {f"logp_{i}" for i in range(4)} | {"amp_g"}
    # Nodes are named once in the output path, parametric names are as they were
    assert _fit_names(nonpara) == ["logp", "amp_g"]
    fit_ever = np.array(para.to_fit_ever)
    assert _fit_names(para) == list(np.array(para.par_names)[fit_ever])
    # The point source model is not converted but its parameters are not shared
    old_amp_g = para.models[1].structures[0].parameters[3]
    assert nonpara.models[1].structures[0].parameters[3] is not old_amp_g

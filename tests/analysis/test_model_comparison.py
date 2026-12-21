"""
`witch.model_comparison`: nesting and comparability checks, chain diagnostics, KS tests and the
AIC for comparing fits, and the helpers that check the datasets of a joint fit are consistent.
"""

from copy import deepcopy

import numpy as np
import pytest
from scipy import stats

from witch.model_comparison import (
    ChainQualityError,
    ComparabilityError,
    NestingError,
    Run,
    aic_chisqs,
    aic_table,
    chain_diagnostics,
    check_comparable,
    check_nested,
    chisq_order_warnings,
    ess,
    is_nested,
    ks_compare,
    n_eff,
    nested_pairs,
    order_nested,
    profile_linear,
    q_dmap,
    rhat,
    sort_comparable,
)

NAMES = ["m.gnfw.P0", "m.gnfw.r_s", "m.gnfw.alpha", "ps.g.amp"]
CFG = {
    "name": "MOOJ1142",
    "sim": False,
    "coords": {"r_map": "3.0*60", "dr": 1.0},
    "datasets": {"mustang2": {"ntods": 106}},
    "paths": {"tods": "MOOJ1142", "subdir": "a"},
}


def _run(label, free, values=(1.0, 4.33, 2.26, 1e-3), cfg=CFG, nstep=4000, seed=0):
    """A synthetic run with independent gaussian chains for the free parameters."""
    free = np.array(free, dtype=bool)
    rng = np.random.default_rng(seed)
    chains = rng.normal(size=(4, nstep, int(free.sum())))
    return Run(
        label,
        f"/fake/{label}",
        deepcopy(cfg),
        list(NAMES),
        {"m.gnfw": "gnfw_rs", "ps.g": "gaussian"},
        np.array(values, dtype=float),
        np.array([[0.01, 4.0], [1.0, 50.0], [0.1, 10.0], [0.0, 1.0]]),
        free,
        chains,
        ((0, 1, 2), (3,)),
    )


# (free in the smaller run, free in the bigger run, bigger run's values, bigger run's config, error)
NOT_NESTED = [
    ([1, 1, 0, 1], [1, 0, 1, 1], None, None, "free in the smaller model only"),
    ([1, 1, 0, 1], [1, 1, 0, 1], None, None, "same parameters"),
    ([1, 0, 0, 1], [1, 1, 0, 1], (1.0, 4.33, 2.5, 1e-3), None, "fixed values differ"),
    (
        [1, 0, 0, 1],
        [1, 1, 0, 1],
        None,
        {"datasets": {"mustang2": {"ntods": 10}}},
        "datasets.mustang2.ntods",
    ),
    (
        [1, 0, 0, 1],
        [1, 1, 0, 1],
        None,
        {"coords": {"r_map": "7.0*60", "dr": 1.0}},
        "coords.r_map",
    ),
]


def test_check_nested():
    """A run is nested in another when its free parameters are a strict subset and all else matches."""
    # The extra parameters of the bigger run are returned
    small = _run("fixed", [1, 0, 0, 1])
    assert check_nested(small, _run("free", [1, 1, 0, 1])) == ["m.gnfw.r_s"]

    # Their output paths may differ
    cfg = deepcopy(CFG)
    cfg["paths"]["subdir"] = "b"
    check_nested(small, _run("free", [1, 1, 0, 1], cfg=cfg))

    # Different free parameters, fixed values, data or grid are refused
    for small_free, big_free, big_values, big_cfg, match in NOT_NESTED:
        cfg = deepcopy(CFG)
        cfg.update(big_cfg or {})
        values = {"values": big_values} if big_values else {}
        big = _run("big", big_free, cfg=cfg, **values)
        with pytest.raises(NestingError, match=match):
            check_nested(_run("small", small_free), big)

    # A fixed value outside the bigger run's prior is refused
    values = (1.0, 60.0, 2.26, 1e-3)
    with pytest.raises(NestingError, match="outside the larger model's priors"):
        check_nested(
            _run("small", [1, 0, 0, 1], values=values),
            _run("big", [1, 1, 0, 1], values=values),
        )

    # So are different structures
    big = _run("big", [1, 1, 0, 1])
    big.structures = {"m.gnfw": "a10", "ps.g": "gaussian"}
    with pytest.raises(NestingError, match="structures"):
        check_nested(_run("small", [1, 0, 0, 1]), big)


def test_check_comparable():
    """Runs with the same number of free parameters are comparable but not nested, if their data and fixed values match."""
    # Same k, different free parameters: comparable, nested neither way
    rs, alpha = _run("rs", [1, 1, 0, 1]), _run("alpha", [1, 0, 1, 1])
    check_comparable(rs, alpha)
    assert not is_nested(rs, alpha) and not is_nested(alpha, rs)
    with pytest.raises(NestingError):
        check_nested(rs, alpha)

    # Different data is refused
    cfg = deepcopy(CFG)
    cfg["datasets"]["mustang2"]["ntods"] = 10
    with pytest.raises(ComparabilityError, match="ntods"):
        check_comparable(rs, _run("alpha", [1, 0, 1, 1], cfg=cfg))

    # Different fixed values are refused
    with pytest.raises(ComparabilityError, match="fixed values differ"):
        check_comparable(
            _run("a", [1, 1, 0, 1]),
            _run("b", [1, 1, 0, 1], values=(1.0, 4.33, 2.5, 1e-3)),
        )


def test_ordering():
    """Runs are sorted from the fewest free parameters, and pairs are formed only from nested runs."""
    # A chain of nested runs is sorted and every pair checked
    runs = [
        _run("all", [1, 1, 1, 1]),
        _run("fixed", [1, 0, 0, 1]),
        _run("rs", [1, 1, 0, 1]),
    ]
    assert [r.label for r in order_nested(runs)] == ["fixed", "rs", "all"]

    # Adding a run that isn't nested with "rs" breaks the chain
    runs.append(_run("alpha", [1, 0, 1, 1]))
    with pytest.raises(NestingError):
        order_nested(runs)

    # nested_pairs skips the pairs that aren't nested
    assert next(r.label for r in sort_comparable(runs)) == "fixed"
    pairs = {(s.label, b.label) for s, b in nested_pairs(runs)}
    assert pairs == {
        ("fixed", "alpha"),
        ("fixed", "rs"),
        ("fixed", "all"),
        ("alpha", "all"),
        ("rs", "all"),
    }


def test_chain_diagnostics():
    """ESS of independent samples is their number, and R-hat flags chains that disagree."""
    # 4 x 5000 independent samples have an ESS of ~20000
    chains = np.random.default_rng(1).normal(size=(4, 5000))
    assert 0.8 * 20000 < ess(chains) < 1.2 * 20000

    # R-hat is ~1 for agreeing chains and large when each is centred somewhere else
    rng = np.random.default_rng(3)
    good = rng.normal(size=(4, 4000))
    assert rhat(good) < 1.01
    bad = good + np.arange(4)[:, None]
    assert rhat(bad) > 1.5

    # chain_diagnostics reports every free parameter of a run
    rows = chain_diagnostics(_run("rs", [1, 1, 0, 1]))
    assert [r["parameter"] for r in rows] == ["m.gnfw.P0", "m.gnfw.r_s", "ps.g.amp"]
    assert all(r["Rhat"] < 1.01 for r in rows)


def test_ks_compare():
    """The KS test on shared parameters doesn't reject the same distribution, and refuses stuck chains."""
    # Same distribution: shared parameters only, none rejected
    rows = ks_compare(
        _run("fixed", [1, 0, 0, 1], seed=1), _run("free", [1, 1, 0, 1], seed=2)
    )
    assert [r["parameter"] for r in rows] == ["m.gnfw.P0", "ps.g.amp"]
    assert all(r["p"] > 1e-3 for r in rows)

    # Chains that barely move have too few effective samples
    big = _run("free", [1, 1, 0, 1])
    big.chains = np.repeat(big.chains[:, :4], 1000, axis=1)
    with pytest.raises(ChainQualityError, match="ESS"):
        ks_compare(_run("fixed", [1, 0, 0, 1]), big)


def test_aic_table():
    """AIC = chi^2 + 2k with weights, and a worse chi^2 than a run nested in it is flagged."""
    # Nested runs with k = 2 and 3 free parameters
    runs = [_run("fixed", [1, 0, 0, 1]), _run("free", [1, 1, 0, 1])]
    rows = aic_table(runs, [100.0, 90.0])
    assert [r["AIC"] for r in rows] == [104.0, 96.0]
    assert rows[1]["dAIC"] == 0 and rows[0]["dAIC"] == 8.0
    np.testing.assert_allclose(sum(r["weight"] for r in rows), 1.0)
    assert chisq_order_warnings(runs, [100.0, 90.0]) == []
    assert len(chisq_order_warnings(runs, [90.0, 100.0])) == 1

    # With non-nested runs only the nested pairs are checked
    runs = [
        _run("rs", [1, 1, 0, 1]),
        _run("alpha", [1, 0, 1, 1]),
        _run("all", [1, 1, 1, 1]),
    ]
    rows = aic_table(runs, [100.0, 96.0, 95.0])
    assert [r["dAIC"] for r in rows] == [4.0, 0.0, 1.0]
    # rs and alpha aren't nested so rs fitting worse than alpha isn't flagged
    assert chisq_order_warnings(runs, [100.0, 90.0, 85.0]) == []
    # all fitting worse than rs (nested in it) is
    assert len(chisq_order_warnings(runs, [90.0, 100.0, 95.0])) == 1


def test_aic_chisqs_reads_aic_yaml_and_checks_it():
    """The chi^2 come from each run's aic.yaml, which must exist and refit the same parameters."""
    rs, alpha = _run("rs", [1, 1, 0, 1]), _run("alpha", [1, 0, 1, 1])

    # Runs from before aic.yaml need refitting
    with pytest.raises(FileNotFoundError, match="predate"):
        aic_chisqs([rs, alpha])

    def aic(free_idx, start, refit):
        pars = [{"index": i, "refit": 0.0} for i in free_idx]
        return {
            "k": len(free_idx),
            "chisq_start": start,
            "chisq_refit": refit,
            "parameters": pars,
        }

    # The refit chi^2 by default, the starting one on request
    rs.aic = aic([0, 1, 3], 105.0, 100.0)
    alpha.aic = aic([0, 2, 3], 99.0, 96.0)
    assert aic_chisqs([rs, alpha]) == [100.0, 96.0]
    assert aic_chisqs([rs, alpha], "start") == [105.0, 99.0]

    # A refit of other parameters than the run's free ones is refused
    alpha.aic = aic([0, 1, 3], 99.0, 96.0)
    with pytest.raises(ComparabilityError, match="refit parameters"):
        aic_chisqs([rs, alpha])


def _linear_problem(
    a0: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    A two parameter model `m = b * f + a * g` with white noise, evaluated at `(b, a) = (1, a0)`, in the conventions
    of the WITCH objectives (grad = J^T N^-1 r, curve = J^T N^-1 J).

    Parameters
    ----------
    a0 : float
        Value of the linear parameter `a` to evaluate at.

    Returns
    -------
    chisq : float
        Chi-squared at `pars`.
    grad : np.ndarray
        `J^T N^-1 r`.
    curve : np.ndarray
        `J^T N^-1 J`.
    pars : np.ndarray
        `(1, a0)`.
    data : np.ndarray
        The data.
    templates : np.ndarray
        `(2, n)` templates `f` and `g`.
    """
    rng = np.random.default_rng(1)
    templates = rng.normal(size=(2, 200))
    data = templates[0] + 3.0 * templates[1] + rng.normal(size=200)
    pars = np.array([1.0, a0])
    resid = data - pars @ templates
    return (
        float(resid @ resid),
        templates @ resid,
        templates @ templates.T,
        pars,
        data,
        templates,
    )


@pytest.mark.parametrize("a0", [0.0, 2.5, 10.0])
def test_profile_linear(a0: float):
    """One Newton step finds the exact least squares minimum over a linear parameter, from any start, within the prior."""
    chisq, grad, curve, pars, data, templates = _linear_problem(a0)

    # The exact minimum over a: a = g.(d - f) / g.g, with its chi^2
    best_chisq, best = profile_linear(chisq, grad, curve, pars, 1)
    target = data - templates[0]
    exact = float(templates[1] @ target / (templates[1] @ templates[1]))
    assert best == pytest.approx(exact, rel=1e-10)
    assert best_chisq == pytest.approx(
        float(((target - exact * templates[1]) ** 2).sum()), rel=1e-10
    )

    # Nothing on a grid around it does better
    grid = np.linspace(exact - 1, exact + 1, 2001)
    assert (
        ((target - grid[:, None] * templates[1]) ** 2).sum(axis=1) >= best_chisq - 1e-9
    ).all()

    # With the unconstrained minimum (a ~ 3) outside the prior, the bound is returned with its chi^2
    best_chisq, best = profile_linear(chisq, grad, curve, pars, 1, lo=-1.0, hi=1.0)
    assert best == 1.0
    assert best_chisq == pytest.approx(
        float(((data - templates[0] - templates[1]) ** 2).sum())
    )


def test_n_eff():
    """
    A parameter measured far better than its prior counts 1, one the prior dominates about 0,
    one the data don't touch is dropped, one with an infinite prior counts 1, and data as
    constraining as the prior count for half a parameter.
    """
    # Fisher 1e6, 1e-6, 0 and 1 against unit uniform priors, the last one unbounded
    fisher = np.diag([1e6, 1e-6, 0.0, 1.0])
    lower = np.array([0.0, 0.0, 0.0, -np.inf])
    upper = np.array([1.0, 1.0, 1.0, np.inf])
    mask = np.ones(4, dtype=bool)
    assert n_eff(fisher, mask, lower, upper) == pytest.approx(2.0, abs=1e-4)
    assert n_eff(
        fisher, np.array([True, True, True, False]), lower, upper
    ) == pytest.approx(1.0, abs=1e-4)

    # A uniform prior of width w has variance w^2 / 12, so a Fisher of 12 / w^2 equals it
    width = 2.0
    fisher = np.array([[12 / width**2]])
    assert n_eff(
        fisher, np.array([True]), np.array([0.0]), np.array([width])
    ) == pytest.approx(0.5)


def test_q_dmap():
    """Q is the sum of the costs, with N_eff(a) + N_eff(b) - N_eff(joint) dof and the matching p-value."""
    out = q_dmap(3.0, 4.5, 9.8, 6.3, 10.8)
    assert out["Q"] == pytest.approx(7.5)
    assert out["dof"] == pytest.approx(5.3)
    assert out["p"] == pytest.approx(stats.chi2.sf(7.5, 5.3))
    assert out["sigma"] == pytest.approx(stats.norm.isf(out["p"] / 2))
    assert np.isnan(q_dmap(1.0, 1.0, 2.0, 2.0, 4.0)["p"])

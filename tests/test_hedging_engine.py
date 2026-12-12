"""Hedging engine: QE martingale, zero-cost continuous limit, self-financing
accounting and P&L conservation, costs, risk metrics and strategy ranking.

Gates covered here:

* martingale check: the QE discounted forward E[S_T e^{-(r-q)T}] matches S0
  within 2 Monte Carlo standard errors (both backends);
* continuous zero-cost limit: under GBM with zero fees the BS delta-hedging
  error shrinks like O(sqrt(dt)) as the rebalance frequency increases.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.conftest import BACKENDS
from volengine.calibration import HestonFit
from volengine.hedging import (
    ATTRIBUTION_TERMS,
    CostModel,
    ExperimentResult,
    bs_hedge_error_gbm,
    expected_shortfall,
    replay_historical,
    run_synthetic_experiment,
    synthetic_snapshot_sequence,
    value_at_risk,
)
from volengine.hedging.simulator import generate_paths
from volengine.pricing import HestonParams
from volengine.utils.config import HedgingConfig

FITTED_LIKE = HestonParams(kappa=4.04, theta=0.314, sigma_v=2.68, rho=-0.218, v0=0.355)
REGIMES = [CostModel.zero(), CostModel(0.5, 5.0, 2.5, 3.0, 0.125, "5bps"),
           CostModel(0.5, 5.0, 7.5, 3.0, 0.125, "15bps")]


def small_cfg(cfg: HedgingConfig, n_paths: int = 1_000, n_steps: int = 30,
              **rebalance: object) -> HedgingConfig:
    sim = cfg.simulation.model_copy(update={"n_paths": n_paths, "n_steps": n_steps})
    upd: dict[str, object] = {"simulation": sim}
    if rebalance:
        upd["rebalance"] = cfg.rebalance.model_copy(update=rebalance)
    return cfg.model_copy(update=upd)


@pytest.fixture(scope="module")
def experiment(hedging_cfg: HedgingConfig, heston_fit: HestonFit) -> ExperimentResult:
    return run_synthetic_experiment(small_cfg(hedging_cfg), dgp=heston_fit.params,
                                    cost_models=REGIMES)


# --------------------------------------------------------------------------- martingale gate


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("r", "q"), [(0.0, 0.0), (0.04, 0.0), (0.05, 0.02)])
def test_qe_discounted_forward_is_a_martingale(hedging_cfg: HedgingConfig, backend: str,
                                               r: float, q: float) -> None:
    sim = hedging_cfg.simulation.model_copy(update={
        "n_paths": 20_000, "n_steps": 60, "horizon_years": 1.0, "rate": r,
        "dividend_yield": q})
    cfg = hedging_cfg.model_copy(update={"simulation": sim})
    S, V = generate_paths(cfg, FITTED_LIKE, backend)
    assert FITTED_LIKE.feller_ratio < 1.0  # the hard case for QE
    assert V.min() >= 0.0 and np.isfinite(S).all()
    disc = S[:, -1] * math.exp(-(r - q) * sim.horizon_years)
    pairs = disc.reshape(-1, 2).mean(axis=1)   # antithetic pairs are the iid units
    se = pairs.std(ddof=1) / math.sqrt(pairs.size)
    assert abs(disc.mean() - sim.spot) < 2.0 * se
    # Every intermediate date, too.
    t = np.linspace(0.0, sim.horizon_years, sim.n_steps + 1)
    d_all = S * np.exp(-(r - q) * t)[None, :]
    pm = d_all.reshape(-1, 2, d_all.shape[1]).mean(axis=1)
    z = (pm.mean(axis=0) - sim.spot) / (pm.std(axis=0, ddof=1) / math.sqrt(pm.shape[0]) + 1e-300)
    assert np.all(np.abs(z[1:]) < 4.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_qe_variance_moments(hedging_cfg: HedgingConfig, backend: str) -> None:
    sim = hedging_cfg.simulation.model_copy(update={"n_paths": 20_000, "n_steps": 50,
                                                    "horizon_years": 0.5})
    cfg = hedging_cfg.model_copy(update={"simulation": sim})
    _, V = generate_paths(cfg, FITTED_LIKE, backend)
    p = FITTED_LIKE
    t = np.linspace(0.0, 0.5, 51)
    mean_exact = p.theta + (p.v0 - p.theta) * np.exp(-p.kappa * t)
    np.testing.assert_allclose(V.mean(axis=0), mean_exact, rtol=0.03)


# --------------------------------------------------------------------------- continuous limit gate


def test_bs_delta_hedge_error_is_order_sqrt_dt() -> None:
    steps = np.array([8, 32, 128, 512])
    stds = np.array([bs_hedge_error_gbm(100.0, 100.0, 0.25, 0.6, int(n), 8_000, seed=1).std()
                     for n in steps])
    slope = np.polyfit(np.log(steps), np.log(stds), 1)[0]
    assert -0.6 < slope < -0.4, f"log-log slope {slope:.3f}, expected -0.5"
    scaled = stds * np.sqrt(steps)
    assert scaled.max() / scaled.min() < 1.15
    assert stds[-1] < 0.1 * stds[0] * 2.0


def test_bs_delta_hedge_error_is_unbiased() -> None:
    err = bs_hedge_error_gbm(100.0, 100.0, 0.25, 0.6, 128, 20_000, seed=2)
    assert abs(err.mean()) < 3.0 * err.std() / math.sqrt(err.size)


@pytest.mark.parametrize("is_call", [True, False])
def test_bs_delta_hedge_error_puts_and_calls(is_call: bool) -> None:
    coarse = bs_hedge_error_gbm(100.0, 90.0, 0.5, 0.4, 16, 6_000, seed=3, is_call=is_call)
    fine = bs_hedge_error_gbm(100.0, 90.0, 0.5, 0.4, 256, 6_000, seed=3, is_call=is_call)
    assert 0.18 < fine.std() / coarse.std() < 0.32   # sqrt(16/256) = 0.25


# --------------------------------------------------------------------------- accounting


def test_pnl_conservation_per_path(experiment: ExperimentResult) -> None:
    """Greek attribution terms (incl. tracked residual) sum to the P&L, path by path."""
    for (name, regime), res in experiment.results.items():
        total = sum(res.attribution.sums[t] for t in ATTRIBUTION_TERMS)
        gap = np.max(np.abs(total - res.pnl))
        assert gap < 1e-6 * max(1.0, float(np.abs(res.pnl).max())), (name, regime, gap)


def test_unhedged_pnl_is_premium_minus_liability(experiment: ExperimentResult,
                                                 hedging_cfg: HedgingConfig) -> None:
    m = experiment.market
    opts = m.options
    book = (m.price[:, :, : opts.n_book] * opts.qty[None, None, :]).sum(axis=2)
    r = hedging_cfg.simulation.rate
    T = float(m.times[-1])
    expected = book[:, -1] - book[:, 0] * math.exp(r * T)
    for regime in ("zero", "5bps", "15bps"):
        np.testing.assert_allclose(experiment.results[("unhedged", regime)].pnl, expected,
                                   rtol=0, atol=1e-6 * abs(book[0, 0]))


def test_zero_cost_regime_has_no_costs(experiment: ExperimentResult) -> None:
    for (_, regime), res in experiment.results.items():
        if regime == "zero":
            assert np.all(res.fees == 0.0) and np.all(res.spread == 0.0)
            assert np.all(res.attribution.sums["costs"] == 0.0)


def test_costs_reduce_pnl_monotonically(experiment: ExperimentResult) -> None:
    for name in ("bs_delta", "sabr_bartlett", "heston_delta_vega"):
        z, five, fifteen = (experiment.results[(name, r)] for r in ("zero", "5bps", "15bps"))
        assert np.all(z.pnl >= five.pnl - 1e-9) and np.all(five.pnl >= fifteen.pnl - 1e-9)
        assert np.all(five.fees >= 0.0) and np.all(five.spread >= 0.0)
    # Spot-only hedgers pay the same in every option-spread regime.
    for name in ("bs_delta", "sabr_bartlett"):
        np.testing.assert_array_equal(experiment.results[(name, "5bps")].pnl,
                                      experiment.results[(name, "15bps")].pnl)
    five, fifteen = (experiment.results[("heston_delta_vega", r)] for r in ("5bps", "15bps"))
    np.testing.assert_allclose(five.fees, fifteen.fees, rtol=1e-12)   # same trades, same fees
    assert np.all(fifteen.spread > five.spread)


def test_option_fee_cap() -> None:
    cm = CostModel(option_fee_bps=3.0, option_fee_cap_frac=0.125)
    S = 100_000.0
    # Fee 0.03% x 100k = 30 USD per contract; a 100 USD premium caps it at 12.5 USD.
    np.testing.assert_allclose(cm.option_cost(np.array([2.0, -2.0]), S, np.array([100.0, 1e4])),
                               [25.0, 60.0])
    spread, fee = cm.split(np.array([1.0]), S, np.array([100.0]))
    assert spread[0] == 0.0 and fee[0] == pytest.approx(12.5)
    assert np.all(cm.spot_cost(np.array([1.0, -3.0]), S) == 0.0)
    spot = CostModel(spot_half_spread_bps=0.5, spot_fee_bps=5.0)
    np.testing.assert_allclose(spot.spot_cost(np.array([-2.0]), S), [2.0 * S * 5.5e-4])


def test_risk_metrics() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(400_000)
    var = value_at_risk(x, 0.99)
    es = expected_shortfall(x, 0.99)
    assert var == pytest.approx(2.3263, abs=0.02)
    assert es == pytest.approx(math.exp(-0.5 * 2.3263**2) / math.sqrt(2 * math.pi) / 0.01,
                               abs=0.03)
    assert es >= var
    # Acerbi-Tasche with a fractional boundary atom: 10 points, 15% tail.
    pts = np.arange(1.0, 11.0)
    assert expected_shortfall(pts, 0.85) == pytest.approx(-(1.0 + 0.5 * 2.0) / 1.5)


def test_strategy_ranking(experiment: ExperimentResult) -> None:
    std = {n: experiment.results[(n, "zero")].summary["std_pnl"]
           for n in ("unhedged", "bs_delta", "sabr_bartlett", "heston_delta_vega",
                     "heston_delta_vega_misspecified")}
    assert std["bs_delta"] < 0.75 * std["unhedged"]
    assert std["sabr_bartlett"] < 0.75 * std["unhedged"]
    assert std["heston_delta_vega"] < 0.25 * std["bs_delta"]
    assert std["heston_delta_vega"] < std["heston_delta_vega_misspecified"]
    es = {n: experiment.results[(n, "5bps")].summary["es_99"] for n in std}
    assert es["heston_delta_vega"] < es["bs_delta"] < es["unhedged"]


def test_summary_table(experiment: ExperimentResult) -> None:
    t = experiment.table
    assert t.height == 5 * len(REGIMES)
    for col in ("mean_pnl", "std_pnl", "es_99", "var_99", "turnover_spot", "turnover_option",
                "fees_paid", "spread_paid", *(f"attr_{a}" for a in ATTRIBUTION_TERMS)):
        assert col in t.columns
        assert t[col].is_finite().all(), col
    assert (t["es_99"] >= t["var_99"] - 1e-9).all()
    assert experiment.meta["n_paths"] == 1_000 and experiment.meta["n_steps"] == 30


def test_attribution_residual_is_second_order(experiment: ExperimentResult) -> None:
    """The second-order explain leaves a residual far smaller than the P&L it explains."""
    res = experiment.results[("unhedged", "zero")]
    resid = res.attribution.sums["residual"]
    assert resid.std() < 0.25 * res.pnl.std()


def test_band_rebalancing_trades_less(hedging_cfg: HedgingConfig, heston_fit: HestonFit) -> None:
    clock = run_synthetic_experiment(small_cfg(hedging_cfg, 500, 30), dgp=heston_fit.params,
                                     strategies=["bs_delta"], cost_models=REGIMES[1:2])
    band = run_synthetic_experiment(
        small_cfg(hedging_cfg, 500, 30, mode="band", band_delta_tolerance=1.0),
        dgp=heston_fit.params, strategies=["bs_delta"], cost_models=REGIMES[1:2])
    h_clock, h_band = clock.holdings["bs_delta"], band.holdings["bs_delta"]
    assert h_band.rebalanced.sum() < h_clock.rebalanced.sum()
    rc, rb = clock.results[("bs_delta", "5bps")], band.results[("bs_delta", "5bps")]
    assert rb.summary["turnover_spot"] < rc.summary["turnover_spot"]
    assert rb.summary["fees_paid"] < rc.summary["fees_paid"]
    np.testing.assert_allclose(sum(rb.attribution.sums[t] for t in ATTRIBUTION_TERMS), rb.pnl,
                               atol=1e-6 * float(np.abs(rb.pnl).max()))


def test_seed_reproducibility(hedging_cfg: HedgingConfig, heston_fit: HestonFit) -> None:
    runs = [run_synthetic_experiment(small_cfg(hedging_cfg, 200, 10), dgp=heston_fit.params,
                                     strategies=["bs_delta"], cost_models=REGIMES[:1])
            for _ in range(2)]
    np.testing.assert_array_equal(runs[0].results[("bs_delta", "zero")].pnl,
                                  runs[1].results[("bs_delta", "zero")].pnl)


def test_historical_replay(hedging_cfg: HedgingConfig) -> None:
    chains = synthetic_snapshot_sequence(n_snapshots=6, dt_days=1.0, seed=7)
    res = replay_historical(chains, hedging_cfg, strategies=["unhedged", "bs_delta",
                                                             "heston_delta_vega"],
                            cost_models=REGIMES[:2])
    assert res.environment == "historical"
    assert res.market.n_steps == 5
    for (name, regime), r in res.results.items():
        total = sum(r.attribution.sums[t] for t in ATTRIBUTION_TERMS)
        np.testing.assert_allclose(total, r.pnl, atol=1e-6 * max(1.0, float(np.abs(r.pnl).max())),
                                   err_msg=f"{name} {regime}")
        assert np.isfinite(r.pnl).all()
    assert len(res.hedger_params) == res.market.n_steps   # one Heston refit per rebalance date

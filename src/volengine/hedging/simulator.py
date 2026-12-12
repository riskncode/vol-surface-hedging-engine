"""Hedging engine: synthetic Heston paths and historical snapshot replay.

Separation of concerns
----------------------
* The **market** (:class:`MarketPaths`) is built once per experiment: spot,
  forwards, prices, implied vols and ATM vols of every option at every
  rebalance date, on every path. In the synthetic environment prices are
  exact Heston prices under the data-generating parameters (COS on a
  (ln F/K, sqrt v) spline grid); in replay they are exchange quotes.
* A **policy** (:mod:`volengine.hedging.strategies`) turns the market view
  into target holdings; :func:`run_policy` applies the rebalancing rule
  (clock time, or a delta band) and records holdings.
* **Accounting** (:func:`evaluate`) is self-financing: premium received at
  inception, hedges bought and sold at market, cash accruing at r, costs
  deducted at each trade, book and hedges marked to market at the horizon.
  Because costs do not change the holdings, every fee regime re-uses the same
  holdings and only re-runs the accounting.

Synthetic environment
---------------------
Paths come from Andersen's QE scheme (C++ kernel, NumPy fallback) with the
Heston parameters fitted to the frozen Deribit snapshot by default
(``simulation.dgp_source: fitted``). Besides the four policies the ablation
adds ``heston_delta_vega_misspecified``: the same policy run with perturbed
parameters (``misspecified_hedger``), the honest test of a model-based hedge
on its own model's paths.

Historical replay
-----------------
:func:`replay_historical` runs the same policies on a sequence of option-chain
snapshots (one path, irregular time steps), recalibrating SABR and Heston to
every snapshot. :func:`synthetic_snapshot_sequence` builds such a sequence
offline so the code path is exercised in CI; real Deribit snapshots collected
with :mod:`volengine.data.deribit_client` slot in unchanged.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from volengine import cpp_module, use_cpp
from volengine.hedging.cost_models import CostModel
from volengine.hedging.pnl_attribution import (
    AttributionAccumulator,
    option_explain_units,
    summarize,
)
from volengine.hedging.strategies import (
    BSDelta,
    CalibratedHestonProvider,
    GridCache,
    GridHestonProvider,
    HestonDeltaVega,
    SabrBartlett,
    StepView,
    Strategy,
    Unhedged,
    market_smile_from_grid,
)
from volengine.pricing.black76 import black76_delta, black76_price
from volengine.pricing.heston import HestonParams
from volengine.pricing.implied_vol import implied_vol, invert_quotes
from volengine.utils.config import (
    HedgingConfig,
    MisspecifiedHedger,
    RebalanceSection,
    SurfaceConfig,
    load_surface_config,
)

FloatArray = NDArray[np.float64]


# --------------------------------------------------------------------------- instruments


@dataclass(frozen=True)
class OptionSet:
    """Book options followed by the hedge option H (last entry)."""

    K: FloatArray         # (M+1,)
    expiry: FloatArray    # (M+1,) years from inception
    is_call: NDArray[np.bool_]
    qty: FloatArray       # (M,) book quantities
    names: tuple[str, ...] = ()

    @property
    def n_book(self) -> int:
        return int(self.qty.size)


def build_options(cfg: HedgingConfig, S0: float, r: float, q: float) -> OptionSet:
    pos = cfg.book.positions
    h = cfg.hedge_instrument
    exp = np.array([p.expiry_years for p in pos] + [h.expiry_years])
    mny = np.array([p.moneyness for p in pos] + [h.moneyness])
    F0 = S0 * np.exp((r - q) * exp)
    return OptionSet(
        K=mny * F0,
        expiry=exp,
        is_call=np.array([p.kind == "call" for p in pos] + [h.kind == "call"]),
        qty=np.array([p.quantity for p in pos]),
        names=(*tuple(f"{p.kind}_{p.moneyness:g}_{p.expiry_years:.3f}y" for p in pos), "H"),
    )


# --------------------------------------------------------------------------- paths


def qe_paths_numpy(S0: float, r: float, q: float, T: float, n_steps: int, n_paths: int,
                   p: HestonParams, seed: int, antithetic: bool = True,
                   psi_c: float = 1.5) -> tuple[FloatArray, FloatArray]:
    """NumPy Andersen QE (same scheme and martingale correction as the C++ kernel;
    a different RNG, so paths are not bit-identical)."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    e = math.exp(-p.kappa * dt)
    s2 = p.sigma_v**2
    kr = p.kappa * p.rho / p.sigma_v
    K0 = -p.rho * p.kappa * p.theta * dt / p.sigma_v
    K1 = 0.5 * dt * (kr - 0.5) - p.rho / p.sigma_v
    K2 = 0.5 * dt * (kr - 0.5) + p.rho / p.sigma_v
    K3 = 0.5 * dt * (1 - p.rho**2)
    K4 = K3
    A = K2 + 0.5 * K4
    half = (n_paths + 1) // 2 if antithetic else n_paths
    S = np.empty((n_paths, n_steps + 1))
    V = np.empty((n_paths, n_steps + 1))
    S[:, 0] = S0
    V[:, 0] = p.v0
    logS = np.full(n_paths, math.log(S0))
    v = np.full(n_paths, p.v0)
    for t in range(n_steps):
        zv, u, zs = rng.standard_normal(half), rng.random(half), rng.standard_normal(half)
        if antithetic:
            zv = np.concatenate([zv, -zv])[:n_paths]
            u = np.concatenate([u, 1 - u])[:n_paths]
            zs = np.concatenate([zs, -zs])[:n_paths]
        m = p.theta + (v - p.theta) * e
        ss = v * s2 * e * (1 - e) / p.kappa + p.theta * s2 * (1 - e) ** 2 / (2 * p.kappa)
        psi = ss / (m * m)
        quad = psi <= psi_c
        inv = 2.0 / np.where(quad, psi, 1.0)
        b2 = np.where(quad, inv - 1 + np.sqrt(inv) * np.sqrt(np.maximum(inv - 1, 0)), 0.0)
        a = m / (1 + b2)
        pp = np.where(quad, 0.0, (psi - 1) / (psi + 1))
        beta = (1 - pp) / m
        with np.errstate(divide="ignore", invalid="ignore"):
            v_exp = np.where(u <= pp, 0.0, np.log((1 - pp) / (1 - u)) / beta)
            v_next = np.where(quad, a * (np.sqrt(b2) + zv) ** 2, v_exp)
            k0q = -A * b2 * a / (1 - 2 * A * a) + 0.5 * np.log(1 - 2 * A * a) - (K1 + 0.5 * K3) * v
            k0e = -np.log(pp + beta * (1 - pp) / (beta - A)) - (K1 + 0.5 * K3) * v
        k0 = np.where(quad, np.where(A < 1 / (2 * a), k0q, K0), np.where(A < beta, k0e, K0))
        logS += (r - q) * dt + k0 + K1 * v + K2 * v_next \
            + np.sqrt(np.maximum(K3 * v + K4 * v_next, 0)) * zs
        v = v_next
        S[:, t + 1] = np.exp(logS)
        V[:, t + 1] = v
    return S, V


def generate_paths(cfg: HedgingConfig, dgp: HestonParams,
                   backend: str = "auto") -> tuple[FloatArray, FloatArray]:
    sim = cfg.simulation
    if use_cpp(backend):
        S, V = cpp_module().qe_simulate(
            sim.spot, sim.rate, sim.dividend_yield, sim.horizon_years, sim.n_steps, sim.n_paths,
            dgp.kappa, dgp.theta, dgp.sigma_v, dgp.rho, dgp.v0, seed=cfg.seed,
            antithetic=sim.antithetic, psi_c=sim.psi_c,
        )
        return np.asarray(S), np.asarray(V)
    return qe_paths_numpy(sim.spot, sim.rate, sim.dividend_yield, sim.horizon_years,
                          sim.n_steps, sim.n_paths, dgp, cfg.seed, sim.antithetic, sim.psi_c)


def gbm_paths(S0: float, sigma: float, T: float, n_steps: int, n_paths: int, seed: int,
              r: float = 0.0) -> FloatArray:
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    incr = (r - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z
    out = np.empty((n_paths, n_steps + 1))
    out[:, 0] = S0
    out[:, 1:] = S0 * np.exp(np.cumsum(incr, axis=1))
    return out


# --------------------------------------------------------------------------- market


@dataclass
class MarketPaths:
    times: FloatArray        # (n+1,)
    S: FloatArray            # (P, n+1)
    F: FloatArray            # (P, n+1, M+1)
    tau: FloatArray          # (n+1, M+1)
    D: FloatArray            # (n+1, M+1)
    price: FloatArray        # (P, n+1, M+1)
    iv: FloatArray           # (P, n+1, M+1)
    atm_iv: FloatArray       # (P, n+1, M+1)
    dFdS: FloatArray         # (n+1, M+1)
    options: OptionSet
    true_s: FloatArray | None = None              # (P, n+1)
    smiles: list[dict[float, pl.DataFrame]] | None = None
    build_ms: float = 0.0

    _units: FloatArray | None = field(default=None, repr=False)

    @property
    def n_steps(self) -> int:
        return int(self.times.size - 1)

    def explain_units(self) -> FloatArray:
        """Per-unit Greek explain terms, shape (M+1, 6, P, n); holdings-independent,
        so computed once and shared by every strategy and cost regime."""
        if self._units is None:
            P, n1, m1 = self.price.shape
            units = np.empty((m1, 6, P, n1 - 1))
            for i in range(m1):
                for j in range(n1 - 1):
                    units[i, :, :, j] = option_explain_units(
                        self.F[:, j, i], self.F[:, j + 1, i], float(self.options.K[i]),
                        float(self.tau[j, i]), float(self.D[j, i]), self.iv[:, j, i],
                        self.iv[:, j + 1, i], bool(self.options.is_call[i]),
                        float(self.times[j + 1] - self.times[j]),
                    )
            self._units = units
        return self._units

    def view(self, j: int) -> StepView:
        return StepView(
            t=float(self.times[j]), S=self.S[:, j], F=self.F[:, j, :], K=self.options.K,
            tau=self.tau[j], D=self.D[j], is_call=self.options.is_call, qty=self.options.qty,
            price=self.price[:, j, :], iv=self.iv[:, j, :], atm_iv=self.atm_iv[:, j, :],
            dFdS=self.dFdS[j],
            true_s=None if self.true_s is None else self.true_s[:, j],
            smiles=None if self.smiles is None else self.smiles[j],
        )


def build_synthetic_market(S: FloatArray, V: FloatArray, cfg: HedgingConfig,
                           options: OptionSet, cache: GridCache,
                           backend: str = "auto") -> MarketPaths:
    t0 = time.perf_counter()
    sim = cfg.simulation
    r, q = sim.rate, sim.dividend_yield
    P, n1 = S.shape
    times = np.linspace(0.0, sim.horizon_years, n1)
    tau = np.maximum(options.expiry[None, :] - times[:, None], 0.0)
    tau = np.where(tau < 1e-12, 0.0, tau)
    D = np.exp(-r * tau)
    dFdS = np.exp((r - q) * tau)
    F = S[:, :, None] * dFdS[None, :, :]
    s_true = np.sqrt(np.maximum(V, 0.0))
    m1 = options.K.size
    price = np.empty((P, n1, m1))
    atm_px = np.empty((P, n1, m1))
    for j in range(n1):
        for i in range(m1):
            Fi = F[:, j, i]
            if tau[j, i] <= 0.0:
                w = 1.0 if options.is_call[i] else -1.0
                price[:, j, i] = np.maximum(w * (Fi - options.K[i]), 0.0)
                atm_px[:, j, i] = 0.0
                continue
            grid = cache.get(float(tau[j, i]))
            price[:, j, i] = grid.price(Fi, float(options.K[i]), float(D[j, i]), s_true[:, j],
                                        bool(options.is_call[i]))
            atm_px[:, j, i] = grid.price(Fi, Fi, float(D[j, i]), s_true[:, j], True)
    tau_b = np.broadcast_to(tau[None], price.shape)
    D_b = np.broadcast_to(D[None], price.shape)
    K_b = np.broadcast_to(options.K[None, None, :], price.shape)
    call_b = np.broadcast_to(options.is_call[None, None, :], price.shape)
    live = tau_b > 0
    iv = np.full(price.shape, np.nan)
    atm_iv = np.full(price.shape, np.nan)
    iv[live] = implied_vol(price[live], F[live], K_b[live], tau_b[live], D_b[live], call_b[live],
                           backend)
    atm_iv[live] = implied_vol(atm_px[live], F[live], F[live], tau_b[live], D_b[live],
                               np.ones(int(live.sum()), dtype=bool), backend)
    return MarketPaths(times, S, F, tau, D, price, iv, atm_iv, dFdS, options, s_true,
                       build_ms=(time.perf_counter() - t0) * 1e3)


# --------------------------------------------------------------------------- policies


@dataclass
class Holdings:
    name: str
    w_S: FloatArray      # (P, n)
    w_H: FloatArray      # (P, n)
    rebalanced: NDArray[np.bool_]  # (P, n)
    wall_ms: float = 0.0


def run_policy(strategy: Strategy, market: MarketPaths, rebalance: RebalanceSection) -> Holdings:
    """Apply ``strategy`` at every rebalance date under the clock or band rule."""
    t0 = time.perf_counter()
    P = market.S.shape[0]
    n = market.n_steps
    w_S = np.zeros((P, n))
    w_H = np.zeros((P, n))
    reb = np.zeros((P, n), dtype=bool)
    strategy.prepare(market.view(0))
    prev_S = np.zeros(P)
    prev_H = np.zeros(P)
    for j in range(n):
        if rebalance.mode == "clock" and j % rebalance.clock_every_n_steps != 0:
            w_S[:, j], w_H[:, j] = prev_S, prev_H
            continue
        tgt = strategy.targets(market.view(j))
        if rebalance.mode == "band" and j > 0:
            go = np.abs(tgt.w_S - prev_S) > rebalance.band_delta_tolerance
        else:
            go = np.ones(P, dtype=bool)
        w_S[:, j] = np.where(go, tgt.w_S, prev_S)
        w_H[:, j] = np.where(go, tgt.w_H, prev_H)
        reb[:, j] = go
        prev_S, prev_H = w_S[:, j], w_H[:, j]
    return Holdings(strategy.name, w_S, w_H, reb, (time.perf_counter() - t0) * 1e3)


# --------------------------------------------------------------------------- accounting


@dataclass
class StrategyResult:
    name: str
    regime: str
    pnl: FloatArray
    fees: FloatArray
    spread: FloatArray
    turnover_spot: FloatArray
    turnover_option: FloatArray
    attribution: AttributionAccumulator
    premium: float
    summary: dict[str, float] = field(default_factory=dict)


def evaluate(h: Holdings, market: MarketPaths, cost: CostModel, r: float = 0.0, q: float = 0.0,
             es_level: float = 0.99, unwind_at_horizon: bool = False) -> StrategyResult:
    """Self-financing P&L with Greek attribution for one cost regime."""
    opts = market.options
    m = opts.n_book
    P, n = h.w_S.shape
    S = market.S
    book_val = (market.price[:, :, :m] * opts.qty[None, None, :]).sum(axis=2)  # (P, n+1)
    H = market.price[:, :, m]
    cash = -book_val[:, 0].copy()   # premium received for the short book
    premium = float(-book_val[0, 0])
    prev_S = np.zeros(P)
    prev_H = np.zeros(P)
    fees = np.zeros(P)
    spread = np.zeros(P)
    to_S = np.zeros(P)
    to_H = np.zeros(P)
    acc = AttributionAccumulator(P)
    units = market.explain_units()
    for j in range(n):
        dt = float(market.times[j + 1] - market.times[j])
        dqS = h.w_S[:, j] - prev_S
        dqH = h.w_H[:, j] - prev_H
        s_sp, s_fee = cost.split_spot(dqS, S[:, j])
        o_sp, o_fee = cost.split(dqH, S[:, j], H[:, j])
        tc = s_sp + s_fee + o_sp + o_fee
        fees += s_fee + o_fee
        spread += s_sp + o_sp
        to_S += np.abs(dqS)
        to_H += np.abs(dqH)
        cash -= dqS * S[:, j] + dqH * H[:, j] + tc
        carry = cash * math.expm1(r * dt) + h.w_S[:, j] * S[:, j] * q * dt
        cash += carry
        actual = (book_val[:, j + 1] - book_val[:, j]) + h.w_S[:, j] * (S[:, j + 1] - S[:, j]) \
            + h.w_H[:, j] * (H[:, j + 1] - H[:, j]) + carry - tc
        explained = np.zeros(P)
        for i in range(m + 1):
            n_i = np.broadcast_to(opts.qty[i] if i < m else h.w_H[:, j], (P,))
            explained += acc.add_units(n_i, units[i, :, :, j])
        explained += acc.add_linear("delta", h.w_S[:, j] * (S[:, j + 1] - S[:, j]))
        explained += acc.add_linear("carry", carry)
        explained += acc.add_linear("costs", -tc)
        acc.close_step(actual, explained)
        prev_S, prev_H = h.w_S[:, j], h.w_H[:, j]
    pnl = book_val[:, n] + prev_S * S[:, n] + prev_H * H[:, n] + cash
    if unwind_at_horizon:
        s_sp, s_fee = cost.split_spot(prev_S, S[:, n])
        o_sp, o_fee = cost.split(prev_H, S[:, n], H[:, n])
        pnl = pnl - (s_sp + s_fee + o_sp + o_fee)
        fees += s_fee + o_fee
        spread += s_sp + o_sp
    res = StrategyResult(h.name, cost.label, pnl, fees, spread, to_S, to_H, acc, premium)
    res.summary = summarize(pnl, fees, spread, to_S, to_H, es_level, premium)
    res.summary.update({f"attr_{k}": v for k, v in acc.means().items()})
    res.summary["step_residual_rms"] = float(np.mean(acc.step_residual_rms()))
    return res


# --------------------------------------------------------------------------- experiments


def fitted_dgp(surface_cfg: SurfaceConfig | None = None, backend: str = "auto") -> HestonParams:
    """Heston parameters calibrated to the frozen snapshot (the default DGP)."""
    from volengine.calibration.heston_calibrator import calibrate_heston
    from volengine.data import clean_chain, load_chain

    scfg = surface_cfg or load_surface_config()
    cc = clean_chain(load_chain(scfg, source="offline"), scfg)
    return calibrate_heston(invert_quotes(cc.otm, backend), scfg.heston, backend).params


def misspecify(p: HestonParams, mis: MisspecifiedHedger) -> HestonParams:
    return HestonParams(
        kappa=p.kappa * mis.kappa_mult,
        theta=p.theta * mis.theta_mult,
        sigma_v=p.sigma_v * mis.sigma_v_mult,
        rho=float(np.clip(p.rho + mis.rho_shift, -0.99, 0.99)),
        v0=p.v0,
    )


@dataclass
class ExperimentResult:
    environment: str
    table: pl.DataFrame
    results: dict[tuple[str, str], StrategyResult]
    dgp: HestonParams | None
    hedger_params: dict[str, HestonParams]
    timings_ms: dict[str, float]
    market: MarketPaths
    holdings: dict[str, Holdings]
    meta: dict[str, Any] = field(default_factory=dict)


def _table(environment: str, results: dict[tuple[str, str], StrategyResult]) -> pl.DataFrame:
    rows = []
    for (name, regime), r in results.items():
        rows.append({"environment": environment, "strategy": name, "option_spread": regime,
                     **r.summary})
    return pl.DataFrame(rows)


def run_synthetic_experiment(cfg: HedgingConfig, dgp: HestonParams | None = None,
                             surface_cfg: SurfaceConfig | None = None,
                             strategies: Sequence[str] | None = None,
                             cost_models: Sequence[CostModel] | None = None,
                             backend: str = "auto") -> ExperimentResult:
    """Full synthetic ablation: every strategy x every option-spread regime."""
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    sim = cfg.simulation
    if dgp is None:
        if sim.dgp_source == "fitted":
            dgp = fitted_dgp(surface_cfg, backend)
        else:
            hp = sim.heston
            dgp = HestonParams(hp.kappa, hp.theta, hp.sigma_v, hp.rho, hp.v0)
    timings["dgp"] = (time.perf_counter() - t0) * 1e3

    t = time.perf_counter()
    S, V = generate_paths(cfg, dgp, backend)
    timings["paths"] = (time.perf_counter() - t) * 1e3

    options = build_options(cfg, sim.spot, sim.rate, sim.dividend_yield)
    s_max = max(1.5, 1.1 * float(np.sqrt(np.max(V))))
    market_cache = GridCache(dgp, cfg.engine, s_max, backend)
    t = time.perf_counter()
    market = build_synthetic_market(S, V, cfg, options, market_cache, backend)
    timings["market"] = (time.perf_counter() - t) * 1e3

    names = list(strategies or cfg.strategies)
    hedger_params = {"heston_delta_vega": dgp}
    pols: list[Strategy] = []
    for nm in names:
        if nm == "unhedged":
            pols.append(Unhedged())
        elif nm == "bs_delta":
            pols.append(BSDelta())
        elif nm == "sabr_bartlett":
            pols.append(SabrBartlett(cfg.engine.sabr_beta, True,
                                     smile_at=market_smile_from_grid(market_cache,
                                                                     math.sqrt(dgp.v0), backend)))
        elif nm == "heston_delta_vega":
            pols.append(HestonDeltaVega(GridHestonProvider(market_cache)))
            if cfg.misspecified_hedger.enabled:
                wrong = misspecify(dgp, cfg.misspecified_hedger)
                hedger_params["heston_delta_vega_misspecified"] = wrong
                cache_wrong = GridCache(wrong, cfg.engine, s_max, backend)
                pols.append(HestonDeltaVega(GridHestonProvider(cache_wrong),
                                            label="heston_delta_vega_misspecified"))
        else:
            raise ValueError(f"unknown strategy {nm!r}")

    holdings: dict[str, Holdings] = {}
    for pol in pols:
        holdings[pol.name] = run_policy(pol, market, cfg.rebalance)
        timings[f"policy_{pol.name}"] = holdings[pol.name].wall_ms

    regimes = list(cost_models) if cost_models is not None else [
        CostModel.from_config(cfg.costs, bps) for bps in cfg.costs.option.spread_regimes_bps
    ]
    t = time.perf_counter()
    results: dict[tuple[str, str], StrategyResult] = {}
    for cm in regimes:
        for nm, h in holdings.items():
            results[(nm, cm.label)] = evaluate(h, market, cm, sim.rate, sim.dividend_yield,
                                               cfg.risk.es_level, cfg.costs.unwind_at_horizon)
    timings["accounting"] = (time.perf_counter() - t) * 1e3
    timings["total"] = (time.perf_counter() - t0) * 1e3
    return ExperimentResult("synthetic", _table("synthetic", results), results, dgp,
                            hedger_params, timings, market, holdings,
                            meta={"feller_ratio": dgp.feller_ratio, "n_paths": S.shape[0],
                                  "n_steps": S.shape[1] - 1})


# --------------------------------------------------------------------------- GBM limit


def bs_hedge_error_gbm(S0: float, K: float, T: float, sigma: float, n_steps: int,
                       n_paths: int, seed: int = 0, is_call: bool = True) -> FloatArray:
    """Terminal hedging error of a short option delta-hedged at the true BS vol
    under GBM with zero rates and zero costs (continuous-limit verification).
    The error standard deviation shrinks like O(sqrt(dt))."""
    S = gbm_paths(S0, sigma, T, n_steps, n_paths, seed)
    dt = T / n_steps
    cash = black76_price(S0, K, T, 1.0, sigma, is_call) * np.ones(n_paths)
    hold = np.zeros(n_paths)
    for j in range(n_steps):
        tau = T - j * dt
        target = black76_delta(S[:, j], K, tau, 1.0, sigma, is_call)
        cash -= (target - hold) * S[:, j]
        hold = target
    payoff = np.maximum(S[:, -1] - K, 0.0) if is_call else np.maximum(K - S[:, -1], 0.0)
    return cash + hold * S[:, -1] - payoff


# --------------------------------------------------------------------------- replay


def synthetic_snapshot_sequence(n_snapshots: int = 10, dt_days: float = 1.0, seed: int = 7,
                                vol_of_level: float = 0.6, vol_of_vol: float = 0.8,
                                ) -> list[pl.DataFrame]:
    """Offline stand-in for collected Deribit snapshots: the SSVI chain rolled
    forward daily with a GBM index and a log-normal shock to the variance level."""
    from volengine.data.deribit_client import OfflineMarket, build_offline_snapshot

    rng = np.random.default_rng(seed)
    base = OfflineMarket()
    dt = dt_days / 365.0
    level = 1.0
    index = base.index_price
    out = []
    for i in range(n_snapshots):
        surf = replace(base.surface, xi_inf=base.surface.xi_inf * level,
                       xi_0=base.surface.xi_0 * level)
        mkt = replace(base, snapshot_ts=base.snapshot_ts + timedelta(days=i * dt_days),
                      index_price=index, surface=surf)
        out.append(build_offline_snapshot(seed + i, mkt, inject_bad_quotes=False,
                                          strike_reference=base.index_price))
        index *= math.exp(-0.5 * vol_of_level**2 * dt + vol_of_level * math.sqrt(dt)
                          * rng.standard_normal())
        level *= math.exp(-0.5 * vol_of_vol**2 * dt + vol_of_vol * math.sqrt(dt)
                          * rng.standard_normal())
    return out


def build_replay_market(raw_chains: Sequence[pl.DataFrame], cfg: HedgingConfig,
                        surface_cfg: SurfaceConfig, backend: str = "auto") -> MarketPaths:
    """Market arrays (one path) from consecutive raw snapshots."""
    from volengine.data import clean_chain, normalize_raw

    t0 = time.perf_counter()
    chains = [normalize_raw(c) for c in raw_chains]
    ts0 = chains[0]["snapshot_ts"][0]
    times = np.array([(c["snapshot_ts"][0] - ts0).total_seconds() / (365.0 * 86400.0)
                      for c in chains])
    cleaned = [clean_chain(c, surface_cfg, bucket_expiries=False) for c in chains]

    # Pick listed instruments at inception: closest expiry, then closest strike.
    first = chains[0]
    fw0 = cleaned[0].forwards
    specs = [(p.kind == "call", p.moneyness, p.expiry_years, p.quantity)
             for p in cfg.book.positions]
    h = cfg.hedge_instrument
    specs.append((h.kind == "call", h.moneyness, h.expiry_years, 0.0))
    picked = []
    for is_call, mny, exp_years, _ in specs:
        cand = fw0.filter(pl.col("T") > times[-1] + 1e-6)
        e_row = cand.with_columns((pl.col("T") - exp_years).abs().alias("_d")).sort("_d").row(
            0, named=True)
        F0 = e_row["F"]
        sub = first.filter((pl.col("expiry") == e_row["expiry"]) & (pl.col("is_call") == is_call))
        k_row = sub.with_columns((pl.col("strike") - mny * F0).abs().alias("_d")).sort("_d").row(
            0, named=True)
        picked.append((k_row["instrument_name"], e_row["expiry"], float(k_row["strike"]),
                       is_call))
    expiry_T0 = {e: float(fw0.filter(pl.col("expiry") == e)["T"][0]) for _, e, _, _ in picked}
    options = OptionSet(
        K=np.array([p[2] for p in picked]),
        expiry=np.array([expiry_T0[p[1]] for p in picked]),
        is_call=np.array([p[3] for p in picked]),
        qty=np.array([s[3] for s in specs[:-1]]),
        names=tuple(p[0] for p in picked),
    )

    n1, m1 = len(chains), len(picked)
    S = np.array([[float(c["index_price"][0]) for c in chains]])
    F = np.empty((1, n1, m1))
    tau = np.empty((n1, m1))
    D = np.empty((n1, m1))
    price = np.empty((1, n1, m1))
    smiles: list[dict[float, pl.DataFrame]] = []
    for j, (c, cc) in enumerate(zip(chains, cleaned, strict=True)):
        q_inv = invert_quotes(cc.otm, backend)
        smiles.append({float(T): sl for (T,), sl in q_inv.group_by(["T"])})
        for i, (name, expiry, _, _) in enumerate(picked):
            rows = c.filter(pl.col("instrument_name") == name)
            if rows.height == 0:
                raise ValueError(f"instrument {name} is not listed in snapshot {j}")
            row = rows.row(0, named=True)
            fw = cc.forwards.filter(pl.col("expiry") == expiry)
            tau[j, i] = float(row["T"])
            F[0, j, i] = float(fw["F"][0]) if fw.height else float(row["underlying_price"])
            D[j, i] = float(fw["D"][0]) if fw.height else 1.0
            mid = row["mid"]
            price[0, j, i] = float(mid) if mid is not None else float(row["mark"])
    dFdS = F[0] / S[0][:, None]
    K_b = np.broadcast_to(options.K[None, None, :], price.shape)
    call_b = np.broadcast_to(options.is_call[None, None, :], price.shape)
    iv = implied_vol(price, F, K_b, tau[None], D[None], call_b, backend)
    atm_iv = np.empty_like(iv)
    for j in range(n1):
        for i in range(m1):
            sl = smiles[j].get(float(tau[j, i]))
            if sl is None or sl.height < 2:
                atm_iv[0, j, i] = iv[0, j, i]
            else:
                k = sl["k"].to_numpy()
                order = np.argsort(k)
                atm_iv[0, j, i] = float(np.interp(0.0, k[order], sl["iv_mid"].to_numpy()[order]))
    return MarketPaths(times, S, F, tau, D, price, iv, atm_iv, dFdS, options, None, smiles,
                       build_ms=(time.perf_counter() - t0) * 1e3)


def replay_historical(raw_chains: Sequence[pl.DataFrame], cfg: HedgingConfig,
                      surface_cfg: SurfaceConfig | None = None,
                      strategies: Sequence[str] | None = None,
                      cost_models: Sequence[CostModel] | None = None,
                      backend: str = "auto") -> ExperimentResult:
    """Run the hedging policies over a sequence of option-chain snapshots."""
    scfg = surface_cfg or load_surface_config()
    t0 = time.perf_counter()
    market = build_replay_market(raw_chains, cfg, scfg, backend)
    timings = {"market": market.build_ms}
    pols: list[Strategy] = []
    heston_provider = CalibratedHestonProvider(scfg.heston, backend)
    for nm in strategies or cfg.strategies:
        if nm == "unhedged":
            pols.append(Unhedged())
        elif nm == "bs_delta":
            pols.append(BSDelta())
        elif nm == "sabr_bartlett":
            pols.append(SabrBartlett(cfg.engine.sabr_beta, True, refit_each_step=True))
        elif nm == "heston_delta_vega":
            pols.append(HestonDeltaVega(heston_provider))
        else:
            raise ValueError(f"unknown strategy {nm!r}")
    rebalance = RebalanceSection(mode="clock", clock_every_n_steps=1,
                                 band_delta_tolerance=cfg.rebalance.band_delta_tolerance)
    holdings = {p.name: run_policy(p, market, rebalance) for p in pols}
    regimes = list(cost_models) if cost_models is not None else [
        CostModel.from_config(cfg.costs, bps) for bps in cfg.costs.option.spread_regimes_bps
    ]
    results = {(nm, cm.label): evaluate(h, market, cm, 0.0, 0.0, cfg.risk.es_level,
                                        cfg.costs.unwind_at_horizon)
               for cm in regimes for nm, h in holdings.items()}
    timings["total"] = (time.perf_counter() - t0) * 1e3
    fits = {f"heston_fit_{i}": f.params for i, f in enumerate(heston_provider.fits)}
    return ExperimentResult("historical", _table("historical", results), results, None, fits,
                            timings, market, holdings,
                            meta={"instruments": list(market.options.names),
                                  "n_snapshots": len(raw_chains)})

"""Second-order Greek P&L explain and risk metrics.

Per rebalancing interval [t_j, t_{j+1}] and per option o held in quantity n_o
(book options and the hedge option), with Black-76 Greeks evaluated at the
start of the interval at the option's own market implied vol:

    dPi ~ sum_o n_o [ Delta_o dF_o + 1/2 Gamma_o dF_o^2 + Theta_o dt
                      + Vega_o dsigma_o + Vanna_o dF_o dsigma_o + 1/2 Volga_o dsigma_o^2 ]
          + w_S dS + carry - TC

The residual ``actual - explained`` is tracked per path so leakage of the
second-order expansion (jumps in variance, the last interval before an
expiry, large moves) is visible rather than silently absorbed.

Risk metrics: mean, standard deviation, VaR and Expected Shortfall (CVaR) of
the loss at level alpha (reported as positive numbers), hedge-ratio turnover
and fees paid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from volengine.pricing.black76 import black76_greeks

FloatArray = NDArray[np.float64]

OPTION_TERMS = ("delta", "gamma", "theta", "vega", "vanna", "volga")
ATTRIBUTION_TERMS = ("delta", "gamma", "theta", "vega", "vanna", "volga", "carry", "costs",
                     "residual")


@dataclass
class AttributionAccumulator:
    """Running per-path sums of each explain term over the hedging horizon."""

    n_paths: int
    sums: dict[str, FloatArray] = field(default_factory=dict)
    step_residual_sq: FloatArray | None = None
    n_steps: int = 0

    def __post_init__(self) -> None:
        for t in ATTRIBUTION_TERMS:
            self.sums[t] = np.zeros(self.n_paths)
        self.step_residual_sq = np.zeros(self.n_paths)

    def add_options(self, n: FloatArray, F0: FloatArray, F1: FloatArray, K: float, tau: float,
                    D: float, iv0: FloatArray, iv1: FloatArray, is_call: bool,
                    dt: float) -> FloatArray:
        """Explain of ``n`` options held over one interval; returns the explained P&L."""
        if tau <= 0.0:
            return np.zeros(self.n_paths)
        sig = np.nan_to_num(iv0, nan=1e-4)
        dsig = np.nan_to_num(iv1 - iv0, nan=0.0)
        g = black76_greeks(F0, K, tau, D, np.maximum(sig, 1e-6), is_call)
        dF = F1 - F0
        terms = {
            "delta": g.delta * dF,
            "gamma": 0.5 * g.gamma * dF * dF,
            "theta": g.theta * dt,
            "vega": g.vega * dsig,
            "vanna": g.vanna * dF * dsig,
            "volga": 0.5 * g.volga * dsig * dsig,
        }
        explained = np.zeros(self.n_paths)
        for name, val in terms.items():
            contrib = n * np.nan_to_num(val)
            self.sums[name] += contrib
            explained += contrib
        return explained

    def add_units(self, n: FloatArray, units: FloatArray) -> FloatArray:
        """Add ``n`` x precomputed per-unit terms (rows ordered as :data:`OPTION_TERMS`)."""
        explained = np.zeros(self.n_paths)
        for name, row in zip(OPTION_TERMS, units, strict=True):
            contrib = n * row
            self.sums[name] += contrib
            explained += contrib
        return explained

    def add_linear(self, term: str, value: FloatArray) -> FloatArray:
        self.sums[term] += value
        return value

    def close_step(self, actual: FloatArray, explained: FloatArray) -> None:
        resid = actual - explained
        self.sums["residual"] += resid
        assert self.step_residual_sq is not None
        self.step_residual_sq += resid * resid
        self.n_steps += 1

    def step_residual_rms(self) -> FloatArray:
        assert self.step_residual_sq is not None
        return np.sqrt(self.step_residual_sq / max(self.n_steps, 1))

    def means(self) -> dict[str, float]:
        return {k: float(v.mean()) for k, v in self.sums.items()}


def value_at_risk(pnl: FloatArray, level: float = 0.99) -> float:
    """VaR of the loss at ``level`` (positive number = loss)."""
    return float(-np.quantile(pnl, 1.0 - level))


def expected_shortfall(pnl: FloatArray, level: float = 0.99) -> float:
    """Expected Shortfall (CVaR) of the loss at ``level``: mean loss in the worst
    (1 - level) tail, as a positive number. Uses the Acerbi-Tasche estimator
    with fractional weighting of the boundary observation."""
    x = np.sort(np.asarray(pnl, dtype=np.float64))
    n = x.size
    m = (1.0 - level) * n
    k = int(np.floor(m))
    tail = x[:k].sum() + (m - k) * (x[k] if k < n else 0.0)
    return float(-tail / m)


def summarize(pnl: FloatArray, fees: FloatArray, spread_costs: FloatArray,
              turnover_spot: FloatArray, turnover_option: FloatArray, level: float = 0.99,
              premium: float | None = None) -> dict[str, float]:
    out = {
        "mean_pnl": float(np.mean(pnl)),
        "std_pnl": float(np.std(pnl, ddof=1)) if pnl.size > 1 else 0.0,
        f"var_{round(level * 100)}": value_at_risk(pnl, level),
        f"es_{round(level * 100)}": expected_shortfall(pnl, level),
        "turnover_spot": float(np.mean(turnover_spot)),
        "turnover_option": float(np.mean(turnover_option)),
        "fees_paid": float(np.mean(fees)),
        "spread_paid": float(np.mean(spread_costs)),
    }
    if premium is not None and premium != 0:
        out["std_pnl_pct_premium"] = 100.0 * out["std_pnl"] / abs(premium)
    return out


def option_explain_units(F0: FloatArray, F1: FloatArray, K: float, tau: float, D: float,
                         iv0: FloatArray, iv1: FloatArray, is_call: bool,
                         dt: float) -> FloatArray:
    """Per-unit explain terms of one option over one interval, shape (6, P)."""
    P = F0.shape[0]
    if tau <= 0.0:
        return np.zeros((len(OPTION_TERMS), P))
    sig = np.maximum(np.nan_to_num(iv0, nan=1e-4), 1e-6)
    dsig = np.nan_to_num(iv1 - iv0, nan=0.0)
    g = black76_greeks(F0, K, tau, D, sig, is_call)
    dF = F1 - F0
    out = np.stack([
        g.delta * dF,
        0.5 * g.gamma * dF * dF,
        g.theta * dt,
        g.vega * dsig,
        g.vanna * dF * dsig,
        0.5 * g.volga * dsig * dsig,
    ])
    return np.nan_to_num(out)

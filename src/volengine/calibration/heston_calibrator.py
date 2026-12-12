"""Global Heston calibration across all expiries (COS pricer, two-stage solver).

Objective (vega-normalised, so no inner implied-vol inversion is needed)::

    L(Theta) = sum_{j,i} w_ji ((C_Heston(K_i, T_j; Theta) - C_mkt(K_i, T_j)) / Vega_mkt(K_i, T_j))^2

with w = 1 / (dsigma^2 + eps) normalised to mean one. A price error divided by
the market Black vega is a first-order implied-vol error, so L is
approximately a weighted sum of squared vol errors.

Stage 1 (global basin search)
    ``sobol``: a scrambled 32-point Sobol design over the parameter box (log
    scale for the positive parameters) plus one data-driven start
    (v0 = short-dated ATM variance, theta = long-dated ATM variance); or
    ``differential_evolution`` (scipy, no polish).
Stage 2 (local polish)
    ``least_squares``: Levenberg-Marquardt (``method="lm"``) in an
    unconstrained logit reparameterisation of the box, run from the three best
    stage-1 points; or ``L-BFGS-B`` directly on the box.

The Feller ratio 2 kappa theta / sigma_v^2 is reported as a diagnostic, not
imposed: BTC surfaces typically need ratios well below one, and both the COS
pricer and the QE simulator are exact/robust there.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.optimize import differential_evolution, least_squares, minimize
from scipy.stats import qmc

from volengine.pricing.heston import HestonParams, heston_implied_vol, heston_price_batch
from volengine.utils.config import HestonSection

FloatArray = NDArray[np.float64]

PARAM_NAMES = ("kappa", "theta", "sigma_v", "rho", "v0")
_LOG_SCALE = np.array([True, True, True, False, True])


@dataclass
class HestonFit:
    params: HestonParams
    loss: float
    rmse_iv_bp: float
    max_abs_iv_err_bp: float
    n_quotes: int
    n_expiries: int
    n_evals: int
    wall_ms: float
    stage1_best_loss: float
    stage1_ms: float
    stage2_ms: float
    success: bool
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def feller_ratio(self) -> float:
        return self.params.feller_ratio

    def summary(self) -> dict[str, Any]:
        out = {n: getattr(self.params, n) for n in PARAM_NAMES}
        out.update({
            "feller_ratio": self.feller_ratio, "loss": self.loss, "rmse_iv_bp": self.rmse_iv_bp,
            "max_abs_iv_err_bp": self.max_abs_iv_err_bp, "n_quotes": self.n_quotes,
            "n_expiries": self.n_expiries, "n_evals": self.n_evals, "wall_ms": self.wall_ms,
            "stage1_ms": self.stage1_ms, "stage2_ms": self.stage2_ms, "success": self.success,
        })
        return out


class _Problem:
    """Vectorised residuals over all quotes (rows grouped by expiry)."""

    def __init__(self, quotes: pl.DataFrame, cfg: HestonSection, backend: str) -> None:
        q = quotes.filter(pl.col("iv_mid").is_finite() & (pl.col("vega_mid") > 0)) \
            .sort(["T", "strike"])
        self.F = q["F"].to_numpy().astype(np.float64)
        self.D = q["D"].to_numpy().astype(np.float64)
        self.T = q["T"].to_numpy().astype(np.float64)
        self.K = q["strike"].to_numpy().astype(np.float64)
        self.call = q["is_call"].to_numpy().astype(bool)
        self.mid = q["mid"].to_numpy().astype(np.float64)
        self.vega = q["vega_mid"].to_numpy().astype(np.float64)
        self.iv = q["iv_mid"].to_numpy().astype(np.float64)
        ds = q["dsigma"].to_numpy().astype(np.float64)
        w = 1.0 / (np.nan_to_num(ds, nan=np.nanmax(ds)) ** 2 + 1e-6)
        self.sw = np.sqrt(w / w.mean())
        self.cfg = cfg
        self.backend = backend
        lo, hi = cfg.bounds.as_arrays()
        self.lo = np.array(lo)
        self.hi = np.array(hi)
        self.n_evals = 0
        self.quotes = q

    def prices(self, p: HestonParams) -> FloatArray:
        return heston_price_batch(self.F, self.D, self.T, self.K, self.call, p,
                                  self.cfg.cos_terms, self.cfg.cos_L, self.backend)

    def residuals(self, x: FloatArray) -> FloatArray:
        self.n_evals += 1
        p = HestonParams.from_array(x)
        r = self.sw * (self.prices(p) - self.mid) / self.vega
        return np.nan_to_num(r, nan=1e3, posinf=1e3, neginf=-1e3)

    def loss(self, x: FloatArray) -> float:
        r = self.residuals(x)
        return float(r @ r)

    # Box <-> unconstrained logit coordinates (for Levenberg-Marquardt).
    def to_unbounded(self, x: FloatArray) -> FloatArray:
        u = (np.asarray(x) - self.lo) / (self.hi - self.lo)
        u = np.clip(u, 1e-9, 1 - 1e-9)
        return np.log(u / (1.0 - u))

    def to_bounded(self, z: FloatArray) -> FloatArray:
        return self.lo + (self.hi - self.lo) / (1.0 + np.exp(-np.asarray(z)))

    def from_unit(self, u: FloatArray) -> FloatArray:
        """Map [0,1]^5 to the box (log-uniform for positive parameters)."""
        lin = self.lo + u * (self.hi - self.lo)
        lo_pos = np.where(_LOG_SCALE, self.lo, 1.0)
        hi_pos = np.where(_LOG_SCALE, self.hi, 1.0)
        log = np.exp(np.log(lo_pos) + u * (np.log(hi_pos) - np.log(lo_pos)))
        return np.where(_LOG_SCALE, log, lin)

    def data_driven_start(self) -> FloatArray:
        Ts = np.unique(self.T)
        k = np.log(self.K / self.F)

        def atm(t: float) -> float:
            m = self.T == t
            order = np.argsort(k[m])
            return float(np.interp(0.0, k[m][order], self.iv[m][order]))

        v0 = atm(Ts[0]) ** 2
        theta = atm(Ts[-1]) ** 2
        x = np.array([2.0, theta, 1.0, -0.3, v0])
        return np.clip(x, self.lo * 1.0001, self.hi * 0.9999)


def calibrate_heston(quotes: pl.DataFrame, cfg: HestonSection | None = None,
                     backend: str = "auto") -> HestonFit:
    """Two-stage global Heston fit to an inverted OTM chain.

    ``quotes`` needs columns F, D, T, strike, is_call, mid, iv_mid, dsigma,
    vega_mid (see :func:`volengine.pricing.implied_vol.invert_quotes`).
    """
    cfg = cfg or HestonSection()
    prob = _Problem(quotes, cfg, backend)
    if prob.K.size < 2 * len(PARAM_NAMES):
        raise ValueError(f"Heston calibration needs at least {2 * len(PARAM_NAMES)} quotes, "
                         f"got {prob.K.size}")
    t0 = time.perf_counter()

    # ------------------------------------------------------------ stage 1
    if cfg.global_search == "sobol":
        sampler = qmc.Sobol(d=5, scramble=True, seed=cfg.seed)
        design = sampler.random_base2(int(np.log2(cfg.sobol_points)))
        cands = [prob.from_unit(u) for u in design] + [prob.data_driven_start()]
        losses = np.array([prob.loss(x) for x in cands])
        order = np.argsort(losses)
        starts = [cands[i] for i in order[:3]]
        stage1_best = float(losses[order[0]])
    else:
        de = differential_evolution(
            prob.loss, list(zip(prob.lo, prob.hi, strict=True)), maxiter=cfg.de_maxiter,
            popsize=cfg.de_popsize, seed=cfg.seed, polish=False, tol=1e-8,
            init="sobol", x0=prob.data_driven_start(),
        )
        starts = [np.asarray(de.x)]
        stage1_best = float(de.fun)
    t1 = time.perf_counter()

    # ------------------------------------------------------------ stage 2
    best_x, best_loss, success = starts[0], np.inf, False
    for x0 in starts:
        if cfg.local_method == "least_squares":
            res = least_squares(
                lambda z: prob.residuals(prob.to_bounded(z)), prob.to_unbounded(x0),
                method="lm", xtol=1e-10, ftol=1e-10, max_nfev=400 * 6,
            )
            x, ok = prob.to_bounded(res.x), bool(res.success)
        else:
            res = minimize(prob.loss, x0, method="L-BFGS-B",
                           bounds=list(zip(prob.lo, prob.hi, strict=True)),
                           options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-10})
            x, ok = np.asarray(res.x), bool(res.success)
        loss = prob.loss(x)
        if loss < best_loss:
            best_x, best_loss, success = x, loss, ok
    t2 = time.perf_counter()

    params = HestonParams.from_array(best_x)
    iv_model = np.concatenate([
        heston_implied_vol(float(prob.F[m][0]), float(prob.D[m][0]), float(t), prob.K[m], params,
                           cfg.cos_terms, cfg.cos_L, backend)
        for t in np.unique(prob.T)
        for m in [prob.T == t]
    ])
    err = iv_model - prob.iv
    return HestonFit(
        params=params,
        loss=float(best_loss),
        rmse_iv_bp=float(np.sqrt(np.nanmean(err**2)) * 1e4),
        max_abs_iv_err_bp=float(np.nanmax(np.abs(err)) * 1e4),
        n_quotes=int(prob.K.size),
        n_expiries=int(np.unique(prob.T).size),
        n_evals=prob.n_evals,
        wall_ms=(t2 - t0) * 1e3,
        stage1_best_loss=stage1_best,
        stage1_ms=(t1 - t0) * 1e3,
        stage2_ms=(t2 - t1) * 1e3,
        success=success,
    )


def heston_model_ivs(quotes: pl.DataFrame, params: HestonParams, cfg: HestonSection | None = None,
                     backend: str = "auto") -> FloatArray:
    """Model implied vols at every row of ``quotes`` (in the frame's row order)."""
    cfg = cfg or HestonSection()
    out = np.full(quotes.height, np.nan)
    T = quotes["T"].to_numpy()
    for t in np.unique(T):
        m = T == t
        sub = quotes.filter(pl.Series(m))
        out[m] = heston_implied_vol(float(sub["F"][0]), float(sub["D"][0]), float(t),
                                    sub["strike"].to_numpy(), params, cfg.cos_terms, cfg.cos_L,
                                    backend)
    return out

"""Implied forwards F(0,T) and discount factors D(0,T) from put-call parity.

For every expiry the near-the-money call/put pairs quoted at the same strike
satisfy

    C_mid(K) - P_mid(K) = D F - D K,

so a weighted least-squares line through (K, C - P) has slope -D and
intercept D F. Nothing is hard-coded: no rate, no spot, no futures price.

Procedure per expiry
--------------------
1. Keep strikes with both legs quoted; take the ``n_atm_pairs`` closest to the
   exchange's underlying price (only used to *rank* strikes).
2. WLS with weights ``1 / (spread_C + spread_P)^p``; one pass of outlier
   rejection drops pairs whose residual exceeds both 3 robust sigmas and
   their combined half-spread (a stale quote cannot drag the fit).
3. Standard errors from the weighted residual variance.

Term-structure smoothing
------------------------
With few near-ATM pairs and tick-rounded quotes, the slope (hence D) of a
one-week expiry is noisy: an error of 1e-3 in D is a 5% error in the implied
rate at T = 0.02. We therefore fit ``-ln D(T) = (r0 + r1 T) T`` across
expiries by WLS with weights ``1 / se(ln D)^2`` and use the smoothed D to
re-estimate each forward from the same pairs. Raw per-expiry estimates are
kept alongside for diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from volengine.utils.config import ForwardBootstrap

FloatArray = NDArray[np.float64]

FORWARD_COLUMNS = [
    "expiry", "T", "F", "D", "F_raw", "D_raw", "D_se", "implied_rate", "basis_vs_index",
    "n_pairs", "n_outliers", "resid_rmse", "method", "rate_ok",
]


@dataclass(frozen=True)
class ParityFit:
    F: float
    D: float
    D_se: float
    resid_rmse: float
    n_pairs: int
    n_outliers: int
    strikes: FloatArray
    y: FloatArray
    w: FloatArray


def parity_pairs(chain: pl.DataFrame) -> pl.DataFrame:
    """Strikes with both legs quoted: one row per (expiry, strike)."""
    legs = chain.filter(pl.col("mid").is_not_null()).select(
        "expiry", "T", "strike", "is_call", "mid", "bid", "ask", "underlying_price", "index_price"
    )
    calls = legs.filter(pl.col("is_call")).drop("is_call").rename(
        {"mid": "c_mid", "bid": "c_bid", "ask": "c_ask"}
    )
    puts = legs.filter(~pl.col("is_call")).select(
        "expiry", "strike", pl.col("mid").alias("p_mid"), pl.col("bid").alias("p_bid"),
        pl.col("ask").alias("p_ask"),
    )
    return calls.join(puts, on=["expiry", "strike"], how="inner").sort(["expiry", "strike"])


def _wls_line(x: FloatArray, y: FloatArray, w: FloatArray) -> tuple[float, float, FloatArray]:
    """Weighted LS fit y = a + b x; returns (a, b, 2x2 covariance)."""
    X = np.column_stack([np.ones_like(x), x])
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = y - X @ beta
    dof = max(x.size - 2, 1)
    s2 = float(np.sum(w * resid**2) / dof)
    xtwx_inv = np.linalg.pinv(Xw.T @ Xw)
    return float(beta[0]), float(beta[1]), s2 * xtwx_inv


def fit_parity(pairs: pl.DataFrame, cfg: ForwardBootstrap, f_guess: float) -> ParityFit | None:
    """Per-expiry WLS parity fit with one round of robust outlier rejection."""
    if pairs.height < cfg.min_pairs:
        return None
    near = pairs.with_columns((pl.col("strike") - f_guess).abs().alias("_dist")).sort("_dist")
    near = near.head(cfg.n_atm_pairs).sort("strike")
    K = near["strike"].to_numpy().astype(np.float64)
    y = (near["c_mid"] - near["p_mid"]).to_numpy().astype(np.float64)
    spread = ((near["c_ask"] - near["c_bid"]) + (near["p_ask"] - near["p_bid"])).to_numpy()
    spread = np.maximum(spread.astype(np.float64), 1e-12)
    w = 1.0 / spread**cfg.weight_power
    w = w / w.mean()

    keep = np.ones(K.size, dtype=bool)
    a, b, _ = _wls_line(K, y, w)
    resid = y - (a + b * K)
    mad = float(np.median(np.abs(resid - np.median(resid))))
    robust_sigma = 1.4826 * mad
    outlier = (np.abs(resid) > 3.0 * robust_sigma) & (np.abs(resid) > 0.5 * spread)
    if outlier.any() and (~outlier).sum() >= cfg.min_pairs:
        keep = ~outlier
    a, b, cov = _wls_line(K[keep], y[keep], w[keep])
    D = -b
    if not D > 0:
        return None
    resid = y[keep] - (a + b * K[keep])
    # Quote-noise floor on se(D): mids are only known to within the bid-ask
    # spread, so even a perfect in-sample fit (e.g. tick-rounded quotes that
    # happen to sit on a line) cannot pin the slope more tightly than
    # (half-spread / sqrt(3)) / (sqrt(n) * sd(K)).
    k_sd = float(np.std(K[keep]))
    noise = float(np.mean(spread[keep])) / (2.0 * math.sqrt(3.0))
    se_floor = noise / (math.sqrt(keep.sum()) * k_sd) if k_sd > 0 else float("inf")
    return ParityFit(
        F=a / D,
        D=D,
        D_se=max(float(math.sqrt(max(cov[1, 1], 0.0))), se_floor),
        resid_rmse=float(np.sqrt(np.mean(resid**2))),
        n_pairs=int(keep.sum()),
        n_outliers=int((~keep).sum()),
        strikes=K[keep],
        y=y[keep],
        w=w[keep],
    )


def _smooth_discount(T: FloatArray, D: FloatArray, D_se: FloatArray) -> tuple[float, float]:
    """WLS fit of -ln D = (r0 + r1 T) T; returns (r0, r1)."""
    lnD = np.log(D)
    se = np.maximum(D_se / D, 1e-7)  # se(ln D) ~ se(D) / D
    w = 1.0 / se**2
    if T.size >= 3:
        X = np.column_stack([T, T**2])
    else:
        X = T[:, None]
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], -lnD * sw, rcond=None)
    r0 = float(beta[0])
    r1 = float(beta[1]) if beta.size > 1 else 0.0
    return r0, r1


def bootstrap_forwards(chain: pl.DataFrame, cfg: ForwardBootstrap | None = None,
                       smooth: bool = True) -> pl.DataFrame:
    """One row per expiry with the implied F(0,T) and D(0,T) (see module doc).

    ``method`` is ``term_structure`` (smoothed D, refitted F), ``raw`` (per-
    expiry fit when smoothing is off or impossible) or ``underlying`` (too few
    pairs: F falls back to the exchange's underlying price and D to the
    smoothed curve, flagged so downstream code can exclude it).
    """
    cfg = cfg or ForwardBootstrap()
    pairs = parity_pairs(chain)
    expiries = chain.select("expiry", "T", "underlying_price", "index_price").unique(
        subset=["expiry"], keep="first"
    ).sort("expiry")

    fits: dict[object, ParityFit | None] = {}
    for row in expiries.iter_rows(named=True):
        sub = pairs.filter(pl.col("expiry") == row["expiry"])
        fits[row["expiry"]] = fit_parity(sub, cfg, float(row["underlying_price"]))

    good = [(r["expiry"], r["T"]) for r in expiries.iter_rows(named=True) if fits[r["expiry"]]]
    r0 = r1 = float("nan")
    can_smooth = smooth and len(good) >= 2
    if can_smooth:
        T_g = np.array([t for _, t in good])
        D_g = np.array([fits[e].D for e, _ in good])  # type: ignore[union-attr]
        se_g = np.array([fits[e].D_se for e, _ in good])  # type: ignore[union-attr]
        r0, r1 = _smooth_discount(T_g, D_g, se_g)

    rows = []
    for row in expiries.iter_rows(named=True):
        e, T = row["expiry"], float(row["T"])
        fit = fits[e]
        D_curve = math.exp(-(r0 + r1 * T) * T) if can_smooth else float("nan")
        if fit is not None and can_smooth:
            # Refit F with D fixed: F = sum w (y / D + K) / sum w.
            F = float(np.sum(fit.w * (fit.y / D_curve + fit.strikes)) / np.sum(fit.w))
            D, method = D_curve, "term_structure"
        elif fit is not None:
            F, D, method = fit.F, fit.D, "raw"
        else:
            F = float(row["underlying_price"])
            D = D_curve if can_smooth else 1.0
            method = "underlying"
        rate = -math.log(D) / T if T > 0 else 0.0
        rows.append({
            "expiry": e,
            "T": T,
            "F": F,
            "D": D,
            "F_raw": fit.F if fit else float("nan"),
            "D_raw": fit.D if fit else float("nan"),
            "D_se": fit.D_se if fit else float("nan"),
            "implied_rate": rate,
            "basis_vs_index": math.log(F / float(row["index_price"])) / T if T > 0 else 0.0,
            "n_pairs": fit.n_pairs if fit else 0,
            "n_outliers": fit.n_outliers if fit else 0,
            "resid_rmse": fit.resid_rmse if fit else float("nan"),
            "method": method,
            "rate_ok": abs(rate) <= cfg.max_discount_rate,
        })
    return pl.DataFrame(rows).select(FORWARD_COLUMNS)


def attach_forwards(chain: pl.DataFrame, forwards: pl.DataFrame) -> pl.DataFrame:
    """Join F, D onto the chain and add log-moneyness k = ln(K / F)."""
    return chain.join(forwards.select("expiry", "F", "D", "method"), on="expiry", how="inner") \
        .with_columns((pl.col("strike") / pl.col("F")).log().alias("k"))


def parity_violations(chain: pl.DataFrame, forwards: pl.DataFrame,
                      tol: float = 1e-9) -> pl.DataFrame:
    """Pairs whose quotes admit a parity arbitrage given the bootstrapped F, D.

    Executable bounds: ``C_bid - P_ask <= D (F - K) <= C_ask - P_bid``.
    ``tol`` is relative to D F.
    """
    pairs = parity_pairs(chain).join(forwards.select("expiry", "F", "D"), on="expiry")
    fair = pl.col("D") * (pl.col("F") - pl.col("strike"))
    slack = tol * pl.col("D") * pl.col("F")
    return pairs.with_columns(
        (pl.col("c_bid") - pl.col("p_ask") - fair).alias("lower_excess"),
        (fair - (pl.col("c_ask") - pl.col("p_bid"))).alias("upper_excess"),
    ).filter((pl.col("lower_excess") > slack) | (pl.col("upper_excess") > slack))

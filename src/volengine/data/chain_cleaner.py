"""Liquidity hygiene, OTM selection and raw static-arbitrage pre-checks.

Pipeline (:func:`clean_chain`)
------------------------------
1. **Liquidity filters** on the canonical chain: no bid / no ask, crossed or
   locked book, relative spread ``(ask - bid) / mid`` above the cap, open
   interest below the floor, fewer than ``min_days_to_expiry`` days left.
   Every dropped quote is attributed to the *first* rule it fails.
2. **Forward bootstrap** (:mod:`volengine.data.forward_bootstrap`) on the
   surviving quotes; expiries whose implied rate is implausible or whose
   forward fell back to the exchange's underlying are dropped.
3. **Parity gate**: strikes whose call/put quotes admit an executable parity
   arbitrage at the bootstrapped (F, D) are dropped (both legs).
4. **OTM selection**: puts for K < F, calls for K >= F, within the
   log-moneyness cap.
5. **Raw no-arbitrage gate** per expiry on the OTM mids mapped to a single
   call curve (puts via parity ``C = P + D (F - K)``):
   bounds ``max(D (F - K), 0) <= C <= D F``, strictly decreasing in K, slope
   ``>= -D``, and convex across every adjacent strike triple. Offending
   quotes are removed greedily (largest total violation first, ties broken by
   lower open interest) until the expiry is clean, so the output has zero
   parity, monotonicity or convexity violations by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from volengine.data.forward_bootstrap import attach_forwards, bootstrap_forwards, parity_violations
from volengine.utils.config import ExpiryBuckets, FilterSection, ForwardBootstrap, SurfaceConfig

FloatArray = NDArray[np.float64]

OTM_COLUMNS = [
    "snapshot_ts", "instrument_name", "expiry", "T", "strike", "option_type", "is_call",
    "F", "D", "k", "bid", "ask", "mid", "rel_spread", "open_interest", "volume", "mark_iv",
]


@dataclass
class CleanChain:
    """Output of :func:`clean_chain`."""

    otm: pl.DataFrame
    forwards: pl.DataFrame
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def expiries(self) -> list[Any]:
        return self.otm["expiry"].unique().sort().to_list()

    def slice(self, expiry: Any) -> pl.DataFrame:
        return self.otm.filter(pl.col("expiry") == expiry).sort("strike")


# --------------------------------------------------------------------------- step 1


def liquidity_reason(cfg: FilterSection) -> pl.Expr:
    """Expression giving the first failed liquidity rule (null when the quote passes)."""
    return (
        pl.when(pl.col("days_to_expiry") < cfg.min_days_to_expiry).then(pl.lit("expiry_too_close"))
        .when(pl.col("bid").is_null() | (pl.col("bid") <= cfg.min_bid)).then(pl.lit("no_bid"))
        .when(pl.col("ask").is_null()).then(pl.lit("no_ask"))
        .when(pl.col("bid") >= pl.col("ask")).then(pl.lit("crossed_or_locked"))
        .when(pl.col("rel_spread") > cfg.max_rel_spread).then(pl.lit("wide_spread"))
        .when(pl.col("open_interest") < cfg.min_open_interest).then(pl.lit("low_open_interest"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
    )


def apply_liquidity_filters(chain: pl.DataFrame,
                            cfg: FilterSection) -> tuple[pl.DataFrame, dict[str, int]]:
    tagged = chain.with_columns(liquidity_reason(cfg).alias("_reason"))
    counts = tagged.filter(pl.col("_reason").is_not_null()).group_by("_reason").len()
    dropped = {r: int(n) for r, n in counts.iter_rows()}
    return tagged.filter(pl.col("_reason").is_null()).drop("_reason"), dropped


# --------------------------------------------------------------------------- step 4


def select_otm(chain: pl.DataFrame, max_abs_k: float | None = None) -> pl.DataFrame:
    """Puts for K < F and calls for K >= F (requires F, D, k from the bootstrap)."""
    otm = chain.filter(
        (pl.col("is_call") & (pl.col("strike") >= pl.col("F")))
        | (~pl.col("is_call") & (pl.col("strike") < pl.col("F")))
    )
    if max_abs_k is not None:
        otm = otm.filter(pl.col("k").abs() <= max_abs_k)
    return otm.sort(["expiry", "strike"])


# --------------------------------------------------------------------------- step 5


@dataclass(frozen=True)
class SliceViolations:
    bounds: NDArray[np.bool_]       # per point
    monotone: NDArray[np.bool_]     # per adjacent pair (i, i+1)
    slope: NDArray[np.bool_]        # per adjacent pair: slope < -D
    convexity: NDArray[np.bool_]    # per interior point i (triple i-1, i, i+1)
    score: FloatArray               # per point: total violation magnitude

    @property
    def total(self) -> int:
        return int(self.bounds.sum() + self.monotone.sum() + self.slope.sum()
                   + self.convexity.sum())


def call_curve(strike: FloatArray, mid: FloatArray, is_call: NDArray[np.bool_], F: float,
               D: float) -> FloatArray:
    """Map OTM mids to call prices: C = P + D (F - K) for puts."""
    return np.where(is_call, mid, mid + D * (F - strike))


def check_call_slice(K: FloatArray, C: FloatArray, F: float, D: float,
                     rel_tol: float = 1e-12) -> SliceViolations:
    """Static-arbitrage checks of one expiry's call curve (K sorted ascending)."""
    n = K.size
    tol = rel_tol * D * F
    score = np.zeros(n)

    lower = np.maximum(D * (F - K), 0.0)
    upper = D * F
    bounds = (C < lower - tol) | (C > upper + tol) | (C < -tol)
    score += np.where(bounds, np.maximum(lower - C, C - upper), 0.0)

    if n >= 2:
        dK = np.diff(K)
        dC = np.diff(C)
        monotone = dC >= 0.0  # strictly decreasing required: dC < 0
        slope = dC / dK < -D - tol / np.maximum(dK, 1e-300)
        mag = np.where(monotone, dC + tol, 0.0) + np.where(slope, -D * dK - dC, 0.0)
        score[:-1] += mag
        score[1:] += mag
    else:
        monotone = np.zeros(0, dtype=bool)
        slope = np.zeros(0, dtype=bool)

    convexity = np.zeros(n, dtype=bool)
    if n >= 3:
        s = np.diff(C) / np.diff(K)
        excess = s[:-1] - s[1:]  # convexity requires s_left <= s_right
        bad = excess > tol / np.maximum(np.diff(K)[1:], 1e-300)
        convexity[1:-1] = bad
        mag = np.where(bad, excess * np.minimum(np.diff(K)[:-1], np.diff(K)[1:]), 0.0)
        # The middle point carries most of the blame; the wings share the rest.
        score[1:-1] += mag
        score[:-2] += 0.5 * mag
        score[2:] += 0.5 * mag
    return SliceViolations(bounds, monotone, slope, convexity, score)


def enforce_slice(sl: pl.DataFrame, rel_tol: float = 1e-12,
                  max_drop_fraction: float = 0.5) -> tuple[pl.DataFrame, int, int]:
    """Greedy removal of offending quotes until the slice is arbitrage-free.

    Returns (clean slice, violations before, number of quotes dropped).
    """
    sl = sl.sort("strike")
    F = float(sl["F"][0])
    D = float(sl["D"][0])
    K = sl["strike"].to_numpy().astype(np.float64)
    C = call_curve(K, sl["mid"].to_numpy().astype(np.float64),
                   sl["is_call"].to_numpy(), F, D)
    oi = sl["open_interest"].to_numpy().astype(np.float64)
    alive = np.ones(K.size, dtype=bool)
    first = check_call_slice(K, C, F, D, rel_tol)
    before = first.total
    max_drops = int(max_drop_fraction * K.size)
    dropped = 0
    while True:
        idx = np.flatnonzero(alive)
        v = check_call_slice(K[idx], C[idx], F, D, rel_tol)
        if v.total == 0 or idx.size < 3:
            break
        if dropped >= max_drops:
            raise RuntimeError(
                f"expiry {sl['expiry'][0]}: more than {max_drop_fraction:.0%} of quotes violate "
                "static no-arbitrage; refusing to clean silently"
            )
        # Largest violation score first; ties -> lowest open interest.
        order = np.lexsort((oi[idx], -v.score))
        alive[idx[order[0]]] = False
        dropped += 1
    return sl.filter(pl.Series(alive)), before, dropped


def raw_arbitrage_report(otm: pl.DataFrame, rel_tol: float = 1e-12) -> pl.DataFrame:
    """Violation counts per expiry on OTM mids (no quotes are removed)."""
    rows = []
    for (expiry,), sl in otm.sort("strike").group_by(["expiry"], maintain_order=True):
        K = sl["strike"].to_numpy().astype(np.float64)
        F, D = float(sl["F"][0]), float(sl["D"][0])
        C = call_curve(K, sl["mid"].to_numpy().astype(np.float64), sl["is_call"].to_numpy(), F, D)
        v = check_call_slice(K, C, F, D, rel_tol)
        rows.append({
            "expiry": expiry, "n_quotes": K.size, "bounds": int(v.bounds.sum()),
            "monotonicity": int(v.monotone.sum()), "slope": int(v.slope.sum()),
            "convexity": int(v.convexity.sum()), "total": v.total,
        })
    return pl.DataFrame(rows).sort("expiry")


# --------------------------------------------------------------------------- expiries


def select_expiry_buckets(expiries: list[Any], T: list[float],
                          cfg: ExpiryBuckets) -> dict[float, Any]:
    """Unique expiry per target maturity (closest first, within tolerance)."""
    cand = sorted(
        (abs(t - target), target, e)
        for target in cfg.targets_years
        for e, t in zip(expiries, T, strict=True)
        if abs(t - target) <= cfg.tolerance_years
    )
    chosen: dict[float, Any] = {}
    used: set[Any] = set()
    for _, target, e in cand:
        if target not in chosen and e not in used:
            chosen[target] = e
            used.add(e)
    return dict(sorted(chosen.items()))


# --------------------------------------------------------------------------- holdout


def holdout_split(otm: pl.DataFrame, strike_fraction: float = 0.2, seed: int = 11,
                  holdout_expiry: Any = None, min_train: int = 5,
                  ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Out-of-sample split: ``strike_fraction`` of strikes per expiry (and, if
    given, every quote of ``holdout_expiry``) go to the test set.

    Strikes are drawn uniformly at random per expiry with a fixed seed, so the
    wings are held out as often as the body and "max wing error" is a genuine
    extrapolation metric. Each expiry keeps at least ``min_train`` quotes.
    """
    rng = np.random.default_rng(seed)
    is_test = np.zeros(otm.height, dtype=bool)
    for e in otm["expiry"].unique().sort().to_list():
        idx = np.flatnonzero(otm["expiry"] == e)
        if holdout_expiry is not None and e == holdout_expiry:
            is_test[idx] = True
            continue
        n_test = min(round(strike_fraction * idx.size), max(idx.size - min_train, 0))
        if n_test > 0:
            is_test[rng.choice(idx, size=n_test, replace=False)] = True
    mask = pl.Series("_test", is_test)
    return otm.filter(~mask), otm.filter(mask)


# --------------------------------------------------------------------------- pipeline


def clean_chain(chain: pl.DataFrame, cfg: SurfaceConfig, bucket_expiries: bool = True,
                rel_tol: float = 1e-12) -> CleanChain:
    """Full cleaning pipeline; see the module docstring."""
    report: dict[str, Any] = {"n_raw": chain.height}

    liquid, dropped = apply_liquidity_filters(chain, cfg.filters)
    report["dropped_liquidity"] = dropped
    report["n_liquid"] = liquid.height

    fb: ForwardBootstrap = cfg.forward_bootstrap
    forwards = bootstrap_forwards(liquid, fb)
    bad_fwd = forwards.filter(~pl.col("rate_ok") | (pl.col("method") == "underlying"))
    report["dropped_expiries_forward"] = bad_fwd["expiry"].to_list()
    forwards = forwards.filter(pl.col("rate_ok") & (pl.col("method") != "underlying"))

    viol = parity_violations(liquid, forwards)
    report["parity_violations"] = viol.height
    if viol.height:
        bad = viol.select("expiry", "strike").with_columns(pl.lit(True).alias("_bad"))
        liquid = liquid.join(bad, on=["expiry", "strike"], how="left") \
            .filter(pl.col("_bad").is_null()).drop("_bad")

    with_fwd = attach_forwards(liquid, forwards)
    otm = select_otm(with_fwd, cfg.filters.max_abs_log_moneyness)
    report["n_otm_before_arbitrage_gate"] = otm.height

    raw_report = raw_arbitrage_report(otm, rel_tol)
    report["raw_violations_by_expiry"] = raw_report

    clean_slices = []
    arb_drops = 0
    for (_,), sl in otm.group_by(["expiry"], maintain_order=True):
        if sl.height < 3:
            continue
        clean_sl, _, n_drop = enforce_slice(sl, rel_tol)
        arb_drops += n_drop
        clean_slices.append(clean_sl)
    report["dropped_arbitrage"] = arb_drops
    clean = pl.concat(clean_slices) if clean_slices else otm.clear()

    if bucket_expiries:
        exp_T = clean.select("expiry", "T").unique().sort("expiry")
        buckets = select_expiry_buckets(exp_T["expiry"].to_list(), exp_T["T"].to_list(),
                                        cfg.expiry_buckets)
        report["expiry_buckets"] = buckets
        clean = clean.filter(pl.col("expiry").is_in(list(buckets.values())))
        forwards = forwards.filter(pl.col("expiry").is_in(list(buckets.values())))

    clean = clean.select(OTM_COLUMNS).sort(["expiry", "strike"])
    post = raw_arbitrage_report(clean, rel_tol)
    report["post_clean_violations"] = int(post["total"].sum()) if post.height else 0
    report["post_parity_violations"] = parity_violations(
        liquid.join(clean.select("expiry", "strike").unique(), on=["expiry", "strike"]), forwards
    ).height
    report["n_clean"] = clean.height
    report["n_expiries"] = clean["expiry"].n_unique()
    return CleanChain(clean, forwards.sort("expiry"), report)

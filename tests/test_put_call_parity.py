"""Forward bootstrap and put-call parity invariants (pipeline step 1).

The offline snapshot embeds a known forward curve (6.5% basis over the index)
and a 4% USD discount rate, so the bootstrap can be checked against ground
truth, not only for internal consistency.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from volengine.data import (
    CleanChain,
    apply_liquidity_filters,
    attach_forwards,
    bootstrap_forwards,
    check_call_slice,
    parity_pairs,
    parity_violations,
    raw_arbitrage_report,
    select_otm,
)
from volengine.data.chain_cleaner import call_curve
from volengine.pricing import black76_price
from volengine.utils.config import SurfaceConfig

TRUE_RATE = 0.04


def _truth_by_expiry(truth: dict[str, Any], expiries: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    idx = [list(truth["expiry"]).index(e) for e in expiries]
    return truth["forward"][idx], truth["discount"][idx]


def test_parity_pairs_have_both_legs(raw_chain: pl.DataFrame) -> None:
    pairs = parity_pairs(raw_chain)
    assert pairs.height > 0
    for col in ("c_mid", "p_mid", "c_bid", "c_ask", "p_bid", "p_ask"):
        assert pairs[col].null_count() == 0, col
    assert pairs.select("expiry", "strike").is_duplicated().sum() == 0


def test_bootstrap_recovers_forward_and_discount(clean: CleanChain,
                                                 truth: dict[str, Any]) -> None:
    fw = clean.forwards
    F_true, D_true = _truth_by_expiry(truth, fw["expiry"].to_list())
    F, D = fw["F"].to_numpy(), fw["D"].to_numpy()
    assert np.max(np.abs(F / F_true - 1.0)) < 5e-4
    assert np.max(np.abs(D - D_true)) < 1e-3
    assert np.max(np.abs(fw["implied_rate"].to_numpy() - TRUE_RATE)) < 5e-3
    assert (fw["method"] == "term_structure").all()
    assert fw["rate_ok"].all()


def test_term_structure_shape(clean: CleanChain) -> None:
    fw = clean.forwards.sort("T")
    D = fw["D"].to_numpy()
    F = fw["F"].to_numpy()
    assert np.all((D > 0.0) & (D <= 1.0))
    assert np.all(np.diff(D) < 0.0), "discount factors must decrease with maturity"
    assert np.all(np.diff(F) > 0.0), "positive basis: forwards increase with maturity"
    basis = fw["basis_vs_index"].to_numpy()
    assert np.all((basis > 0.03) & (basis < 0.10))


def test_exact_parity_is_recovered_exactly(raw_chain: pl.DataFrame, surface_cfg: SurfaceConfig,
                                           truth: dict[str, Any]) -> None:
    """Quotes priced exactly from the true surface give F and D to ~1e-9."""
    liquid, _ = apply_liquidity_filters(raw_chain, surface_cfg.filters)
    F_true, D_true = _truth_by_expiry(truth, liquid["expiry"].to_list())
    K = liquid["strike"].to_numpy()
    T = liquid["T"].to_numpy()
    vol = truth["surface"].implied_vol(np.log(K / F_true), T)
    mid = black76_price(F_true, K, T, D_true, vol, liquid["is_call"].to_numpy())
    exact = liquid.with_columns(
        pl.Series("mid", mid), pl.Series("bid", mid * 0.995), pl.Series("ask", mid * 1.005)
    )
    fw = bootstrap_forwards(exact, surface_cfg.forward_bootstrap, smooth=False)
    fw = fw.filter(pl.col("method") == "raw")
    assert fw.height >= 6
    F_t, D_t = _truth_by_expiry(truth, fw["expiry"].to_list())
    assert np.max(np.abs(fw["F"].to_numpy() / F_t - 1.0)) < 1e-9
    assert np.max(np.abs(fw["D"].to_numpy() - D_t)) < 1e-9
    assert parity_violations(exact, fw).height == 0


def test_clean_chain_has_no_parity_or_static_violations(clean: CleanChain) -> None:
    rep = clean.report
    assert rep["post_clean_violations"] == 0
    assert rep["post_parity_violations"] == 0
    assert raw_arbitrage_report(clean.otm)["total"].sum() == 0
    for e in clean.expiries:
        sl = clean.slice(e).sort("strike")
        F, D = float(sl["F"][0]), float(sl["D"][0])
        K = sl["strike"].to_numpy()
        C = call_curve(K, sl["mid"].to_numpy(), sl["is_call"].to_numpy(), F, D)
        assert check_call_slice(K, C, F, D).total == 0, e


def test_planted_bad_quotes_are_detected_and_removed(clean: CleanChain) -> None:
    """The snapshot plants two crossed books and three stale (rich) quotes."""
    rep = clean.report
    assert rep["dropped_liquidity"].get("crossed_or_locked", 0) == 2
    assert rep["parity_violations"] + rep["dropped_arbitrage"] >= 3
    assert (clean.otm["bid"] < clean.otm["ask"]).all()
    assert clean.otm["instrument_name"].n_unique() == clean.otm.height


def test_otm_selection(clean: CleanChain) -> None:
    otm = clean.otm
    puts = otm.filter(~pl.col("is_call"))
    calls = otm.filter(pl.col("is_call"))
    assert (puts["strike"] < puts["F"]).all()
    assert (calls["strike"] >= calls["F"]).all()
    assert otm.select("expiry", "strike").is_duplicated().sum() == 0
    k = (otm["strike"] / otm["F"]).log()
    assert np.allclose(otm["k"].to_numpy(), k.to_numpy(), rtol=0, atol=1e-14)


def test_parity_residual_within_quoted_spread(raw_chain: pl.DataFrame, clean: CleanChain,
                                              surface_cfg: SurfaceConfig) -> None:
    liquid, _ = apply_liquidity_filters(raw_chain, surface_cfg.filters)
    pairs = parity_pairs(liquid).join(clean.forwards.select("expiry", "F", "D"), on="expiry")
    resid = (pairs["c_mid"] - pairs["p_mid"]
             - pairs["D"] * (pairs["F"] - pairs["strike"])).abs().to_numpy()
    half = 0.5 * ((pairs["c_ask"] - pairs["c_bid"]) + (pairs["p_ask"] - pairs["p_bid"])).to_numpy()
    assert np.mean(resid <= half) > 0.97


def test_parity_violation_detected(clean: CleanChain, raw_chain: pl.DataFrame,
                                   surface_cfg: SurfaceConfig) -> None:
    liquid, _ = apply_liquidity_filters(raw_chain, surface_cfg.filters)
    liquid = liquid.join(clean.forwards.select("expiry"), on="expiry")
    base = parity_violations(liquid, clean.forwards).height
    pairs = parity_pairs(liquid)
    target = pairs.row(pairs.height // 2, named=True)
    bump = 0.5 * target["c_mid"] + 50.0
    is_target = (pl.col("expiry") == target["expiry"]) & (pl.col("strike") == target["strike"]) \
        & pl.col("is_call")
    rich = liquid.with_columns(
        pl.when(is_target).then(pl.col("bid") + bump).otherwise(pl.col("bid")).alias("bid"),
        pl.when(is_target).then(pl.col("ask") + bump).otherwise(pl.col("ask")).alias("ask"),
        pl.when(is_target).then(pl.col("mid") + bump).otherwise(pl.col("mid")).alias("mid"),
    )
    assert parity_violations(rich, clean.forwards).height == base + 1


@pytest.mark.parametrize("kind", ["monotone", "convexity", "upper_bound"])
def test_check_call_slice_detects_violations(kind: str) -> None:
    F, D, T = 100_000.0, 0.99, 0.25
    K = np.linspace(70_000.0, 140_000.0, 15)
    C = black76_price(F, K, T, D, 0.6, True)
    assert check_call_slice(K, C, F, D).total == 0
    bad = C.copy()
    if kind == "monotone":
        bad[8] = bad[7] + 1.0
    elif kind == "convexity":
        bad[7] = 0.5 * (bad[6] + bad[8]) + 50.0
    else:
        bad[0] = D * F * 1.01
    v = check_call_slice(K, bad, F, D)
    assert v.total > 0
    flags = {"monotone": v.monotone, "convexity": v.convexity, "upper_bound": v.bounds}[kind]
    assert flags.any()


def test_attach_forwards_log_moneyness(raw_chain: pl.DataFrame, clean: CleanChain) -> None:
    joined = attach_forwards(raw_chain, clean.forwards)
    otm = select_otm(joined)
    assert set(otm["expiry"].unique().to_list()) <= set(clean.forwards["expiry"].to_list())
    assert np.allclose(otm["k"].to_numpy(),
                       np.log(otm["strike"].to_numpy() / otm["F"].to_numpy()))

"""Static-arbitrage gates, Dupire extraction and out-of-sample smile fit.

Gates covered here:

* calendar monotonicity dw/dT >= 0 and Gatheral's g(k) >= 0 on dense meshes,
  with planted violations caught and Dupire extraction blocked;
* out-of-sample generalisation: 20% of strikes per expiry plus one
  intermediate expiry are held out; SABR and Heston are refitted on the rest
  and their held-out IV RMSE (vol basis points) is asserted and reported.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from volengine.calibration import (
    SabrSurfaceFit,
    StaticArbitrageError,
    calibrate_heston,
    calibrate_sabr_surface,
    check_slice,
    check_surface,
    default_mesh,
    dupire_local_vol,
    enforce_gate,
    heston_model_ivs,
)
from volengine.pricing import SliceInterpolatedSurface, gatheral_g, local_variance
from volengine.utils.config import ArbitrageSection, SurfaceConfig

# Out-of-sample thresholds (vol bp). Bid-ask IV spreads on the snapshot are
# 50-300 bp wide, so these are well inside the quoted market.
SABR_OOS_STRIKE_BP = 40.0
SABR_OOS_EXPIRY_BP = 80.0
HESTON_OOS_BP = 150.0


def flat_surface(vol: float) -> SliceInterpolatedSurface:
    return SliceInterpolatedSurface([0.1, 1.0], [lambda k: np.full_like(k, vol)] * 2)


def test_gatheral_g_closed_forms() -> None:
    k = np.linspace(-1.0, 1.0, 11)
    np.testing.assert_allclose(gatheral_g(k, np.full(11, 0.3), np.zeros(11), np.zeros(11)), 1.0)
    # Linear-in-k total variance w = a + b k has g = (1 - k b / 2w)^2 - b^2/4 (1/w + 1/4).
    a, b = 0.2, 0.05
    w = a + b * k
    expect = (1 - k * b / (2 * w)) ** 2 - b**2 / 4 * (1 / w + 0.25)
    np.testing.assert_allclose(gatheral_g(k, w, np.full(11, b), np.zeros(11)), expect,
                               rtol=1e-14)


def test_true_ssvi_surface_passes_both_gates(truth: dict[str, Any]) -> None:
    ssvi = truth["surface"]
    k = np.linspace(-1.5, 1.5, 151)
    T = np.linspace(0.01, 2.0, 60)
    rep = check_surface(ssvi.total_variance, k, T, ArbitrageSection())
    assert rep.passed, rep.summary()
    assert rep.min_g > 0.0 and rep.min_w_T > 0.0


def test_flat_surface_local_vol_equals_implied_vol() -> None:
    k = np.linspace(-0.8, 0.8, 41)
    T = np.linspace(0.2, 0.9, 8)
    lv, rep = dupire_local_vol(flat_surface(0.55), k, T)
    assert rep.passed
    np.testing.assert_allclose(lv.local_vol, 0.55, rtol=1e-6)


def test_calibrated_sabr_surface_passes_gates(sabr_fit: SabrSurfaceFit,
                                              surface_cfg: SurfaceConfig) -> None:
    surf = sabr_fit.surface()
    kg, Tg = default_mesh(surface_cfg.arbitrage, sabr_fit.slices[0].T, sabr_fit.slices[-1].T)
    rep = check_surface(surf, kg, Tg, surface_cfg.arbitrage)
    assert rep.passed, rep.summary()
    assert rep.violation_rate == 0.0
    lv, _ = dupire_local_vol(surf, kg, Tg, surface_cfg.arbitrage)
    assert np.all(np.isfinite(lv.local_vol)) and np.all(lv.local_vol > 0.0)


def test_calendar_monotonicity_on_market_slices(sabr_fit: SabrSurfaceFit) -> None:
    """Total variance increases with expiry at every fixed log-moneyness."""
    k = np.linspace(-0.6, 0.6, 61)
    w = np.array([s.vol_k(k) ** 2 * s.T for s in sorted(sabr_fit.slices, key=lambda s: s.T)])
    assert np.all(np.diff(w, axis=0) > 0.0)


def test_planted_calendar_arbitrage_is_blocked() -> None:
    """A short expiry with more total variance than a later one."""
    surf = SliceInterpolatedSurface([0.25, 0.5], [lambda k: np.full_like(k, 0.9),
                                                  lambda k: np.full_like(k, 0.5)])
    k = np.linspace(-0.5, 0.5, 21)
    T = np.linspace(0.26, 0.49, 10)
    rep = check_surface(surf, k, T)
    assert rep.calendar_violations == rep.n_points
    assert rep.butterfly_violations == 0
    with pytest.raises(StaticArbitrageError):
        enforce_gate(rep)
    with pytest.raises(StaticArbitrageError):
        dupire_local_vol(surf, k, T)


def test_planted_butterfly_arbitrage_is_blocked() -> None:
    """A smile whose total variance has a sharp dip near ATM: w'' << 0 gives g < 0."""
    def smile(k: np.ndarray) -> np.ndarray:
        return 0.6 - 0.25 * np.exp(-(k / 0.05) ** 2)

    k = np.linspace(-0.5, 0.5, 201)
    rep = check_slice(lambda kk, TT: smile(kk) ** 2 * TT, 0.5, k)
    assert rep.butterfly_violations > 0
    assert rep.calendar_violations == 0
    assert rep.min_g < 0.0
    lv = local_variance(SliceInterpolatedSurface([0.5, 1.0], [smile, smile]), k,
                        np.array([0.75]))
    assert np.isnan(lv.local_var).any() or (lv.local_var < 0).any()


def test_gate_report_can_be_non_blocking() -> None:
    surf = SliceInterpolatedSurface([0.25, 0.5], [lambda k: np.full_like(k, 0.9),
                                                  lambda k: np.full_like(k, 0.5)])
    rep = enforce_gate(check_surface(surf, np.linspace(-0.2, 0.2, 5), np.array([0.3, 0.4])),
                       block=False)
    assert not rep.passed
    assert "FAILED" in rep.summary()


# --------------------------------------------------------------------------- out-of-sample


def _rmse_bp(model: np.ndarray, market: np.ndarray) -> float:
    return float(1e4 * np.sqrt(np.mean((model - market) ** 2)))


def test_holdout_split_shape(holdout: tuple[pl.DataFrame, pl.DataFrame, Any],
                             quotes: pl.DataFrame) -> None:
    train, test, mid_expiry = holdout
    assert train.height + test.height == quotes.height
    assert mid_expiry not in set(train["expiry"].to_list())
    in_sample_expiries = test.filter(pl.col("expiry") != mid_expiry)
    share = in_sample_expiries.height / (train.height + in_sample_expiries.height)
    assert 0.12 < share < 0.25


def test_out_of_sample_sabr(holdout: tuple[pl.DataFrame, pl.DataFrame, Any],
                            surface_cfg: SurfaceConfig,
                            record_property: Any) -> None:
    train, test, mid_expiry = holdout
    fit = calibrate_sabr_surface(train, surface_cfg.sabr)
    surf = fit.surface()
    model = surf.implied_vol(test["k"].to_numpy(), test["T"].to_numpy())
    market = test["iv_mid"].to_numpy()
    is_mid = (test["expiry"] == mid_expiry).to_numpy()
    strikes_bp = _rmse_bp(model[~is_mid], market[~is_mid])
    expiry_bp = _rmse_bp(model[is_mid], market[is_mid])
    record_property("sabr_oos_strike_rmse_bp", round(strikes_bp, 2))
    record_property("sabr_oos_expiry_rmse_bp", round(expiry_bp, 2))
    print(f"\nSABR out-of-sample IV RMSE: held-out strikes {strikes_bp:.1f} bp, "
          f"held-out expiry {expiry_bp:.1f} bp")
    assert strikes_bp < SABR_OOS_STRIKE_BP
    assert expiry_bp < SABR_OOS_EXPIRY_BP


def test_out_of_sample_heston(holdout: tuple[pl.DataFrame, pl.DataFrame, Any],
                              surface_cfg: SurfaceConfig, record_property: Any) -> None:
    train, test, _ = holdout
    fit = calibrate_heston(train, surface_cfg.heston)
    assert fit.success
    model = heston_model_ivs(test, fit.params, surface_cfg.heston)
    oos_bp = _rmse_bp(model, test["iv_mid"].to_numpy())
    record_property("heston_oos_rmse_bp", round(oos_bp, 2))
    print(f"\nHeston out-of-sample IV RMSE: {oos_bp:.1f} bp "
          f"(in-sample {fit.rmse_iv_bp:.1f} bp, Feller ratio {fit.feller_ratio:.2f})")
    assert oos_bp < HESTON_OOS_BP
    assert oos_bp < 2.0 * fit.rmse_iv_bp + 20.0


def test_in_sample_fits_within_quoted_spreads(sabr_fit: SabrSurfaceFit, quotes: pl.DataFrame,
                                              heston_fit: Any) -> None:
    median_spread_bp = 1e4 * float(np.nanmedian(quotes["dsigma"].to_numpy()))
    assert max(s.rmse_bp for s in sabr_fit.slices) < 0.5 * median_spread_bp
    assert heston_fit.rmse_iv_bp < 2.0 * median_spread_bp
    assert heston_fit.wall_ms < 2_000.0

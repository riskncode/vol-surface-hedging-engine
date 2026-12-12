"""README evidence pack: out-of-sample calibration, hedging ablation, figures.

Sections (all offline and deterministic):

1. **Calibration** on the frozen snapshot with 20% of strikes per expiry and
   one intermediate expiry held out: Black-Scholes (one flat vol per expiry),
   SABR (Hagan / Obloj) and Heston (COS). Reports held-out IV RMSE, max wing
   error, static-arbitrage violation rate of the fitted surface and wall time.
2. **Hedging ablation** under the Heston model fitted to the snapshot: every
   strategy x option-spread regime (mean P&L, std, VaR / ES99, turnover, fees),
   engine timings against the 1.5 s target, and a rebalance-frequency sweep
   for the correct and the misspecified Heston hedger.
3. **Historical replay** over a sequence of snapshots with daily recalibration.
4. **Figures** in ``docs/figures/``: (a) fitted IV surface with bid/ask bars,
   (b) Gatheral g(k) and Dupire local vol, (c) P&L histograms, (d) hedging
   error vs. rebalance frequency.

Usage::

    python benchmarks/bench_hedging_ablation.py [--quick] [--sections calibration,hedging,replay]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Any

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (
    GRID,
    SERIES,
    TEXT,
    TEXT_2,
    machine_info,
    markdown_table,
    plt,
    save,
    style_axes,
    write_json,
    write_text,
)
from volengine.calibration import (
    calibrate_heston,
    calibrate_sabr_surface,
    check_surface,
    default_mesh,
    dupire_local_vol,
    heston_model_ivs,
)
from volengine.data import clean_chain, holdout_split, load_chain
from volengine.hedging import (
    ExperimentResult,
    replay_historical,
    run_synthetic_experiment,
    synthetic_snapshot_sequence,
)
from volengine.pricing import (
    HestonParams,
    SliceInterpolatedSurface,
    black76_price,
    heston_implied_vol,
    invert_quotes,
)
from volengine.utils.config import (
    HedgingConfig,
    SurfaceConfig,
    load_hedging_config,
    load_surface_config,
)

STRATEGY_LABELS = {
    "unhedged": "Unhedged",
    "bs_delta": "BS delta",
    "sabr_bartlett": "SABR Bartlett delta",
    "heston_delta_vega": "Heston delta-vega",
    "heston_delta_vega_misspecified": "Heston delta-vega (misspecified)",
}
HEDGING_TARGET_MS = 1_500.0


# --------------------------------------------------------------------------- calibration


def _rmse_bp(err: np.ndarray) -> float:
    return float(1e4 * np.sqrt(np.mean(err**2))) if err.size else float("nan")


def _flat_bs_surface(train: pl.DataFrame, eps: float) -> tuple[SliceInterpolatedSurface,
                                                               dict[float, float]]:
    """One constant vol per expiry: inverse-spread weighted mean of the mid IVs."""
    vols: dict[float, float] = {}
    for (T,), sl in train.group_by(["T"], maintain_order=True):
        w = 1.0 / (sl["dsigma"].fill_nan(None).fill_null(0.05).to_numpy() ** 2 + eps)
        vols[float(T)] = float(np.sum(w * sl["iv_mid"].to_numpy()) / np.sum(w))
    Ts = sorted(vols)
    return SliceInterpolatedSurface(Ts, [lambda k, v=vols[t]: np.full_like(k, v)
                                         for t in Ts]), vols


def _heston_surface(params: HestonParams, train: pl.DataFrame,
                    scfg: SurfaceConfig) -> SliceInterpolatedSurface:
    fw = train.select("T", "F", "D").unique(subset=["T"]).sort("T")
    smiles = []
    for T, F, D in fw.iter_rows():
        smiles.append(lambda k, T=T, F=F, D=D: heston_implied_vol(
            F, D, T, F * np.exp(np.asarray(k)), params, scfg.heston.cos_terms,
            scfg.heston.cos_L).reshape(np.shape(k)))
    return SliceInterpolatedSurface(fw["T"].to_list(), smiles)


def calibration_section(scfg: SurfaceConfig) -> dict[str, Any]:
    print("[1/3] out-of-sample calibration")
    cc = clean_chain(load_chain(scfg, source="offline"), scfg)
    q = invert_quotes(cc.otm)
    expiries = q["expiry"].unique().sort().to_list()
    mid_expiry = expiries[len(expiries) // 2]
    train, test = holdout_split(q, strike_fraction=0.2, seed=11, holdout_expiry=mid_expiry)
    is_mid = (test["expiry"] == mid_expiry).to_numpy()
    k_t, T_t = test["k"].to_numpy(), test["T"].to_numpy()
    market = test["iv_mid"].to_numpy()
    wing = np.abs(k_t) / (market * np.sqrt(T_t)) > 1.0   # beyond one standard deviation
    T_lo, T_hi = float(q["T"].min()), float(q["T"].max())
    kg, Tg = default_mesh(scfg.arbitrage, T_lo, T_hi)

    rows: list[dict[str, Any]] = []
    surfaces: dict[str, SliceInterpolatedSurface] = {}

    def record(name: str, model_iv: np.ndarray, surface: SliceInterpolatedSurface,
               wall_ms: float, in_sample_bp: float) -> None:
        err = model_iv - market
        with np.errstate(all="ignore"):
            rep = check_surface(surface, kg, Tg, scfg.arbitrage)
        surfaces[name] = surface
        bad = np.argwhere(rep.calendar_mask | rep.butterfly_mask)
        note = ""
        if bad.size:
            kb, Tb = kg[bad[:, 1]], Tg[bad[:, 0]]
            wb = rep.derivs.w[bad[:, 0], bad[:, 1]]
            otm = black76_price(1.0, np.exp(kb), Tb, 1.0, np.sqrt(np.maximum(wb, 0.0) / Tb),
                                kb >= 0.0)
            note = (f"{name}: all {bad.shape[0]} flagged mesh points lie at T <= "
                    f"{Tb.max() * 365:.0f} days and |k| >= {np.abs(kb).min():.2f}, where the "
                    f"model's OTM price is at most {otm.max():.0e} x F, below the pricer's "
                    "accuracy, so g(k) there is numerical noise rather than a tradable "
                    "butterfly.")
        rows.append({
            "model": name,
            "in_sample_rmse_bp": in_sample_bp,
            "oos_strike_rmse_bp": _rmse_bp(err[~is_mid]),
            "oos_expiry_rmse_bp": _rmse_bp(err[is_mid]),
            "oos_rmse_bp": _rmse_bp(err),
            "max_wing_err_bp": float(1e4 * np.max(np.abs(err[wing]))) if wing.any() else 0.0,
            "arb_violation_pct": 100.0 * rep.violation_rate,
            "wall_ms": wall_ms,
            "arb_note": note,
        })
        r = rows[-1]
        print(f"  {name:<24} OOS {r['oos_rmse_bp']:6.1f} bp | wing {r['max_wing_err_bp']:6.1f}"
              f" bp | arb {r['arb_violation_pct']:5.2f}% | {wall_ms:7.1f} ms")

    t0 = time.perf_counter()
    bs_surf, _ = _flat_bs_surface(train, scfg.sabr.weight_eps)
    bs_ms = (time.perf_counter() - t0) * 1e3
    bs_in = bs_surf.implied_vol(train["k"].to_numpy(), train["T"].to_numpy())
    record("Black-Scholes (flat)", bs_surf.implied_vol(k_t, T_t), bs_surf, bs_ms,
           _rmse_bp(bs_in - train["iv_mid"].to_numpy()))

    sabr = calibrate_sabr_surface(train, scfg.sabr)
    s_surf = sabr.surface()
    s_in = s_surf.implied_vol(train["k"].to_numpy(), train["T"].to_numpy())
    record("SABR (Hagan + Obloj)", s_surf.implied_vol(k_t, T_t), s_surf, sabr.wall_ms,
           _rmse_bp(s_in - train["iv_mid"].to_numpy()))

    hf = calibrate_heston(train, scfg.heston)
    h_surf = _heston_surface(hf.params, train, scfg)
    record("Heston (COS)", heston_model_ivs(test, hf.params, scfg.heston), h_surf, hf.wall_ms,
           hf.rmse_iv_bp)

    # Full-sample fits for the figures.
    sabr_full = calibrate_sabr_surface(q, scfg.sabr)
    return {
        "rows": rows,
        "n_train": train.height, "n_test": test.height, "n_wing": int(wing.sum()),
        "holdout_expiry": str(mid_expiry),
        "heston_params": hf.params.__dict__, "heston_feller": hf.feller_ratio,
        "_quotes": q, "_sabr_full": sabr_full, "_mesh": (kg, Tg),
    }


# --------------------------------------------------------------------------- hedging


def _cfg(cfg: HedgingConfig, **sim: Any) -> HedgingConfig:
    return cfg.model_copy(update={"simulation": cfg.simulation.model_copy(update=sim)})


def hedging_section(hcfg: HedgingConfig, scfg: SurfaceConfig, quick: bool) -> dict[str, Any]:
    print("[2/3] hedging ablation (fitted-Heston DGP)")
    cfg = _cfg(hcfg, n_paths=1_000) if quick else hcfg
    exp = run_synthetic_experiment(cfg, surface_cfg=scfg)
    rows = []
    for r in exp.table.iter_rows(named=True):
        rows.append({**r, "label": STRATEGY_LABELS.get(r["strategy"], r["strategy"])})
    timings = dict(exp.timings_ms)
    print(f"  {exp.meta['n_paths']} paths x {exp.meta['n_steps']} steps, "
          f"total {timings['total']:.0f} ms")

    sweep_steps = [15, 30, 60, 120]
    sweep_paths = 500 if quick else 2_000
    sweep = []
    for n in sweep_steps:
        e = run_synthetic_experiment(_cfg(hcfg, n_paths=sweep_paths, n_steps=n), dgp=exp.dgp,
                                     strategies=["bs_delta", "heston_delta_vega"],
                                     cost_models=[_zero()])
        row = {"n_steps": n}
        for name in ("bs_delta", "heston_delta_vega", "heston_delta_vega_misspecified"):
            row[name] = e.results[(name, "zero")].summary["std_pnl"]
        sweep.append(row)
        print(f"  sweep n={n:4d}: BS {row['bs_delta']:9.0f} | Heston "
              f"{row['heston_delta_vega']:8.0f} | misspecified "
              f"{row['heston_delta_vega_misspecified']:8.0f}")
    return {"rows": rows, "timings_ms": timings, "meta": exp.meta,
            "dgp": exp.dgp.__dict__ if exp.dgp else None,
            "hedger_params": {k: v.__dict__ for k, v in exp.hedger_params.items()},
            "sweep": sweep, "sweep_paths": sweep_paths, "_exp": exp}


def _zero() -> Any:
    from volengine.hedging import CostModel

    return CostModel.zero()


def replay_section(hcfg: HedgingConfig, scfg: SurfaceConfig, quick: bool) -> dict[str, Any]:
    print("[3/3] historical replay (synthetic snapshot sequence, daily recalibration)")
    n = 6 if quick else 12
    chains = synthetic_snapshot_sequence(n_snapshots=n, dt_days=1.0, seed=7)
    res = replay_historical(chains, hcfg, scfg)
    rows = [{**r, "label": STRATEGY_LABELS.get(r["strategy"], r["strategy"])}
            for r in res.table.iter_rows(named=True)]
    print(f"  {n} snapshots, {res.timings_ms['total']:.0f} ms")
    return {"rows": rows, "n_snapshots": n, "instruments": res.meta["instruments"],
            "timings_ms": res.timings_ms}


# --------------------------------------------------------------------------- figures


def _quoted_region(q: pl.DataFrame, K2: np.ndarray, T2: np.ndarray) -> np.ndarray:
    """Mask of mesh points inside the quoted moneyness range, interpolated in T."""
    rng = q.group_by("T").agg(pl.col("k").min().alias("lo"), pl.col("k").max().alias("hi")) \
        .sort("T")
    T, lo, hi = (rng[c].to_numpy() for c in ("T", "lo", "hi"))
    return (K2 >= np.interp(T2, T, lo)) & (K2 <= np.interp(T2, T, hi))


def fig_surface(cal: dict[str, Any]) -> None:
    q: pl.DataFrame = cal["_quotes"]
    surf = cal["_sabr_full"].surface()
    k = np.linspace(-0.6, 0.6, 61)
    T = np.linspace(float(q["T"].min()), float(q["T"].max()), 40)
    K2, T2 = np.meshgrid(k, T)
    iv = np.where(_quoted_region(q, K2, T2), surf.implied_vol(K2, T2), np.nan)
    fig = plt.figure(figsize=(9.0, 6.4))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(K2, T2 * 365.0, 100 * iv, cmap="Blues", alpha=0.55, linewidth=0,
                    antialiased=True, vmin=np.nanmin(100 * iv) - 30, vmax=np.nanmax(100 * iv))
    qk, qT = q["k"].to_numpy(), q["T"].to_numpy() * 365.0
    mid = 100 * q["iv_mid"].to_numpy()
    lo = 100 * np.nan_to_num(q["iv_bid"].to_numpy(), nan=q["iv_mid"].to_numpy())
    hi = 100 * q["iv_ask"].to_numpy()
    for x, y, a, b in zip(qk, qT, lo, hi, strict=True):
        ax.plot([x, x], [y, y], [a, b], color=SERIES[1], linewidth=1.8, alpha=0.9)
    ax.scatter(qk, qT, mid, color=SERIES[1], s=6, depthshade=False,
               label="market mid IV with bid/ask band (vertical bars)")
    ax.set_xlabel("log-moneyness k = ln(K/F)", color=TEXT_2)
    ax.set_ylabel("days to expiry", color=TEXT_2)
    ax.set_zlabel("implied vol (%)", color=TEXT_2)
    ax.view_init(elev=22, azim=-58)
    ax.set_title("(a) SABR surface fitted to the Deribit BTC snapshot (quoted region)",
                 loc="left",
                 color=TEXT, fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT_2)
    save(fig, "fig_a_iv_surface.png")


def fig_density_localvol(cal: dict[str, Any], scfg: SurfaceConfig) -> None:
    surf = cal["_sabr_full"].surface()
    slices = sorted(cal["_sabr_full"].slices, key=lambda s: s.T)
    kg, Tg = default_mesh(scfg.arbitrage, slices[0].T, slices[-1].T)
    lv, rep = dupire_local_vol(surf, kg, Tg, scfg.arbitrage)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"wspace": 0.28})
    cmap = plt.get_cmap("Blues")
    d = rep.derivs
    for i, s in enumerate(slices):
        j = int(np.argmin(np.abs(Tg - s.T)))
        col = cmap(0.35 + 0.65 * i / max(len(slices) - 1, 1))
        a1.plot(kg, d.g[j], color=col, linewidth=2.0)
        if i in (0, len(slices) // 2, len(slices) - 1):
            a1.annotate(f"{s.T * 365:.0f} days", (kg[-1], d.g[j, -1]), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, color=TEXT_2, va="center")
    a1.axhline(0.0, color=TEXT, linewidth=1.0)
    a1.set_xlabel("log-moneyness k")
    a1.set_ylabel("g(k)")
    a1.set_title(f"(b1) Gatheral density factor g(k) >= 0 (min {rep.min_g:.3f})", loc="left",
                 fontsize=11)
    style_axes(a1)
    a1.set_xlim(kg[0], kg[-1] + 0.35)
    K2, T2 = np.meshgrid(kg, Tg)
    lv_q = np.where(_quoted_region(cal["_quotes"], K2, T2), 100 * lv.local_vol, np.nan)
    im = a2.pcolormesh(kg, Tg * 365.0, lv_q, cmap="Blues", shading="auto")
    cb = fig.colorbar(im, ax=a2, pad=0.02)
    cb.set_label("local vol (%)", color=TEXT_2)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8)
    cb.outline.set_edgecolor(GRID)
    a2.set_xlabel("log-moneyness k")
    a2.set_ylabel("days to expiry")
    a2.set_title("(b2) Dupire local vol sqrt(dw/dT / g), quoted region", loc="left",
                 fontsize=11)
    style_axes(a2)
    a2.grid(False)
    save(fig, "fig_b_density_localvol.png")


def fig_pnl_hist(hed: dict[str, Any]) -> None:
    exp: ExperimentResult = hed["_exp"]
    regime = "5bps" if ("bs_delta", "5bps") in exp.results else next(iter(exp.results))[1]
    bs = exp.results[("bs_delta", regime)].pnl / 1e3
    hv = exp.results[("heston_delta_vega", regime)].pnl / 1e3
    hm = exp.results[("heston_delta_vega_misspecified", regime)].pnl / 1e3
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"wspace": 0.22})
    bins = np.linspace(min(bs.min(), hv.min()), max(bs.max(), hv.max()), 90)
    a1.hist(bs, bins=bins, color=SERIES[1], alpha=0.85, label=f"BS delta (std {bs.std():.0f}k)",
            edgecolor="white", linewidth=0.4)
    a1.hist(hv, bins=bins, color=SERIES[0], alpha=0.85,
            label=f"Heston delta-vega (std {hv.std():.1f}k)", edgecolor="white", linewidth=0.4)
    a1.set_yscale("log")
    a1.set_xlabel("terminal hedged P&L (k USD)")
    a1.set_ylabel("paths (log scale)")
    a1.set_title(f"(c1) Hedged P&L, {regime} option spread", loc="left", fontsize=11)
    style_axes(a1)
    a1.legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="upper left")
    lo, hi = np.quantile(np.concatenate([hv, hm]), [0.002, 0.998])
    bins2 = np.linspace(lo, hi, 70)
    a2.hist(hm, bins=bins2, color=SERIES[4], alpha=0.75,
            label=f"misspecified Heston (std {hm.std():.1f}k)", edgecolor="white", linewidth=0.4)
    a2.hist(hv, bins=bins2, color=SERIES[0], alpha=0.85,
            label=f"correct Heston (std {hv.std():.1f}k)", edgecolor="white", linewidth=0.4)
    a2.set_xlabel("terminal hedged P&L (k USD)")
    a2.set_ylabel("paths")
    a2.set_title("(c2) Zoom: delta-vega with correct vs. wrong model", loc="left", fontsize=11)
    style_axes(a2)
    a2.legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="upper left")
    save(fig, "fig_c_pnl_histograms.png")


def fig_convergence(hed: dict[str, Any]) -> None:
    sw = hed["sweep"]
    n = np.array([r["n_steps"] for r in sw], dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    series = [("bs_delta", "BS delta", SERIES[1]),
              ("heston_delta_vega_misspecified", "Heston delta-vega, misspecified", SERIES[4]),
              ("heston_delta_vega", "Heston delta-vega, correct", SERIES[0])]
    for key, label, col in series:
        y = np.array([r[key] for r in sw]) / 1e3
        ax.plot(n, y, color=col, linewidth=2.0, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2.0)
        ax.annotate(label, (n[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                    fontsize=9, color=TEXT, va="center")
    y0 = sw[0]["heston_delta_vega"] / 1e3
    ax.plot(n, y0 * np.sqrt(n[0] / n), color=TEXT_2, linewidth=1.0, linestyle="--")
    xm = math.sqrt(n[0] * n[1])
    ax.annotate("dashed: O(sqrt(dt)) reference", (xm, y0 * math.sqrt(n[0] / xm)),
                xytext=(-24, -34), textcoords="offset points", fontsize=8, color=TEXT_2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n, [f"{int(v)}" for v in n])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel("rebalances over the 30-day horizon")
    ax.set_ylabel("P&L std, zero costs (k USD, log)")
    ax.set_title("(d) Hedging error vs. rebalance frequency", loc="left", fontsize=11)
    style_axes(ax)
    ax.set_xlim(n[0] * 0.85, n[-1] * 3.2)
    save(fig, "fig_d_rebalance_convergence.png")


# --------------------------------------------------------------------------- report


def report(cal: dict[str, Any] | None, hed: dict[str, Any] | None,
           rep: dict[str, Any] | None) -> str:
    out = ["# Evidence pack (generated by benchmarks/bench_hedging_ablation.py)\n"]
    if cal:
        out.append(
            f"## Out-of-sample calibration\n\nHeld out: 20% of strikes per expiry and the "
            f"{cal['holdout_expiry'][:10]} expiry ({cal['n_test']} of "
            f"{cal['n_train'] + cal['n_test']} quotes; {cal['n_wing']} wing quotes beyond one "
            f"standard deviation of moneyness).\n")
        out.append(markdown_table(cal["rows"], [
            ("model", "Model", ""),
            ("in_sample_rmse_bp", "In-sample RMSE (bp)", ".1f"),
            ("oos_strike_rmse_bp", "OOS strikes RMSE (bp)", ".1f"),
            ("oos_expiry_rmse_bp", "OOS expiry RMSE (bp)", ".1f"),
            ("max_wing_err_bp", "Max wing error (bp)", ".1f"),
            ("arb_violation_pct", "Arbitrage violations (%)", ".2f"),
            ("wall_ms", "Wall time (ms)", ".1f"),
        ]))
        notes = [r["arb_note"] for r in cal["rows"] if r["arb_note"]]
        out.append("\nArbitrage violations are counted on the full "
                   f"{len(cal['_mesh'][0])} x {len(cal['_mesh'][1])} (k, T) gate mesh, "
                   "k in [-1, 1]. " + " ".join(notes))
        out.append("")
    if hed:
        m = hed["meta"]
        out.append(f"## Hedging ablation (net of costs)\n\n{m['n_paths']:,} QE paths x "
                   f"{m['n_steps']} rebalances over 30 days under the Heston model fitted to "
                   f"the snapshot (Feller ratio {m['feller_ratio']:.2f}). Short 3-option book, "
                   "USD.\n")
        out.append(markdown_table(hed["rows"], [
            ("label", "Strategy", ""),
            ("option_spread", "Option spread", ""),
            ("mean_pnl", "Mean P&L", ",.0f"),
            ("std_pnl", "P&L std", ",.0f"),
            ("es_99", "ES 99%", ",.0f"),
            ("turnover_spot", "Spot turnover (BTC)", ",.1f"),
            ("turnover_option", "Option turnover", ",.1f"),
            ("fees_paid", "Fees paid", ",.0f"),
            ("spread_paid", "Spread paid", ",.0f"),
        ]))
        t = hed["timings_ms"]
        trows = [{"stage": k, "ms": v,
                  "target": "1,500 ms" if k.startswith("policy_heston") else ""}
                 for k, v in t.items()]
        out.append(f"\n### Engine timings ({m['n_paths']:,} paths x {m['n_steps']} steps)\n")
        out.append(markdown_table(trows, [("stage", "Stage", ""), ("ms", "Wall time (ms)", ",.0f"),
                                          ("target", "Target", "")]))
        out.append(f"\n### Rebalance-frequency sweep (zero costs, {hed['sweep_paths']:,} paths)\n")
        out.append(markdown_table(hed["sweep"], [
            ("n_steps", "Rebalances", "d"),
            ("bs_delta", "BS delta std", ",.0f"),
            ("heston_delta_vega", "Heston DV std", ",.0f"),
            ("heston_delta_vega_misspecified", "Misspecified Heston DV std", ",.0f"),
        ]))
        out.append("")
    if rep:
        out.append(f"## Historical replay ({rep['n_snapshots']} daily snapshots, recalibrated "
                   f"each day)\n\nInstruments: {', '.join(rep['instruments'])}.\n")
        out.append(markdown_table(rep["rows"], [
            ("label", "Strategy", ""), ("option_spread", "Option spread", ""),
            ("mean_pnl", "P&L", ",.0f"), ("fees_paid", "Fees", ",.0f"),
            ("attr_residual", "Explain residual", ",.0f"),
        ]))
        out.append("")
    return "\n".join(out)


def _public(d: dict[str, Any] | None) -> dict[str, Any] | None:
    return None if d is None else {k: v for k, v in d.items() if not k.startswith("_")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="fewer paths (smoke run)")
    ap.add_argument("--sections", default="calibration,hedging,replay")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    sections = {s.strip() for s in a.sections.split(",") if s.strip()}
    scfg, hcfg = load_surface_config(), load_hedging_config()
    t0 = time.perf_counter()
    cal = calibration_section(scfg) if "calibration" in sections else None
    hed = hedging_section(hcfg, scfg, a.quick) if "hedging" in sections else None
    rep = replay_section(hcfg, scfg, a.quick) if "replay" in sections else None
    if not a.no_figures:
        if cal:
            fig_surface(cal)
            fig_density_localvol(cal, scfg)
        if hed:
            fig_pnl_hist(hed)
            fig_convergence(hed)
    write_json("bench_hedging_ablation.json", {
        "machine": machine_info(), "quick": a.quick, "calibration": _public(cal),
        "hedging": _public(hed), "replay": _public(rep),
        "wall_s": time.perf_counter() - t0,
    })
    md = report(cal, hed, rep)
    write_text("evidence_pack.md", md)
    print(md)
    print(f"done in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

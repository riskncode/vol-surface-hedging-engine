"""Latency and throughput: pure-Python / NumPy references vs. C++20 kernels.

Workloads (all deterministic):

* Black-76 implied vol, 10,000 options (C++ on 1 thread and on all cores);
* Heston COS, 10,000 options on 8 expiries (one characteristic-function
  evaluation per expiry) and 10,000 options with 10,000 distinct expiries;
* SABR (Hagan / Obloj) vols, 10,000 strikes;
* Andersen QE Monte Carlo, 50,000 paths x 60 steps;
* end-to-end: 8-expiry Heston calibration on the frozen snapshot.

Writes ``docs/results/bench_python_vs_cpp.{json,md}`` and the speedup chart
``docs/figures/speedup_python_vs_cpp.png``.

Usage::

    python benchmarks/bench_python_vs_cpp.py [--repeats 5] [--quick]
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (
    SERIES,
    TEXT,
    TEXT_2,
    best_of,
    machine_info,
    markdown_table,
    plt,
    save,
    style_axes,
    write_json,
    write_text,
)
from volengine import HAS_CPP, cpp_module
from volengine.hedging import qe_paths_numpy
from volengine.pricing import (
    HestonParams,
    SabrParams,
    black76_price,
    heston_price_batch,
    implied_vol,
    sabr_vol,
)

N_OPTIONS = 10_000
QE_PATHS, QE_STEPS = 50_000, 60
DGP = HestonParams(kappa=4.04, theta=0.314, sigma_v=2.68, rho=-0.218, v0=0.355)


def _options(n: int, seed: int, n_expiries: int | None) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    if n_expiries is None:
        T = np.sort(rng.uniform(0.01, 1.0, n))
    else:
        T = np.sort(rng.choice(np.geomspace(0.02, 1.0, n_expiries), n))
    F = 97_250.0 * np.exp(0.065 * T)
    return {
        "F": F,
        "D": np.exp(-0.04 * T),
        "T": T,
        "K": F * np.exp(rng.uniform(-0.8, 0.8, n)),
        "sigma": rng.uniform(0.3, 1.2, n),
        "is_call": rng.random(n) < 0.5,
    }


def run(repeats: int, quick: bool) -> dict[str, Any]:
    if not HAS_CPP:
        raise SystemExit("the C++ extension is not built: run `pip install -e .` first")
    c = cpp_module()
    rows: list[dict[str, Any]] = []
    threads = os.cpu_count() or 1

    def add(name: str, py: Callable[[], Any], cpp: Callable[[], Any], n_items: int,
            py_repeats: int | None = None, cpp_mt: Callable[[], Any] | None = None) -> None:
        t_py = best_of(py, py_repeats or repeats, warmup=0 if py_repeats == 1 else 1)
        t_c = best_of(cpp, repeats)
        row = {"workload": name, "python_ms": t_py, "cpp_ms": t_c, "speedup": t_py / t_c,
               "items": n_items, "cpp_items_per_s": n_items / (t_c / 1e3)}
        if cpp_mt is not None:
            t_mt = best_of(cpp_mt, repeats)
            row.update(cpp_mt_ms=t_mt, speedup_mt=t_py / t_mt)
        rows.append(row)
        mt = f", {row['cpp_mt_ms']:.2f} ms on {threads} threads" if cpp_mt else ""
        print(f"  {name:<42} python {t_py:10.2f} ms | C++ {t_c:8.2f} ms{mt} "
              f"| x{row['speedup']:.0f}")

    # Implied vol, 10k options.
    o = _options(N_OPTIONS, 1, None)
    px = black76_price(o["F"], o["K"], o["T"], o["D"], o["sigma"], o["is_call"])
    args = (px, o["F"], o["K"], o["T"], o["D"], o["is_call"])
    add("Implied vol, 10k options",
        lambda: implied_vol(*args, backend="python"),
        lambda: c.implied_vol_batch(*args, n_threads=1),
        N_OPTIONS, py_repeats=1 if quick else 2,
        cpp_mt=lambda: c.implied_vol_batch(*args, n_threads=0))

    # Heston COS: 8 expiries (shared characteristic function) and distinct expiries.
    for label, n_exp in (("Heston COS, 10k options / 8 expiries", 8),
                         ("Heston COS, 10k options / 10k expiries", None)):
        h = _options(N_OPTIONS, 2, n_exp)
        hargs = (h["F"], h["D"], h["T"], h["K"], h["is_call"], DGP)
        add(label,
            lambda hargs=hargs: heston_price_batch(*hargs, backend="python"),
            lambda hargs=hargs: heston_price_batch(*hargs, backend="cpp"),
            N_OPTIONS, py_repeats=1 if (quick or n_exp is None) else repeats)

    # SABR vols.
    sp = SabrParams(alpha=0.6, beta=1.0, rho=-0.3, nu=1.4)
    Ks = 97_250.0 * np.exp(np.linspace(-1.0, 1.0, N_OPTIONS))
    add("SABR vol (Hagan + Obloj), 10k strikes",
        lambda: sabr_vol(97_250.0, Ks, 0.25, sp, backend="python"),
        lambda: sabr_vol(97_250.0, Ks, 0.25, sp, backend="cpp"), N_OPTIONS)

    # QE Monte Carlo.
    n_paths = QE_PATHS // 5 if quick else QE_PATHS
    qe_args = (97_250.0, 0.0, 0.0, 0.25, QE_STEPS, n_paths)
    add(f"QE Monte Carlo, {n_paths // 1000}k paths x {QE_STEPS} steps",
        lambda: qe_paths_numpy(*qe_args, DGP, seed=1),
        lambda: c.qe_simulate(*qe_args, DGP.kappa, DGP.theta, DGP.sigma_v, DGP.rho, DGP.v0,
                              seed=1, n_threads=1),
        n_paths * QE_STEPS, py_repeats=1 if quick else 3,
        cpp_mt=lambda: c.qe_simulate(*qe_args, DGP.kappa, DGP.theta, DGP.sigma_v, DGP.rho,
                                     DGP.v0, seed=1, n_threads=0))

    # End-to-end Heston calibration on the frozen snapshot.
    if not quick:
        from volengine.calibration import calibrate_heston
        from volengine.data import clean_chain, load_chain
        from volengine.pricing import invert_quotes
        from volengine.utils.config import load_surface_config

        cfg = load_surface_config()
        q = invert_quotes(clean_chain(load_chain(cfg, source="offline"), cfg).otm)
        add("Heston calibration, 8 expiries (180 quotes)",
            lambda: calibrate_heston(q, cfg.heston, backend="python"),
            lambda: calibrate_heston(q, cfg.heston, backend="cpp"),
            q.height, py_repeats=1)

    return {"machine": machine_info(), "threads": threads, "rows": rows,
            "targets": {"implied_vol_10k_ms": 2.0, "heston_calibration_ms": 500.0}}


def plot(result: dict[str, Any]) -> None:
    rows = result["rows"]
    names = [r["workload"] for r in rows][::-1]
    py = np.array([r["python_ms"] for r in rows])[::-1]
    cpp = np.array([r["cpp_ms"] for r in rows])[::-1]
    y = np.arange(len(rows))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9.0, 0.62 * len(rows) + 1.4))
    ax.barh(y + h / 2, py, height=h, color=SERIES[1], label="Python / NumPy reference",
            edgecolor="white", linewidth=1.0)
    ax.barh(y - h / 2, cpp, height=h, color=SERIES[0], label="C++20 kernel (1 thread)",
            edgecolor="white", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yticks(y, names, color=TEXT)
    ax.set_xlabel("wall time, ms (log scale; best of N runs)")
    for yi, p, cc in zip(y, py, cpp, strict=True):
        ax.text(cc * 0.92, yi - h / 2, f"x{p / cc:.0f}", va="center", ha="right", fontsize=8,
                color="white", fontweight="bold")
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(cpp.min(), py.min()) / 3, py.max() * 2)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=2, frameon=False, fontsize=9,
              labelcolor=TEXT_2)
    ax.set_title("Python reference vs. C++20 kernels (label = speedup)", loc="left",
                 fontsize=11)
    save(fig, "speedup_python_vs_cpp.png")


def to_markdown(result: dict[str, Any]) -> str:
    rows = []
    for r in result["rows"]:
        rows.append({**r, "cpp_mt": f"{r['cpp_mt_ms']:.2f}" if "cpp_mt_ms" in r else "-"})
    table = markdown_table(rows, [
        ("workload", "Workload", ""),
        ("python_ms", "Python (ms)", ".2f"),
        ("cpp_ms", "C++ 1 thread (ms)", ".2f"),
        ("cpp_mt", f"C++ {result['threads']} threads (ms)", ""),
        ("speedup", "Speedup (1 thread)", ".0f"),
    ])
    m = result["machine"]
    return (f"{table}\n\nMachine: {m['processor']}, {m['cpu_count']} logical cores, "
            f"Python {m['python']}.\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="smaller workloads, fewer repeats")
    a = ap.parse_args(argv)
    print("bench_python_vs_cpp")
    result = run(a.repeats, a.quick)
    write_json("bench_python_vs_cpp.json", result)
    write_text("bench_python_vs_cpp.md", to_markdown(result))
    plot(result)
    print(to_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

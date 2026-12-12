"""Shared helpers for the benchmark scripts: timing, output paths, plot style."""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get("VOLENGINE_ROOT", Path(__file__).resolve().parents[1]))
FIG_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "docs" / "results"

# Categorical slots (fixed order) and text inks for a light surface.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def best_of(fn: Callable[[], Any], repeats: int = 5, warmup: int = 1) -> float:
    """Best wall time of ``repeats`` calls, in milliseconds."""
    for _ in range(warmup):
        fn()
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return float(best * 1e3)


def machine_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
    }


def write_json(name: str, payload: dict[str, Any]) -> Path:
    ensure_dirs()
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2, default=float))
    return path


def write_text(name: str, text: str) -> Path:
    ensure_dirs()
    path = RESULTS_DIR / name
    path.write_text(text)
    return path


def style_axes(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.title.set_color(TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, name: str) -> Path:
    ensure_dirs()
    path = FIG_DIR / name
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str, str]]) -> str:
    """``columns`` = (key, header, format spec)."""
    head = "| " + " | ".join(h for _, h, _ in columns) + " |"
    sep = "| " + " | ".join("---" if f == "" else "---:" for _, _, f in columns) + " |"
    body = []
    for r in rows:
        cells = []
        for key, _, fmt in columns:
            v = r[key]
            cells.append(format(v, fmt) if fmt and isinstance(v, (int, float)) else str(v))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *body])

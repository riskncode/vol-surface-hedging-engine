"""Static-arbitrage gates on a total-implied-variance surface.

* **Calendar gate:** dw/dT (k, T) >= -tol on a dense (k, T) mesh. In forward
  log-moneyness this is exactly the absence of calendar-spread arbitrage
  (Gatheral & Jacquier 2014, Lemma 2.1, for proportional dividends; here the
  forward is the underlying).
* **Butterfly gate:** Gatheral's density factor g(k) >= -tol on every slice
  of the mesh (g is the risk-neutral density up to a positive factor).

:func:`dupire_local_vol` refuses to extract a local-volatility surface from a
surface that fails either gate (``block_on_violation``), because the Dupire
ratio dw/dT / g is meaningless (negative or infinite) there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from volengine.pricing.dupire import (
    LocalVolGrid,
    SurfaceDerivatives,
    TotalVariance,
    local_variance,
    surface_derivatives,
)
from volengine.utils.config import ArbitrageSection

FloatArray = NDArray[np.float64]


class StaticArbitrageError(RuntimeError):
    """Raised when a surface fails the calendar or butterfly gate."""

    def __init__(self, report: ArbitrageReport) -> None:
        super().__init__(report.summary())
        self.report = report


@dataclass(frozen=True)
class ArbitrageReport:
    derivs: SurfaceDerivatives
    calendar_mask: NDArray[np.bool_]    # (nT, nk) True where dw/dT < -tol
    butterfly_mask: NDArray[np.bool_]   # (nT, nk) True where g < -tol

    @property
    def n_points(self) -> int:
        return int(self.calendar_mask.size)

    @property
    def calendar_violations(self) -> int:
        return int(self.calendar_mask.sum())

    @property
    def butterfly_violations(self) -> int:
        return int(self.butterfly_mask.sum())

    @property
    def violation_rate(self) -> float:
        """Share of mesh points failing either gate."""
        return float((self.calendar_mask | self.butterfly_mask).mean())

    @property
    def min_g(self) -> float:
        return float(np.nanmin(self.derivs.g))

    @property
    def min_w_T(self) -> float:
        return float(np.nanmin(self.derivs.w_T))

    @property
    def passed(self) -> bool:
        return self.calendar_violations == 0 and self.butterfly_violations == 0

    def summary(self) -> str:
        return (
            f"static arbitrage gate {'PASSED' if self.passed else 'FAILED'}: "
            f"{self.calendar_violations} calendar and {self.butterfly_violations} butterfly "
            f"violations on {self.n_points} mesh points ({100 * self.violation_rate:.2f}%), "
            f"min dw/dT = {self.min_w_T:.3e}, min g = {self.min_g:.3e}"
        )


def default_mesh(cfg: ArbitrageSection, T_min: float,
                 T_max: float) -> tuple[FloatArray, FloatArray]:
    k = np.linspace(cfg.k_grid.min, cfg.k_grid.max, cfg.k_grid.n)
    T = np.linspace(T_min, T_max, cfg.t_grid_points)
    return k, T


def check_surface(w_func: TotalVariance, k_grid: FloatArray, T_grid: FloatArray,
                  cfg: ArbitrageSection | None = None) -> ArbitrageReport:
    """Evaluate both gates on the mesh (nothing is raised)."""
    cfg = cfg or ArbitrageSection()
    d = surface_derivatives(w_func, k_grid, T_grid)
    calendar = ~(d.w_T >= -cfg.calendar_tol)   # NaN counts as a violation
    butterfly = ~(d.g >= -cfg.butterfly_tol)
    return ArbitrageReport(d, calendar, butterfly)


def check_slice(smile_total_variance: TotalVariance, T: float, k_grid: FloatArray,
                cfg: ArbitrageSection | None = None) -> ArbitrageReport:
    """Butterfly gate for a single expiry (the calendar mask is all False)."""
    rep = check_surface(smile_total_variance, k_grid, np.array([T]), cfg)
    return ArbitrageReport(rep.derivs, np.zeros_like(rep.calendar_mask), rep.butterfly_mask)


def enforce_gate(report: ArbitrageReport, block: bool = True) -> ArbitrageReport:
    if block and not report.passed:
        raise StaticArbitrageError(report)
    return report


def dupire_local_vol(w_func: TotalVariance, k_grid: FloatArray, T_grid: FloatArray,
                     cfg: ArbitrageSection | None = None) -> tuple[LocalVolGrid, ArbitrageReport]:
    """Gate the surface, then extract sigma_loc(k, T) = sqrt(dw/dT / g)."""
    cfg = cfg or ArbitrageSection()
    report = enforce_gate(check_surface(w_func, k_grid, T_grid, cfg), cfg.block_on_violation)
    return local_variance(w_func, k_grid, T_grid), report

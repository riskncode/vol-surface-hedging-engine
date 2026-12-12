"""Slice-by-slice SABR calibration (Hagan 2002 / Obloj 2008).

For every expiry T_j, with beta fixed (1.0 by default) to remove the
(beta, rho) collinearity, solve

    min_{alpha, rho, nu}  sum_i w_i (sigma_SABR(K_i; alpha, rho, nu) - sigma_mid,i)^2,
    w_i = 1 / (dsigma_i^2 + eps),   dsigma_i = sigma_ask,i - sigma_bid,i,

with Trust Region Reflective (``scipy.optimize.least_squares``) inside the box
alpha in (1e-4, 5), rho in (-0.999, 0.999), nu in (1e-4, 5). The Jacobian is
exact (dual-number partials from the C++ kernel, complex-step in the Python
reference), and a small multi-start over (rho, nu) guards against the flat
valley that SABR objectives have for short expiries.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.optimize import least_squares

from volengine.pricing.dupire import SliceInterpolatedSurface, Smile
from volengine.pricing.sabr import SabrParams, sabr_vol, sabr_vol_partials
from volengine.utils.config import SabrSection

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SabrSlice:
    expiry: Any
    T: float
    F: float
    D: float
    params: SabrParams
    obloj: bool
    rmse_bp: float
    max_abs_err_bp: float
    weighted_rmse_bp: float
    n_quotes: int
    nfev: int
    success: bool
    wall_ms: float

    def vol(self, K: FloatArray, backend: str = "auto") -> FloatArray:
        return sabr_vol(self.F, K, self.T, self.params, self.obloj, backend)

    def vol_k(self, k: FloatArray, backend: str = "auto") -> FloatArray:
        """Implied vol as a function of log-moneyness k = ln(K / F)."""
        ka = np.asarray(k, dtype=np.float64)
        return self.vol(self.F * np.exp(ka), backend).reshape(ka.shape)


@dataclass
class SabrSurfaceFit:
    slices: list[SabrSlice]
    wall_ms: float
    backend: str = "auto"
    meta: dict[str, Any] = field(default_factory=dict)

    def table(self) -> pl.DataFrame:
        return pl.DataFrame([
            {"expiry": s.expiry, "T": s.T, "F": s.F, "alpha": s.params.alpha,
             "beta": s.params.beta, "rho": s.params.rho, "nu": s.params.nu,
             "rmse_bp": s.rmse_bp, "max_abs_err_bp": s.max_abs_err_bp,
             "weighted_rmse_bp": s.weighted_rmse_bp, "n_quotes": s.n_quotes, "nfev": s.nfev,
             "success": s.success, "wall_ms": s.wall_ms}
            for s in self.slices
        ])

    def by_expiry(self, expiry: Any) -> SabrSlice:
        for s in self.slices:
            if s.expiry == expiry:
                return s
        raise KeyError(expiry)

    def surface(self) -> SliceInterpolatedSurface:
        """Total-variance surface w(k, T) (linear in T between fitted slices)."""
        backend = self.backend

        def smile(sl: SabrSlice) -> Smile:
            return lambda k: sl.vol_k(k, backend)

        return SliceInterpolatedSurface([s.T for s in self.slices],
                                        [smile(s) for s in self.slices])


def _weights(dsigma: FloatArray, eps: float) -> FloatArray:
    w = 1.0 / (np.nan_to_num(dsigma, nan=np.nanmax(dsigma)) ** 2 + eps)
    return w / w.mean()


def _atm_vol(k: FloatArray, iv: FloatArray) -> float:
    order = np.argsort(k)
    return float(np.interp(0.0, k[order], iv[order]))


def calibrate_slice(K: FloatArray, iv_mid: FloatArray, dsigma: FloatArray, F: float, D: float,
                    T: float, cfg: SabrSection | None = None, expiry: Any = None,
                    backend: str = "auto",
                    starts: Sequence[tuple[float, float]] = ((-0.3, 0.8), (0.0, 1.5), (0.3, 0.8)),
                    ) -> SabrSlice:
    """Fit (alpha, rho, nu) to one expiry's mid implied vols."""
    cfg = cfg or SabrSection()
    t0 = time.perf_counter()
    K = np.asarray(K, dtype=np.float64)
    iv = np.asarray(iv_mid, dtype=np.float64)
    ok = np.isfinite(iv)
    K, iv, ds = K[ok], iv[ok], np.asarray(dsigma, dtype=np.float64)[ok]
    if K.size < 3:
        raise ValueError(f"expiry {expiry}: need at least 3 quotes to fit SABR, got {K.size}")
    sw = np.sqrt(_weights(ds, cfg.weight_eps))
    beta = cfg.beta
    lo = np.array([cfg.bounds.alpha[0], cfg.bounds.rho[0], cfg.bounds.nu[0]])
    hi = np.array([cfg.bounds.alpha[1], cfg.bounds.rho[1], cfg.bounds.nu[1]])

    def residual(x: FloatArray) -> FloatArray:
        p = SabrParams(x[0], beta, x[1], x[2])
        return sw * (sabr_vol(F, K, T, p, cfg.obloj, backend) - iv)

    def jac(x: FloatArray) -> FloatArray:
        p = SabrParams(x[0], beta, x[1], x[2])
        d = sabr_vol_partials(F, K, T, p, cfg.obloj, backend)
        return sw[:, None] * np.column_stack([d.dalpha, d.drho, d.dnu])

    alpha0 = _atm_vol(np.log(K / F), iv) * F ** (1.0 - beta)
    best = None
    nfev = 0
    for rho0, nu0 in starts:
        x0 = np.clip([alpha0, rho0, nu0], lo + 1e-9, hi - 1e-9)
        res = least_squares(residual, x0, jac=jac, bounds=(lo, hi), method="trf",
                            x_scale="jac", max_nfev=cfg.max_nfev, ftol=1e-12, xtol=1e-12,
                            gtol=1e-12)
        nfev += int(res.nfev)
        if best is None or res.cost < best.cost:
            best = res
    assert best is not None
    params = SabrParams(float(best.x[0]), beta, float(best.x[1]), float(best.x[2]))
    err = sabr_vol(F, K, T, params, cfg.obloj, backend) - iv
    return SabrSlice(
        expiry=expiry, T=T, F=F, D=D, params=params, obloj=cfg.obloj,
        rmse_bp=float(np.sqrt(np.mean(err**2)) * 1e4),
        max_abs_err_bp=float(np.max(np.abs(err)) * 1e4),
        weighted_rmse_bp=float(np.sqrt(np.mean((sw * err) ** 2)) * 1e4),
        n_quotes=int(K.size), nfev=nfev, success=bool(best.success),
        wall_ms=(time.perf_counter() - t0) * 1e3,
    )


def calibrate_sabr_surface(quotes: pl.DataFrame, cfg: SabrSection | None = None,
                           backend: str = "auto") -> SabrSurfaceFit:
    """Fit every expiry of an inverted OTM chain (needs iv_mid, dsigma, F, D, T, strike)."""
    cfg = cfg or SabrSection()
    t0 = time.perf_counter()
    slices = []
    for (expiry,), sl in quotes.sort("strike").group_by(["expiry"], maintain_order=True):
        slices.append(calibrate_slice(
            sl["strike"].to_numpy(), sl["iv_mid"].to_numpy(), sl["dsigma"].to_numpy(),
            float(sl["F"][0]), float(sl["D"][0]), float(sl["T"][0]), cfg, expiry, backend,
        ))
    slices.sort(key=lambda s: s.T)
    return SabrSurfaceFit(slices, (time.perf_counter() - t0) * 1e3, backend)

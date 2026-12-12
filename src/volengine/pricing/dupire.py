"""Dupire local volatility from a total-implied-variance surface.

In forward log-moneyness k = ln(K / F_T) and total implied variance
w(k, T) = sigma_imp^2(k, T) T (Gatheral 2006, eq. 1.10):

    sigma_loc^2(k, T) = (dw/dT) / g(k, T),

    g(k) = (1 - k w' / (2 w))^2 - (w')^2 / 4 (1/w + 1/4) + w'' / 2,

with ' = d/dk at fixed T and dw/dT at fixed k. g is (up to a positive factor)
the risk-neutral density, so g > 0 is the butterfly no-arbitrage condition
and dw/dT >= 0 the calendar condition; both must hold for the local variance
to exist. :mod:`volengine.calibration.arbitrage` gates the surface before
:func:`local_variance` is used downstream.

Surfaces are plain callables ``w(k, T) -> ndarray`` (broadcasting). Fitted
per-expiry smiles become a surface through :class:`SliceInterpolatedSurface`,
which interpolates total variance linearly in T at fixed k (this preserves
calendar no-arbitrage whenever the slices are ordered at every k).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
TotalVariance = Callable[[FloatArray, FloatArray], FloatArray]
Smile = Callable[[FloatArray], FloatArray]  # k -> implied vol at a fixed expiry


def gatheral_g(k: ArrayLike, w: ArrayLike, w_k: ArrayLike, w_kk: ArrayLike) -> FloatArray:
    ka, wa, w1, w2 = (np.asarray(a, dtype=np.float64) for a in (k, w, w_k, w_kk))
    return (1.0 - ka * w1 / (2.0 * wa)) ** 2 - w1**2 / 4.0 * (1.0 / wa + 0.25) + w2 / 2.0


@dataclass(frozen=True)
class SurfaceDerivatives:
    k: FloatArray       # (nk,)
    T: FloatArray       # (nT,)
    w: FloatArray       # (nT, nk)
    w_k: FloatArray
    w_kk: FloatArray
    w_T: FloatArray
    g: FloatArray


def surface_derivatives(w_func: TotalVariance, k_grid: ArrayLike, T_grid: ArrayLike,
                        dk: float = 1e-3, dT: float = 1e-4) -> SurfaceDerivatives:
    """w and its k- and T-derivatives on a mesh by central differences."""
    k = np.asarray(k_grid, dtype=np.float64)
    T = np.asarray(T_grid, dtype=np.float64)
    K2, T2 = np.meshgrid(k, T)
    w = w_func(K2, T2)
    wp = w_func(K2 + dk, T2)
    wm = w_func(K2 - dk, T2)
    w_k = (wp - wm) / (2.0 * dk)
    w_kk = (wp - 2.0 * w + wm) / (dk * dk)
    dT_eff = np.minimum(dT, 0.5 * T2)
    w_T = (w_func(K2, T2 + dT_eff) - w_func(K2, T2 - dT_eff)) / (2.0 * dT_eff)
    return SurfaceDerivatives(k, T, w, w_k, w_kk, w_T, gatheral_g(K2, w, w_k, w_kk))


@dataclass(frozen=True)
class LocalVolGrid:
    k: FloatArray
    T: FloatArray
    local_var: FloatArray   # NaN where the surface admits arbitrage
    local_vol: FloatArray
    derivs: SurfaceDerivatives


def local_variance(w_func: TotalVariance, k_grid: ArrayLike, T_grid: ArrayLike,
                   dk: float = 1e-3, dT: float = 1e-4) -> LocalVolGrid:
    """Dupire local variance dw/dT / g on a (T, k) mesh (NaN where undefined)."""
    d = surface_derivatives(w_func, k_grid, T_grid, dk, dT)
    ok = (d.g > 0.0) & (d.w_T >= 0.0) & np.isfinite(d.g) & np.isfinite(d.w_T)
    with np.errstate(divide="ignore", invalid="ignore"):
        lv = np.where(ok, d.w_T / d.g, np.nan)
    return LocalVolGrid(d.k, d.T, lv, np.sqrt(lv), d)


class SliceInterpolatedSurface:
    """Total-variance surface from per-expiry smiles.

    Between expiries T_i < T < T_{i+1}: w(k, T) is linear in T at fixed k.
    Before the first expiry: w = w_1(k) T / T_1 (constant implied vol).
    After the last expiry:   w = w_n(k) T / T_n (constant implied vol).
    """

    def __init__(self, expiries: Sequence[float], smiles: Sequence[Smile]) -> None:
        if len(expiries) != len(smiles) or not expiries:
            raise ValueError("need one smile per expiry")
        order = np.argsort(expiries)
        self.T = np.asarray(expiries, dtype=np.float64)[order]
        if np.any(np.diff(self.T) <= 0):
            raise ValueError("expiries must be distinct")
        self.smiles = [smiles[i] for i in order]

    def slice_total_variance(self, i: int, k: FloatArray) -> FloatArray:
        return self.smiles[i](k) ** 2 * self.T[i]

    def __call__(self, k: ArrayLike, T: ArrayLike) -> FloatArray:
        ka, Ta = np.broadcast_arrays(np.asarray(k, dtype=np.float64),
                                     np.asarray(T, dtype=np.float64))
        out = np.empty(ka.shape)
        idx = np.searchsorted(self.T, Ta, side="right")  # T_{idx-1} <= T < T_idx
        n = self.T.size
        for j in np.unique(idx):
            m = idx == j
            kk, tt = ka[m], Ta[m]
            if j == 0:
                out[m] = self.slice_total_variance(0, kk) * tt / self.T[0]
            elif j == n:
                out[m] = self.slice_total_variance(n - 1, kk) * tt / self.T[-1]
            else:
                t0, t1 = self.T[j - 1], self.T[j]
                lam = (tt - t0) / (t1 - t0)
                out[m] = (1.0 - lam) * self.slice_total_variance(j - 1, kk) \
                    + lam * self.slice_total_variance(j, kk)
        return out

    def implied_vol(self, k: ArrayLike, T: ArrayLike) -> FloatArray:
        Ta = np.asarray(T, dtype=np.float64)
        return np.sqrt(self(k, Ta) / Ta)

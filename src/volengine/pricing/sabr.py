"""SABR implied volatility (Hagan 2002 / Obloj 2008) and Bartlett's delta.

Forward-measure dynamics::

    dF = alpha F^beta dW1,   dalpha = nu alpha dW2,   d<W1, W2> = rho dt.

The Python reference mirrors ``cpp/include/sabr_hagan.hpp`` operation by
operation (same ATM Taylor branch for |F - K| / F < 1e-5, same
cancellation-free x(z)), so the two agree to ~1e-15. Partial derivatives in the
reference use complex-step differentiation (``f'(x) = Im f(x + ih) / h`` with
h = 1e-30), which is exact to machine precision like the C++ dual numbers;
every operation in the formula is complex-analytic, and the branch tests use
real parts only.

Bartlett (2006) delta
---------------------
Under SABR a move in F comes with an expected move in alpha of
``d alpha = (rho nu / F^beta) dF``, so the hedge ratio of an option is

    Delta = Delta_BS + Vega_BS * (d sigma / d F + (rho nu / F^beta) d sigma / d alpha),

which removes the systematic delta bias of "sticky-strike" Black hedging.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volengine import cpp_module, use_cpp
from volengine.pricing.black76 import black76_delta, black76_price, black76_vega

FloatArray = NDArray[np.float64]

SABR_ATM_BAND = 1e-5
_CS_STEP = 1e-30


@dataclass(frozen=True)
class SabrParams:
    alpha: float
    beta: float
    rho: float
    nu: float

    def __post_init__(self) -> None:
        if not self.alpha > 0:
            raise ValueError("alpha must be positive")
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError("beta must lie in [0, 1]")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("rho must lie in (-1, 1)")
        if self.nu < 0:
            raise ValueError("nu must be non-negative")


def _xz(z: NDArray[np.complex128], rho: complex) -> NDArray[np.complex128]:
    """x(z) = ln((sqrt(1 - 2 rho z + z^2) + z - rho) / (1 - rho)), cancellation-free."""
    A = 1.0 - 2.0 * rho * z + z * z
    sA = np.sqrt(A)
    small = np.abs(z.real) < 0.5
    with np.errstate(all="ignore"):
        num_small = (z * z - 2.0 * rho * z) / (sA + 1.0) + z
        x_small = np.log1p(num_small / (1.0 - rho))
        w = z - rho
        x_pos = np.log((sA + w) / (1.0 - rho))
        x_neg = np.log((1.0 - rho * rho) / ((sA - w) * (1.0 - rho)))
    return np.where(small, x_small, np.where(w.real >= 0.0, x_pos, x_neg))


def _sabr_generic(F: NDArray[np.complex128], K: FloatArray, T: float | FloatArray,
                  alpha: complex | NDArray[np.complex128], beta: float, rho: complex,
                  nu: complex, obloj: bool) -> NDArray[np.complex128]:
    """Implied vol for complex F / alpha / rho / nu (enables complex-step)."""
    c = 1.0 - beta
    l = np.log(F / K)
    atm = np.abs(F.real - K) / F.real < SABR_ATM_BAND
    FK = F * K
    fk_c = FK**c
    fk_half = FK ** (0.5 * c)
    correction = 1.0 + (
        c * c * alpha * alpha / (24.0 * fk_c)
        + rho * beta * nu * alpha / (4.0 * fk_half)
        + (2.0 - 3.0 * rho * rho) * nu * nu / 24.0
    ) * T

    with np.errstate(all="ignore"):
        if obloj:
            if c == 0.0:
                lead = alpha * np.ones_like(F)
            else:
                cl = c * l
                series = alpha / F**c * (1.0 + 0.5 * cl + cl * cl / 12.0)
                exact = alpha / F**c * cl / (-np.expm1(-cl))
                lead = np.where(atm, series, exact)
            z = nu * l / lead
        else:
            l2 = l * l
            lead = alpha / (fk_half * (1.0 + c * c * l2 / 24.0 + c**4 * l2 * l2 / 1920.0))
            z = nu / alpha * fk_half * l
        zx_series = 1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho * rho) * z * z / 12.0
        zx_exact = z / _xz(z, rho)
    use_series = atm | (np.abs(z.real) < 1e-6)
    zx = np.where(use_series, zx_series, zx_exact)
    return lead * zx * correction


def _valid(F: FloatArray, K: FloatArray, T: float, p: SabrParams) -> NDArray[np.bool_]:
    return (F > 0) & (K > 0) & (T >= 0)


def sabr_vol(F: ArrayLike, K: ArrayLike, T: float, params: SabrParams, obloj: bool = True,
             backend: str = "auto") -> FloatArray:
    """SABR Black implied volatility for strikes ``K`` at forward ``F``."""
    Fa, Ka = (np.asarray(a, dtype=np.float64) for a in np.broadcast_arrays(F, K))
    if use_cpp(backend) and Fa.size and np.all(Fa == Fa.flat[0]):
        out = cpp_module().sabr_vol_batch(
            float(Fa.flat[0]), np.ascontiguousarray(Ka.ravel()), float(T), params.alpha,
            params.beta, params.rho, params.nu, obloj,
        )
        return np.asarray(out).reshape(Ka.shape)
    if use_cpp(backend):
        mod = cpp_module()
        flat = np.array([
            mod.sabr_vol(float(f), float(k), float(T), params.alpha, params.beta, params.rho,
                         params.nu, obloj)
            for f, k in zip(Fa.ravel(), Ka.ravel(), strict=True)
        ])
        return flat.reshape(Ka.shape)
    vol = _sabr_generic(Fa.astype(np.complex128), Ka, T, params.alpha, params.beta, params.rho,
                        params.nu, obloj).real
    return np.where(_valid(Fa, Ka, T, params), vol, np.nan)


@dataclass(frozen=True)
class SabrPartials:
    vol: FloatArray
    dF: FloatArray
    dalpha: FloatArray
    drho: FloatArray
    dnu: FloatArray


def sabr_vol_partials(F: float, K: ArrayLike, T: float, params: SabrParams, obloj: bool = True,
                      backend: str = "auto") -> SabrPartials:
    """Implied vol and exact partials d/dF, d/dalpha, d/drho, d/dnu (K held fixed)."""
    Ka = np.ascontiguousarray(np.asarray(K, dtype=np.float64).ravel())
    if use_cpp(backend):
        r = cpp_module().sabr_vol_partials(float(F), Ka, float(T), params.alpha, params.beta,
                                           params.rho, params.nu, obloj)
        return SabrPartials(r["vol"], r["dF"], r["dalpha"], r["drho"], r["dnu"])
    a, b, rho, nu = params.alpha, params.beta, params.rho, params.nu
    Fc = np.full(Ka.shape, F, dtype=np.complex128)
    h = _CS_STEP
    base = _sabr_generic(Fc, Ka, T, a, b, rho, nu, obloj).real
    dF = _sabr_generic(Fc + 1j * h, Ka, T, a, b, rho, nu, obloj).imag / h
    da = _sabr_generic(Fc, Ka, T, a + 1j * h, b, rho, nu, obloj).imag / h
    dr = _sabr_generic(Fc, Ka, T, a, b, rho + 1j * h, nu, obloj).imag / h
    dn = _sabr_generic(Fc, Ka, T, a, b, rho, nu + 1j * h, obloj).imag / h
    return SabrPartials(base, dF, da, dr, dn)


def sabr_price(F: float, K: ArrayLike, T: float, D: float, params: SabrParams,
               is_call: ArrayLike, obloj: bool = True, backend: str = "auto") -> FloatArray:
    vol = sabr_vol(F, K, T, params, obloj, backend)
    return black76_price(F, K, T, D, vol, is_call)


def bartlett_delta(F: float, K: ArrayLike, T: float, D: float, params: SabrParams,
                   is_call: ArrayLike, obloj: bool = True, backend: str = "auto") -> FloatArray:
    """Bartlett (2006) SABR delta with respect to the forward."""
    p = sabr_vol_partials(F, K, T, params, obloj, backend)
    Ka = np.asarray(K, dtype=np.float64).ravel()
    call = np.broadcast_to(np.asarray(is_call, dtype=bool), Ka.shape)
    d_bs = black76_delta(F, Ka, T, D, p.vol, call)
    vega = black76_vega(F, Ka, T, D, p.vol)
    return d_bs + vega * (p.dF + params.rho * params.nu / F**params.beta * p.dalpha)


def sabr_delta_sticky_strike(F: float, K: ArrayLike, T: float, D: float, params: SabrParams,
                             is_call: ArrayLike, obloj: bool = True,
                             backend: str = "auto") -> FloatArray:
    """Hagan's original SABR delta (alpha held fixed): Delta_BS + Vega_BS dsigma/dF."""
    p = sabr_vol_partials(F, K, T, params, obloj, backend)
    Ka = np.asarray(K, dtype=np.float64).ravel()
    call = np.broadcast_to(np.asarray(is_call, dtype=bool), Ka.shape)
    return black76_delta(F, Ka, T, D, p.vol, call) + black76_vega(F, Ka, T, D, p.vol) * p.dF


def sabr_vol_partials_vec(F: ArrayLike, K: ArrayLike, T: ArrayLike, alpha: ArrayLike,
                          beta: float, rho: float, nu: float,
                          obloj: bool = True) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Vectorised (vol, dvol/dF, dvol/dalpha) with per-element F, K, T and alpha.

    Used by the hedging engine where every path has its own forward and
    re-marked alpha. Complex-step derivatives (exact to machine precision).
    """
    Fa, Ka, Ta, aa = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64)
                                           for x in (F, K, T, alpha)))
    h = _CS_STEP
    Fc = Fa.astype(np.complex128)
    ac = aa.astype(np.complex128)
    vol = _sabr_generic(Fc, Ka, Ta, ac, beta, rho, nu, obloj).real
    dF = _sabr_generic(Fc + 1j * h, Ka, Ta, ac, beta, rho, nu, obloj).imag / h
    da = _sabr_generic(Fc, Ka, Ta, ac + 1j * h, beta, rho, nu, obloj).imag / h
    return vol, dF, da


def sabr_alpha_from_atm(F: ArrayLike, T: ArrayLike, sigma_atm: ArrayLike, beta: float,
                        rho: float, nu: float, obloj: bool = True,
                        max_iter: int = 30) -> FloatArray:
    """alpha such that the SABR ATM vol equals ``sigma_atm`` (vectorised Newton).

    The ATM vol is increasing in alpha on the relevant domain; iterations are
    kept positive by halving any step that would cross zero.
    """
    Fa, Ta, sa = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in (F, T, sigma_atm)))
    alpha = sa * Fa ** (1.0 - beta)
    for _ in range(max_iter):
        vol, _, dvol = sabr_vol_partials_vec(Fa, Fa, Ta, alpha, beta, rho, nu, obloj)
        step = (vol - sa) / np.where(np.abs(dvol) > 1e-14, dvol, 1e-14)
        new = alpha - step
        new = np.where(new > 0, new, 0.5 * alpha)
        if np.max(np.abs(new - alpha) / alpha) < 1e-13:
            alpha = new
            break
        alpha = new
    return alpha

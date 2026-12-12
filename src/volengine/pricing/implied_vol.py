"""Black-76 implied volatility: pure-Python reference and C++ dispatch.

The Python reference is a line-by-line port of ``cpp/src/iv_solver.cpp`` so the
two can be compared to 1e-12 (``tests/test_cpp_parity.py``):

1. normalise by D F (strike ratio k = K / F, unit forward and discount);
2. map to the out-of-the-money option by put-call parity (time value only);
3. initial guess: Corrado-Miller, or the inflection point
   sigma* = sqrt(2 |ln k| / T) outside its domain (Newton from there converges
   monotonically), or Brenner-Subrahmanyam at the money;
4. safeguarded Newton with a maintained root bracket; a step that overshoots
   the bracket but stays inside [sigma_lo, sigma_hi] becomes a bisection
   step;
5. Brent's method on the current bracket when the normalised vega falls below
   ``vega_floor`` (1e-8) or a Newton step leaves [sigma_lo, sigma_hi].

:func:`invert_quotes` adds ``iv_bid``, ``iv_mid``, ``iv_ask`` and the bid-ask
width ``dsigma`` to a cleaned chain.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import ArrayLike, NDArray

from volengine import cpp_module, use_cpp

FloatArray = NDArray[np.float64]

_SQRT_2PI = 2.50662827463100050242
_INV_SQRT_2PI = 0.39894228040143267794
_INV_SQRT2 = 0.70710678118654752440
_EPS = sys.float_info.epsilon


@dataclass(frozen=True)
class IVSolverConfig:
    sigma_lo: float = 1e-8
    sigma_hi: float = 10.0
    vega_floor: float = 1e-8
    xtol: float = 1e-15
    max_iter: int = 100


def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x * _INV_SQRT2)


def _npdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


class _NormOption:
    """Normalised (F = 1, D = 1) option, mirroring the C++ NormOption."""

    __slots__ = ("is_call", "k", "log_k", "sqrt_t")

    def __init__(self, k: float, T: float, is_call: bool) -> None:
        self.k = k
        self.log_k = math.log(k)
        self.sqrt_t = math.sqrt(T)
        self.is_call = is_call

    def price(self, sigma: float) -> float:
        if sigma <= 0.0:
            return max(1.0 - self.k, 0.0) if self.is_call else max(self.k - 1.0, 0.0)
        s = sigma * self.sqrt_t
        d1 = -self.log_k / s + 0.5 * s
        d2 = d1 - s
        if self.is_call:
            return _ncdf(d1) - self.k * _ncdf(d2)
        return self.k * _ncdf(-d2) - _ncdf(-d1)

    def price_vega(self, sigma: float) -> tuple[float, float]:
        s = sigma * self.sqrt_t
        d1 = -self.log_k / s + 0.5 * s
        d2 = d1 - s
        vega = self.sqrt_t * _npdf(d1)
        if self.is_call:
            return _ncdf(d1) - self.k * _ncdf(d2), vega
        return self.k * _ncdf(-d2) - _ncdf(-d1), vega


def _brent(opt: _NormOption, target: float, a: float, b: float, cfg: IVSolverConfig) -> float:
    fa = opt.price(a) - target
    fb = opt.price(b) - target
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if (fa > 0.0) == (fb > 0.0):
        return math.nan
    c, fc = a, fa
    d = e = b - a
    for _ in range(4 * cfg.max_iter):
        if (fb > 0.0) == (fc > 0.0):
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol = 2.0 * _EPS * abs(b) + 0.5 * cfg.xtol
        m = 0.5 * (c - b)
        if abs(m) <= tol or fb == 0.0:
            return b
        if abs(e) >= tol and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * m * s
                q = 1.0 - s
            else:
                qq = fa / fc
                r = fb / fc
                p = s * (2.0 * m * qq * (qq - r) - (b - a) * (r - 1.0))
                q = (qq - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            else:
                p = -p
            if 2.0 * p < min(3.0 * m * q - abs(tol * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = e = m
        else:
            d = e = m
        a, fa = b, fb
        b += d if abs(d) > tol else (tol if m > 0.0 else -tol)
        fb = opt.price(b) - target
    return b


def _initial_guess(k: float, T: float, otm_price: float, otm_is_call: bool) -> float:
    c = otm_price if otm_is_call else otm_price + (1.0 - k)
    sqrt_t = math.sqrt(T)
    base = c - 0.5 * (1.0 - k)
    disc = base * base - (1.0 - k) * (1.0 - k) / math.pi
    if disc >= 0.0 and base > 0.0:
        guess = _SQRT_2PI / (1.0 + k) * (base + math.sqrt(disc)) / sqrt_t
    else:
        lk = abs(math.log(k))
        guess = math.sqrt(2.0 * lk / T) if lk > 0.0 else _SQRT_2PI * otm_price / sqrt_t
    if not math.isfinite(guess) or guess <= 0.0:
        guess = 0.5
    return guess


def implied_vol_scalar(price: float, F: float, K: float, T: float, D: float, is_call: bool,
                       cfg: IVSolverConfig | None = None) -> float:
    """Pure-Python implied volatility (reference implementation)."""
    cfg = cfg or IVSolverConfig()
    if not (F > 0.0 and K > 0.0 and T > 0.0 and D > 0.0 and math.isfinite(price)):
        return math.nan
    k = K / F
    p = price / (D * F)
    intrinsic = max(1.0 - k, 0.0) if is_call else max(k - 1.0, 0.0)
    upper = 1.0 if is_call else k
    bound_tol = 1e-14 * max(1.0, k)
    if p < intrinsic - bound_tol or p >= upper:
        return math.nan
    otm_call = k >= 1.0
    if otm_call == is_call:
        target = p
    else:
        target = p - (1.0 - k) if is_call else p + (1.0 - k)
    if target <= bound_tol:
        return 0.0
    cap = 1.0 if otm_call else k
    if target >= cap:
        return math.nan

    opt = _NormOption(k, T, otm_call)
    g_lo = cfg.sigma_lo
    g_hi = cfg.sigma_hi

    def fallback(lo: float, hi: float, hi_is_root_bound: bool) -> float:
        nonlocal g_hi
        if not hi_is_root_bound:
            while opt.price(g_hi) < target:
                if g_hi >= 100.0:
                    return math.nan
                g_hi *= 2.0
            hi = max(hi, g_hi)
        return _brent(opt, target, lo, hi, cfg)

    lo, hi = g_lo, g_hi
    hi_bounds_root = False
    sigma = min(max(_initial_guess(k, T, target, otm_call), lo), hi)
    for _ in range(cfg.max_iter):
        px, vega = opt.price_vega(sigma)
        f = px - target
        if f == 0.0:
            return sigma
        if f > 0.0:
            hi = sigma
            hi_bounds_root = True
        else:
            lo = sigma
        if vega < cfg.vega_floor:
            return fallback(lo, hi, hi_bounds_root)
        nxt = sigma - f / vega
        if not (g_lo < nxt < g_hi):
            return fallback(lo, hi, hi_bounds_root)
        if not (lo < nxt < hi):
            nxt = 0.5 * (lo + hi)
        if abs(nxt - sigma) <= cfg.xtol + 1e-14 * sigma or (hi - lo) <= cfg.xtol + 1e-15 * hi:
            return nxt
        sigma = nxt
    return fallback(lo, hi, hi_bounds_root)


def implied_vol(price: ArrayLike, F: ArrayLike, K: ArrayLike, T: ArrayLike, D: ArrayLike,
                is_call: ArrayLike, backend: str = "auto",
                cfg: IVSolverConfig | None = None, n_threads: int = 0) -> FloatArray:
    """Vectorised implied volatility (NaN where the price violates static bounds)."""
    cfg = cfg or IVSolverConfig()
    arrs = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (price, F, K, T, D)))
    call = np.broadcast_to(np.asarray(is_call, dtype=bool), arrs[0].shape)
    shape = arrs[0].shape
    flat = [np.ascontiguousarray(a.ravel()) for a in arrs]
    call_flat = np.ascontiguousarray(call.ravel())
    if use_cpp(backend):
        if cfg.sigma_lo != 1e-8 or cfg.sigma_hi != 10.0:
            raise ValueError("the C++ solver uses the default bracket [1e-8, 10]")
        out = cpp_module().implied_vol_batch(
            flat[0], flat[1], flat[2], flat[3], flat[4], call_flat,
            vega_floor=cfg.vega_floor, xtol=cfg.xtol, max_iter=cfg.max_iter, n_threads=n_threads,
        )
    else:
        out = np.array([
            implied_vol_scalar(float(p), float(f), float(k), float(t), float(d), bool(c), cfg)
            for p, f, k, t, d, c in zip(*flat, call_flat, strict=True)
        ])
    return np.asarray(out, dtype=np.float64).reshape(shape)


def invert_quotes(chain: pl.DataFrame, backend: str = "auto") -> pl.DataFrame:
    """Add ``iv_bid``, ``iv_mid``, ``iv_ask``, ``dsigma`` = iv_ask - iv_bid and ``vega_mid``.

    Expects the cleaned OTM chain (columns F, D, strike, T, is_call, bid, mid, ask).
    """
    F = chain["F"].to_numpy()
    K = chain["strike"].to_numpy()
    T = chain["T"].to_numpy()
    D = chain["D"].to_numpy()
    call = chain["is_call"].to_numpy()
    ivs = {
        name: implied_vol(chain[col].to_numpy(), F, K, T, D, call, backend)
        for name, col in (("iv_bid", "bid"), ("iv_mid", "mid"), ("iv_ask", "ask"))
    }
    from volengine.pricing.black76 import black76_vega

    vega = black76_vega(F, K, T, D, ivs["iv_mid"])
    return chain.with_columns(
        pl.Series("iv_bid", ivs["iv_bid"]),
        pl.Series("iv_mid", ivs["iv_mid"]),
        pl.Series("iv_ask", ivs["iv_ask"]),
        pl.Series("dsigma", ivs["iv_ask"] - ivs["iv_bid"]),
        pl.Series("vega_mid", vega),
    )

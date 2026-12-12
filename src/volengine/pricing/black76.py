"""Black-76 prices and Greeks in forward coordinates.

V = D [ w F N(w d1) - w K N(w d2) ],  w = +1 call / -1 put,
d1 = (ln(F/K) + sigma^2 T / 2) / (sigma sqrt T),  d2 = d1 - sigma sqrt T.

All Greeks are with respect to the forward F (the hedge instrument on Deribit
is the future / perpetual, not spot) and to the Black volatility:

* delta  = dV/dF            = w D N(w d1)
* gamma  = d2V/dF2          = D phi(d1) / (F sigma sqrt T)
* vega   = dV/dsigma        = D F sqrt T phi(d1)
* vanna  = d2V/dF dsigma    = -D phi(d1) d2 / sigma
* volga  = d2V/dsigma2      = vega d1 d2 / sigma
* theta  = dV/dt (calendar time, F and the rate held fixed)
         = r V - D F phi(d1) sigma / (2 sqrt T),   r = -ln D / T

Every function is vectorised with NumPy broadcasting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

FloatArray = NDArray[np.float64]

_INV_SQRT_2PI = 0.3989422804014327


def norm_pdf(x: FloatArray) -> FloatArray:
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _prep(F: ArrayLike, K: ArrayLike, T: ArrayLike, D: ArrayLike, sigma: ArrayLike,
          ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    arrs = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (F, K, T, D, sigma)))
    return arrs[0], arrs[1], arrs[2], arrs[3], arrs[4]


def d1_d2(F: ArrayLike, K: ArrayLike, T: ArrayLike,
          sigma: ArrayLike) -> tuple[FloatArray, FloatArray]:
    Fa, Ka, Ta, _, sa = _prep(F, K, T, 1.0, sigma)
    s = sa * np.sqrt(Ta)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(Fa / Ka) / s + 0.5 * s
    return d1, d1 - s


def black76_price(F: ArrayLike, K: ArrayLike, T: ArrayLike, D: ArrayLike, sigma: ArrayLike,
                  is_call: ArrayLike) -> FloatArray:
    """Discounted Black-76 price; sigma <= 0 or T <= 0 gives discounted intrinsic."""
    Fa, Ka, Ta, Da, sa = _prep(F, K, T, D, sigma)
    call = np.broadcast_to(np.asarray(is_call, dtype=bool), Fa.shape)
    w = np.where(call, 1.0, -1.0)
    intrinsic = Da * np.maximum(w * (Fa - Ka), 0.0)
    live = (sa > 0) & (Ta > 0)
    d1, d2 = d1_d2(Fa, Ka, np.where(live, Ta, 1.0), np.where(live, sa, 1.0))
    px = Da * w * (Fa * ndtr(w * d1) - Ka * ndtr(w * d2))
    return np.where(live, px, intrinsic)


def black76_delta(F: ArrayLike, K: ArrayLike, T: ArrayLike, D: ArrayLike, sigma: ArrayLike,
                  is_call: ArrayLike) -> FloatArray:
    Fa, Ka, Ta, Da, sa = _prep(F, K, T, D, sigma)
    d1, _ = d1_d2(Fa, Ka, Ta, sa)
    call = np.broadcast_to(np.asarray(is_call, dtype=bool), Fa.shape)
    return np.where(call, Da * ndtr(d1), Da * (ndtr(d1) - 1.0))


def black76_gamma(F: ArrayLike, K: ArrayLike, T: ArrayLike, D: ArrayLike,
                  sigma: ArrayLike) -> FloatArray:
    Fa, Ka, Ta, Da, sa = _prep(F, K, T, D, sigma)
    d1, _ = d1_d2(Fa, Ka, Ta, sa)
    return Da * norm_pdf(d1) / (Fa * sa * np.sqrt(Ta))


def black76_vega(F: ArrayLike, K: ArrayLike, T: ArrayLike, D: ArrayLike,
                 sigma: ArrayLike) -> FloatArray:
    Fa, Ka, Ta, Da, sa = _prep(F, K, T, D, sigma)
    d1, _ = d1_d2(Fa, Ka, Ta, sa)
    return Da * Fa * np.sqrt(Ta) * norm_pdf(d1)


def black76_vanna(F: ArrayLike, K: ArrayLike, T: ArrayLike, D: ArrayLike,
                  sigma: ArrayLike) -> FloatArray:
    Fa, Ka, Ta, Da, sa = _prep(F, K, T, D, sigma)
    d1, d2 = d1_d2(Fa, Ka, Ta, sa)
    return -Da * norm_pdf(d1) * d2 / sa


def black76_volga(F: ArrayLike, K: ArrayLike, T: ArrayLike, D: ArrayLike,
                  sigma: ArrayLike) -> FloatArray:
    Fa, Ka, Ta, Da, sa = _prep(F, K, T, D, sigma)
    d1, d2 = d1_d2(Fa, Ka, Ta, sa)
    return Da * Fa * np.sqrt(Ta) * norm_pdf(d1) * d1 * d2 / sa


def black76_theta(F: ArrayLike, K: ArrayLike, T: ArrayLike, D: ArrayLike, sigma: ArrayLike,
                  is_call: ArrayLike) -> FloatArray:
    """dV/dt per year of calendar time with F and the continuously-compounded rate fixed."""
    Fa, Ka, Ta, Da, sa = _prep(F, K, T, D, sigma)
    d1, _ = d1_d2(Fa, Ka, Ta, sa)
    r = -np.log(Da) / Ta
    v = black76_price(Fa, Ka, Ta, Da, sa, is_call)
    return r * v - Da * Fa * norm_pdf(d1) * sa / (2.0 * np.sqrt(Ta))


@dataclass(frozen=True)
class Black76Greeks:
    price: FloatArray
    delta: FloatArray
    gamma: FloatArray
    vega: FloatArray
    vanna: FloatArray
    volga: FloatArray
    theta: FloatArray


def black76_greeks(F: ArrayLike, K: ArrayLike, T: ArrayLike, D: ArrayLike, sigma: ArrayLike,
                   is_call: ArrayLike) -> Black76Greeks:
    """All first/second-order Greeks from one evaluation of d1, d2."""
    Fa, Ka, Ta, Da, sa = _prep(F, K, T, D, sigma)
    call = np.broadcast_to(np.asarray(is_call, dtype=bool), Fa.shape)
    sqrtT = np.sqrt(Ta)
    d1, d2 = d1_d2(Fa, Ka, Ta, sa)
    pdf = norm_pdf(d1)
    w = np.where(call, 1.0, -1.0)
    price = Da * w * (Fa * ndtr(w * d1) - Ka * ndtr(w * d2))
    vega = Da * Fa * sqrtT * pdf
    r = -np.log(Da) / Ta
    return Black76Greeks(
        price=price,
        delta=np.where(call, Da * ndtr(d1), Da * (ndtr(d1) - 1.0)),
        gamma=Da * pdf / (Fa * sa * sqrtT),
        vega=vega,
        vanna=-Da * pdf * d2 / sa,
        volga=vega * d1 * d2 / sa,
        theta=r * price - Da * Fa * pdf * sa / (2.0 * sqrtT),
    )

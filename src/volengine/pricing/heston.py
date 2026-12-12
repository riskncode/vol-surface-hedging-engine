"""Heston (1993) pricing with the Fang-Oosterlee (2008) COS method.

The Python reference mirrors ``cpp/src/heston_cos.cpp``:

* characteristic function of X_T = ln(F_T / F_0) under the T-forward measure
  in Albrecher et al.'s (2007) "Little Heston Trap" form (``xi - d``), with
  ``xi - d`` evaluated as ``-sigma_v^2 (u^2 + iu) / (xi + d)`` and the log
  term as ``log1p`` so the sigma_v -> 0 Black-Scholes limit is exact;
* truncation [a, b] = c1 -/+ L sqrt(c2 + sqrt(c4)) with cumulants from central
  differences of the cumulant generating function ln phi(-is);
* puts priced from the bounded put payoff coefficients
  V_k = 2/(b-a) K (psi_k(a', 0) - chi_k(a', 0)), calls by put-call parity;
  all strikes of an expiry share one set of characteristic-function values.

Greeks are central finite differences of the COS price (the COS price is
smooth in every input, so FD with relative bumps of 1e-4 is accurate to
~1e-8 relative):

* delta  dV/dF,
* gamma  d2V/dF2,
* vega   dV/dsigma for a parallel shift of sqrt(v0) and sqrt(theta)
         (the Heston analogue of a Black vega; units: per 1.00 of vol),
* vanna  d2V/dF dsigma.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volengine import cpp_module, use_cpp
from volengine.pricing.implied_vol import implied_vol

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class HestonParams:
    kappa: float
    theta: float
    sigma_v: float
    rho: float
    v0: float

    def __post_init__(self) -> None:
        if min(self.kappa, self.theta, self.sigma_v) <= 0 or self.v0 < 0:
            raise ValueError("kappa, theta, sigma_v must be positive and v0 non-negative")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("rho must lie in (-1, 1)")

    @property
    def feller_ratio(self) -> float:
        """2 kappa theta / sigma_v^2; < 1 means the variance can touch zero."""
        return 2.0 * self.kappa * self.theta / self.sigma_v**2

    def as_array(self) -> FloatArray:
        return np.array([self.kappa, self.theta, self.sigma_v, self.rho, self.v0])

    @classmethod
    def from_array(cls, x: ArrayLike) -> HestonParams:
        a = np.asarray(x, dtype=np.float64)
        return cls(float(a[0]), float(a[1]), float(a[2]), float(a[3]), float(a[4]))

    def shift_vol(self, dsig: float) -> HestonParams:
        """Parallel shift of sqrt(v0) and sqrt(theta) by ``dsig``."""
        return replace(
            self,
            v0=(np.sqrt(self.v0) + dsig) ** 2,
            theta=(np.sqrt(self.theta) + dsig) ** 2,
        )


def _complex_log1p(z: ComplexArray) -> ComplexArray:
    w = 1.0 + z
    wm1 = w - 1.0
    with np.errstate(all="ignore"):
        out = np.log(w) * (z / wm1)
    return np.where(wm1 == 0.0, z, out)


def heston_cf(u: ArrayLike, T: float, p: HestonParams) -> ComplexArray:
    """phi(u; T) = E[exp(i u ln(F_T / F_0))] for real or complex u."""
    uc = np.asarray(u, dtype=np.complex128)
    s2 = p.sigma_v * p.sigma_v
    q = uc * uc + 1j * uc
    xi = p.kappa - p.sigma_v * p.rho * 1j * uc
    d = np.sqrt(xi * xi + s2 * q)
    xpd = xi + d
    xmd_s2 = -q / xpd
    g2 = s2 * xmd_s2 / xpd
    edt = np.exp(-d * T)
    one_m_edt = 1.0 - edt
    log_term = _complex_log1p(g2 * one_m_edt / (1.0 - g2))
    C = p.kappa * p.theta * (xmd_s2 * T - 2.0 * log_term / s2)
    Dterm = xmd_s2 * one_m_edt / (1.0 - g2 * edt)
    return np.exp(C + Dterm * p.v0)


def _cgf(s: float, T: float, p: HestonParams) -> float:
    return float(np.log(heston_cf(np.array([-1j * s]), T, p)[0].real))


def heston_cumulants(T: float, p: HestonParams) -> tuple[float, float, float]:
    h1, h2, h4 = 1e-4, 1e-3, 2e-2
    c1 = (_cgf(h1, T, p) - _cgf(-h1, T, p)) / (2.0 * h1)
    c2 = (_cgf(h2, T, p) - 2.0 * _cgf(0.0, T, p) + _cgf(-h2, T, p)) / (h2 * h2)
    c4 = (_cgf(2 * h4, T, p) - 4.0 * _cgf(h4, T, p) + 6.0 * _cgf(0.0, T, p)
          - 4.0 * _cgf(-h4, T, p) + _cgf(-2 * h4, T, p)) / h4**4
    var_proxy = max(p.v0, p.theta) * T
    if not np.isfinite(c1):
        c1 = -0.5 * var_proxy
    if not np.isfinite(c2) or c2 <= 0.0:
        c2 = var_proxy * (1.0 + p.sigma_v)
    if not np.isfinite(c4) or c4 < 0.0:
        c4 = 0.0
    return c1, c2, c4


def cos_interval(T: float, p: HestonParams, L: float = 10.0) -> tuple[float, float]:
    c1, c2, c4 = heston_cumulants(T, p)
    half = L * np.sqrt(c2 + np.sqrt(c4))
    return c1 - half, c1 + half


def _cos_price_py(F: float, D: float, T: float, K: FloatArray, is_call: NDArray[np.bool_],
                  p: HestonParams, n_terms: int, L: float) -> FloatArray:
    a, b = cos_interval(T, p, L)
    width = b - a
    k_idx = np.arange(n_terms)
    u = k_idx * np.pi / width
    A = (heston_cf(u, T, p) * np.exp(-1j * u * a)).real
    x = np.log(F / K)
    ap = x + a
    bp = x + b
    c = ap
    d = np.minimum(bp, 0.0)
    theta_d = np.pi * (d - ap) / width
    kd = np.outer(theta_d, k_idx)
    cos_d, sin_d = np.cos(kd), np.sin(kd)
    ed = np.exp(d)[:, None]
    ec = np.exp(c)[:, None]
    chi = (cos_d * ed - ec + u * (sin_d * ed)) / (1.0 + u * u)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(k_idx == 0, (d - c)[:, None], sin_d / np.where(u == 0, 1.0, u))
    terms = A * (psi - chi)
    terms[:, 0] *= 0.5
    put_unit = 2.0 / width * terms.sum(axis=1)
    put_unit = np.where(d > c, put_unit, 0.0)
    put = np.maximum(D * K * put_unit, 0.0)
    price = np.where(is_call, put + D * (F - K), put)
    return np.maximum(price, 0.0)


def heston_price(F: float, D: float, T: float, K: ArrayLike, is_call: ArrayLike,
                 p: HestonParams, n_terms: int = 128, L: float = 10.0,
                 backend: str = "auto") -> FloatArray:
    """COS prices of European options sharing (F, D, T)."""
    Ka = np.ascontiguousarray(np.asarray(K, dtype=np.float64).ravel())
    call = np.ascontiguousarray(np.broadcast_to(np.asarray(is_call, dtype=bool), Ka.shape))
    if use_cpp(backend):
        out = cpp_module().heston_cos_price(
            float(F), float(D), float(T), Ka, call, p.kappa, p.theta, p.sigma_v, p.rho, p.v0,
            n_terms=n_terms, L=L,
        )
        return np.asarray(out)
    return _cos_price_py(float(F), float(D), float(T), Ka, call, p, n_terms, L)


def heston_price_batch(F: ArrayLike, D: ArrayLike, T: ArrayLike, K: ArrayLike, is_call: ArrayLike,
                       p: HestonParams, n_terms: int = 128, L: float = 10.0,
                       backend: str = "auto") -> FloatArray:
    """COS prices for options with arbitrary (F, D, T); rows sharing an expiry
    should be contiguous so the characteristic function is evaluated once."""
    arrs = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (F, D, T, K)))
    Fa, Da, Ta, Ka = (np.ascontiguousarray(a.ravel()) for a in arrs)
    call = np.ascontiguousarray(np.broadcast_to(np.asarray(is_call, dtype=bool), Ka.shape))
    if use_cpp(backend):
        return np.asarray(cpp_module().heston_cos_price_batch(
            Fa, Da, Ta, Ka, call, p.kappa, p.theta, p.sigma_v, p.rho, p.v0,
            n_terms=n_terms, L=L,
        ))
    out = np.empty_like(Ka)
    start = 0
    n = Ka.size
    while start < n:
        end = start + 1
        while end < n and Fa[end] == Fa[start] and Da[end] == Da[start] and Ta[end] == Ta[start]:
            end += 1
        out[start:end] = _cos_price_py(Fa[start], Da[start], Ta[start], Ka[start:end],
                                       call[start:end], p, n_terms, L)
        start = end
    return out


def heston_implied_vol(F: float, D: float, T: float, K: ArrayLike, p: HestonParams,
                       n_terms: int = 128, L: float = 10.0, backend: str = "auto") -> FloatArray:
    """Black implied vols of Heston prices (OTM options are inverted)."""
    Ka = np.asarray(K, dtype=np.float64).ravel()
    call = Ka >= F
    px = heston_price(F, D, T, Ka, call, p, n_terms, L, backend)
    return implied_vol(px, F, Ka, T, D, call, backend)


@dataclass(frozen=True)
class HestonGreeks:
    price: FloatArray
    delta: FloatArray
    gamma: FloatArray
    vega: FloatArray
    vanna: FloatArray


def heston_greeks(F: float, D: float, T: float, K: ArrayLike, is_call: ArrayLike,
                  p: HestonParams, n_terms: int = 128, L: float = 10.0,
                  rel_bump: float = 1e-4, vol_bump: float = 1e-4,
                  backend: str = "auto") -> HestonGreeks:
    """Central finite-difference Greeks of the COS price (see module doc)."""
    def px(f: float, prm: HestonParams) -> FloatArray:
        return heston_price(f, D, T, K, is_call, prm, n_terms, L, backend)

    h = rel_bump * F
    up_p, dn_p = p.shift_vol(vol_bump), p.shift_vol(-vol_bump)
    v0 = px(F, p)
    vu, vd = px(F + h, p), px(F - h, p)
    s_up, s_dn = px(F, up_p), px(F, dn_p)
    uu, ud = px(F + h, up_p), px(F + h, dn_p)
    du, dd = px(F - h, up_p), px(F - h, dn_p)
    return HestonGreeks(
        price=v0,
        delta=(vu - vd) / (2.0 * h),
        gamma=(vu - 2.0 * v0 + vd) / (h * h),
        vega=(s_up - s_dn) / (2.0 * vol_bump),
        vanna=(uu - ud - du + dd) / (4.0 * h * vol_bump),
    )

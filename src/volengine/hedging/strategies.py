"""Hedging policies for a short option book.

All policies see the same :class:`StepView`: a vectorised snapshot of the
market (one row per Monte Carlo path, or a single row in historical replay)
holding the book options and the hedge option ``H`` (last column). A policy
returns target holdings of the underlying ``w_S`` and of ``H`` ``w_H``.

Policies
--------
``unhedged``
    w_S = w_H = 0.
``bs_delta``
    Black-76 delta at each option's own market implied vol (sticky strike):
    w_S = -sum_i q_i Delta_BS,i dF_i/dS.
``sabr_bartlett``
    Bartlett (2006) delta: Delta_BS + Vega_BS (dsigma/dF + rho nu / F^beta
    dsigma/dalpha), with (rho, nu) calibrated to the smile at inception and
    alpha re-marked to the current ATM implied vol at every rebalance (the
    usual desk practice: the fast parameter follows the market, the shape
    parameters are refreshed slowly). In historical replay (rho, nu) are
    refitted to every snapshot instead.
``heston_delta_vega``
    Model delta and vega from a Heston model; vega is neutralised with H and
    the residual delta with the underlying:
        w_H = -Vega_port / Vega_H,   w_S = -(Delta_port + w_H Delta_H).
    The hedger never observes the latent variance: it backs out v_t from the
    market price of H under its own parameters (a one-dimensional implied-v0
    calibration per rebalance), so a hedger with wrong parameters is
    penalised exactly as it would be on a desk.

Heston Greeks in the synthetic engine come from :class:`HestonGrid`: COS
prices on a (ln(F/K), sqrt(v)) grid per time-to-expiry, smoothed by a bicubic
spline whose analytic derivatives give delta, vega, and their cross terms.
Homogeneity V(F, K) = F V(1, K/F) makes one grid serve every strike and path.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.interpolate import RectBivariateSpline

from volengine.pricing.black76 import black76_delta, black76_vega
from volengine.pricing.heston import HestonParams, heston_greeks, heston_price
from volengine.pricing.implied_vol import implied_vol
from volengine.pricing.sabr import (
    sabr_alpha_from_atm,
    sabr_vol_partials_vec,
)
from volengine.utils.config import EngineSection

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


# --------------------------------------------------------------------------- market view


@dataclass
class StepView:
    """Market at one rebalance time. Option columns: book options then H (last)."""

    t: float
    S: FloatArray                # (P,)
    F: FloatArray                # (P, M+1) forward of each option's expiry
    K: FloatArray                # (M+1,)
    tau: FloatArray              # (M+1,) time to expiry
    D: FloatArray                # (M+1,) discount factor to expiry
    is_call: BoolArray           # (M+1,)
    qty: FloatArray              # (M,) book quantities (negative = short)
    price: FloatArray            # (P, M+1) market prices (USD)
    iv: FloatArray               # (P, M+1) market implied vols
    atm_iv: FloatArray           # (P, M+1) market ATM implied vol at each option's expiry
    dFdS: FloatArray             # (M+1,) dF/dS = exp((r - q) tau)
    true_s: FloatArray | None = None          # (P,) sqrt of latent variance (synthetic only)
    smiles: dict[float, pl.DataFrame] | None = None  # replay: inverted OTM chain per expiry

    @property
    def n_paths(self) -> int:
        return int(self.S.shape[0])

    @property
    def n_book(self) -> int:
        return int(self.qty.shape[0])


@dataclass
class HedgeTargets:
    w_S: FloatArray   # (P,) units of the underlying
    w_H: FloatArray   # (P,) contracts of the hedge option
    model_delta: FloatArray | None = None  # (P,) book delta seen by the policy (in S units)


def delta_targets(book_delta: FloatArray, qty: FloatArray, dFdS: FloatArray) -> HedgeTargets:
    """w_S = -sum_i q_i Delta_i dF_i/dS (book_delta is w.r.t. each option's forward)."""
    port = (book_delta * (qty * dFdS[: qty.size])[None, :]).sum(axis=1)
    return HedgeTargets(-port, np.zeros_like(port), port)


def delta_vega_targets(book_delta: FloatArray, book_vega: FloatArray, h_delta: FloatArray,
                       h_vega: FloatArray, qty: FloatArray, dFdS: FloatArray) -> HedgeTargets:
    m = qty.size
    port_delta = (book_delta * (qty * dFdS[:m])[None, :]).sum(axis=1)
    port_vega = (book_vega * qty[None, :]).sum(axis=1)
    safe = np.where(np.abs(h_vega) > 1e-12, h_vega, np.nan)
    w_H = np.nan_to_num(-port_vega / safe, nan=0.0)
    w_S = -(port_delta + w_H * h_delta * dFdS[m])
    return HedgeTargets(w_S, w_H, port_delta)


# --------------------------------------------------------------------------- strategies


class Strategy:
    name: str = "base"
    uses_option: bool = False

    def prepare(self, view: StepView) -> None:
        """Called once with the inception view (calibrations happen here)."""

    def targets(self, view: StepView) -> HedgeTargets:
        raise NotImplementedError


class Unhedged(Strategy):
    name = "unhedged"

    def targets(self, view: StepView) -> HedgeTargets:
        z = np.zeros(view.n_paths)
        return HedgeTargets(z, z.copy(), z.copy())


class BSDelta(Strategy):
    name = "bs_delta"

    def targets(self, view: StepView) -> HedgeTargets:
        m = view.n_book
        d = black76_delta(view.F[:, :m], view.K[None, :m], view.tau[None, :m], view.D[None, :m],
                          np.nan_to_num(view.iv[:, :m], nan=1e-4), view.is_call[None, :m])
        return delta_targets(d, view.qty, view.dFdS)


class SabrBartlett(Strategy):
    """Bartlett delta; (rho, nu) per expiry from the inception smile (or each snapshot)."""

    name = "sabr_bartlett"

    def __init__(self, beta: float = 1.0, obloj: bool = True,
                 smile_at: Callable[[float, float, FloatArray], FloatArray] | None = None,
                 refit_each_step: bool = False) -> None:
        self.beta = beta
        self.obloj = obloj
        self.smile_at = smile_at      # (tau, F, K grid) -> market IVs at inception
        self.refit_each_step = refit_each_step
        self.shape: dict[float, tuple[float, float]] = {}

    def _fit(self, tau: float, F: float, K: FloatArray, iv: FloatArray,
             dsigma: FloatArray | None = None) -> tuple[float, float]:
        from volengine.calibration.sabr_calibrator import calibrate_slice
        from volengine.utils.config import SabrSection

        ds = np.full(K.shape, 0.01) if dsigma is None else dsigma
        sl = calibrate_slice(K, iv, ds, F, 1.0, tau, SabrSection(beta=self.beta, obloj=self.obloj))
        return sl.params.rho, sl.params.nu

    def _fit_from_view(self, view: StepView, keys: FloatArray) -> None:
        """Fit (rho, nu) for every book expiry; ``keys`` label the expiries
        (inception time-to-expiry) so shapes survive as calendar time passes."""
        m = view.n_book
        done: set[float] = set()
        for i in range(m):
            key = float(keys[i])
            tau = float(view.tau[i])
            if key in done:
                continue
            done.add(key)
            if view.smiles is not None and tau in view.smiles and view.smiles[tau].height >= 3:
                sl = view.smiles[tau]
                self.shape[key] = self._fit(tau, float(sl["F"][0]), sl["strike"].to_numpy(),
                                            sl["iv_mid"].to_numpy(), sl["dsigma"].to_numpy())
            elif key in self.shape:
                continue  # expiry missing from this snapshot: keep the last fitted shape
            elif self.smile_at is not None:
                F0 = float(view.F[0, i])
                K = F0 * np.exp(np.linspace(-0.6, 0.5, 23) * max(np.sqrt(tau), 0.1))
                self.shape[key] = self._fit(tau, F0, K, self.smile_at(tau, F0, K))
            else:
                raise ValueError(f"SabrBartlett: no smile for expiry tau={tau:.4f} and no "
                                 "earlier fit to fall back on")

    def prepare(self, view: StepView) -> None:
        self._tau0 = view.tau.copy()
        self._fit_from_view(view, self._tau0)

    def targets(self, view: StepView) -> HedgeTargets:
        m = view.n_book
        keys = self._tau0[:m]  # shape parameters are attached to the expiry
        if self.refit_each_step:
            self._fit_from_view(view, keys)
        deltas = np.empty((view.n_paths, m))
        alphas: dict[float, FloatArray] = {}
        for i in range(m):
            rho, nu = self.shape[float(keys[i])]
            F = view.F[:, i]
            tau = float(view.tau[i])
            if tau not in alphas:  # alpha is shared by every strike of an expiry
                alphas[tau] = sabr_alpha_from_atm(F, tau, view.atm_iv[:, i], self.beta, rho, nu,
                                                  self.obloj)
            alpha = alphas[tau]
            vol, dF, da = sabr_vol_partials_vec(F, view.K[i], tau, alpha, self.beta, rho, nu,
                                                self.obloj)
            d_bs = black76_delta(F, view.K[i], tau, view.D[i], vol, view.is_call[i])
            vega = black76_vega(F, view.K[i], tau, view.D[i], vol)
            deltas[:, i] = d_bs + vega * (dF + rho * nu / F**self.beta * da)
        return delta_targets(deltas, view.qty, view.dFdS)


class HestonGreekProvider:
    """Returns Heston (delta w.r.t. F, vega w.r.t. sqrt(v)) for every option column."""

    def greeks(self, view: StepView) -> tuple[FloatArray, FloatArray]:
        raise NotImplementedError

    def prepare(self, view: StepView) -> None:
        """Optional inception hook."""


class HestonDeltaVega(Strategy):
    name = "heston_delta_vega"
    uses_option = True

    def __init__(self, provider: HestonGreekProvider, label: str | None = None) -> None:
        self.provider = provider
        if label:
            self.name = label

    def prepare(self, view: StepView) -> None:
        self.provider.prepare(view)

    def targets(self, view: StepView) -> HedgeTargets:
        m = view.n_book
        delta, vega = self.provider.greeks(view)
        return delta_vega_targets(delta[:, :m], vega[:, :m], delta[:, m], vega[:, m],
                                  view.qty, view.dFdS)


# --------------------------------------------------------------------------- Heston grids


class HestonGrid:
    """Normalised Heston call prices G(x, s) = C(F=1, K=e^{-x}) / D on a uniform grid.

    x = ln(F/K), s = sqrt(v). A bicubic spline is fitted once to the COS
    prices; its value and partials G, G_x, G_s, G_xs at the grid nodes then
    define a bicubic Hermite interpolant (C1, fourth-order accurate) that is
    evaluated with 16 vectorised gathers per point, several times faster than
    FITPACK's ``ev`` for the thousands of paths queried at every rebalance.
    For any F, K, D:  C = D F G(x, s),  dC/dF = D (G + G_x),  dC/ds = D F G_s.
    Puts follow from parity (dP/dF = dC/dF - D, same vega).
    """

    def __init__(self, params: HestonParams, tau: float, x_grid: FloatArray, s_grid: FloatArray,
                 n_terms: int = 128, L: float = 10.0, backend: str = "auto") -> None:
        if tau <= 0:
            raise ValueError("HestonGrid needs tau > 0")
        self.params = params
        self.tau = tau
        self.x = x_grid
        self.s = s_grid
        self.hx = float(x_grid[1] - x_grid[0])
        self.hs = float(s_grid[1] - s_grid[0])
        K = np.exp(-x_grid)
        call = np.ones(K.size, dtype=bool)
        G = np.empty((x_grid.size, s_grid.size))
        for j, s in enumerate(s_grid):
            p = HestonParams(params.kappa, params.theta, params.sigma_v, params.rho, float(s * s))
            G[:, j] = heston_price(1.0, 1.0, tau, K, call, p, n_terms, L, backend)
        spline = RectBivariateSpline(x_grid, s_grid, G, kx=3, ky=3)
        self._G = np.ascontiguousarray(G)
        self._Gx = np.ascontiguousarray(spline(x_grid, s_grid, dx=1))
        self._Gs = np.ascontiguousarray(spline(x_grid, s_grid, dy=1))
        self._Gxs = np.ascontiguousarray(spline(x_grid, s_grid, dx=1, dy=1))

    def _eval(self, x: FloatArray, s: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """(G, G_x, G_s) by bicubic Hermite interpolation."""
        nx, ns = self._G.shape
        fx = (x - self.x[0]) / self.hx
        fs = (s - self.s[0]) / self.hs
        ix = np.clip(np.floor(fx).astype(np.intp), 0, nx - 2)
        js = np.clip(np.floor(fs).astype(np.intp), 0, ns - 2)
        t = fx - ix
        u = fs - js
        t2, u2 = t * t, u * u
        t3, u3 = t2 * t, u2 * u
        # Hermite basis (value / slope at nodes 0 and 1) and derivatives.
        A0, A1 = 2 * t3 - 3 * t2 + 1, -2 * t3 + 3 * t2
        B0, B1 = (t3 - 2 * t2 + t) * self.hx, (t3 - t2) * self.hx
        dA0, dA1 = (6 * t2 - 6 * t) / self.hx, (-6 * t2 + 6 * t) / self.hx
        dB0, dB1 = 3 * t2 - 4 * t + 1, 3 * t2 - 2 * t
        C0, C1 = 2 * u3 - 3 * u2 + 1, -2 * u3 + 3 * u2
        E0, E1 = (u3 - 2 * u2 + u) * self.hs, (u3 - u2) * self.hs
        dC0, dC1 = (6 * u2 - 6 * u) / self.hs, (-6 * u2 + 6 * u) / self.hs
        dE0, dE1 = 3 * u2 - 4 * u + 1, 3 * u2 - 2 * u
        val = np.zeros_like(t)
        gx = np.zeros_like(t)
        gs = np.zeros_like(t)
        for a, (Aa, Ba, dAa, dBa) in enumerate(((A0, B0, dA0, dB0), (A1, B1, dA1, dB1))):
            for b, (Cb, Eb, dCb, dEb) in enumerate(((C0, E0, dC0, dE0), (C1, E1, dC1, dE1))):
                flat = (ix + a) * ns + (js + b)
                g = self._G.ravel()[flat]
                g_x = self._Gx.ravel()[flat]
                g_s = self._Gs.ravel()[flat]
                g_xs = self._Gxs.ravel()[flat]
                val += Aa * Cb * g + Ba * Cb * g_x + Aa * Eb * g_s + Ba * Eb * g_xs
                gx += dAa * Cb * g + dBa * Cb * g_x + dAa * Eb * g_s + dBa * Eb * g_xs
                gs += Aa * dCb * g + Ba * dCb * g_x + Aa * dEb * g_s + Ba * dEb * g_xs
        return val, gx, gs

    def _xs(self, F: FloatArray, K: FloatArray | float,
            s: FloatArray) -> tuple[FloatArray, FloatArray]:
        x = np.clip(np.log(F / K), self.x[0], self.x[-1])
        return x, np.clip(s, self.s[0], self.s[-1])

    def price(self, F: FloatArray, K: FloatArray | float, D: float, s: FloatArray,
              is_call: bool) -> FloatArray:
        x, ss = self._xs(F, K, s)
        G, _, _ = self._eval(x, ss)
        call = np.maximum(D * F * G, D * np.maximum(F - K, 0.0))
        return call if is_call else call - D * (F - K)

    def price_vega(self, F: FloatArray, K: FloatArray | float, D: float, s: FloatArray,
                   is_call: bool) -> tuple[FloatArray, FloatArray]:
        x, ss = self._xs(F, K, s)
        G, _, Gs = self._eval(x, ss)
        call = np.maximum(D * F * G, D * np.maximum(F - K, 0.0))
        return (call if is_call else call - D * (F - K)), D * F * Gs

    def delta_vega(self, F: FloatArray, K: FloatArray | float, D: float, s: FloatArray,
                   is_call: bool) -> tuple[FloatArray, FloatArray]:
        x, ss = self._xs(F, K, s)
        G, Gx, Gs = self._eval(x, ss)
        delta = D * (G + Gx) - (0.0 if is_call else D)
        return delta, D * F * Gs

    def vega_s(self, F: FloatArray, K: FloatArray | float, D: float, s: FloatArray) -> FloatArray:
        x, ss = self._xs(F, K, s)
        return D * F * self._eval(x, ss)[2]


class GridCache:
    """HestonGrid per time-to-expiry (rounded to 1e-10 years) for one parameter set."""

    def __init__(self, params: HestonParams, engine: EngineSection, s_max: float,
                 backend: str = "auto") -> None:
        self.params = params
        self.engine = engine
        self.backend = backend
        self.x = np.linspace(-engine.grid_x_max, engine.grid_x_max, engine.grid_n_x)
        self.s = np.linspace(engine.grid_s_min, s_max, engine.grid_n_s)
        self._cache: dict[float, HestonGrid] = {}

    def get(self, tau: float) -> HestonGrid:
        key = round(float(tau), 10)
        grid = self._cache.get(key)
        if grid is None:
            grid = HestonGrid(self.params, key, self.x, self.s, self.engine.cos_terms,
                              self.engine.cos_L, self.backend)
            self._cache[key] = grid
        return grid


class GridHestonProvider(HestonGreekProvider):
    """Synthetic-engine Heston Greeks under the hedger's parameters.

    The latent sqrt(v) is implied from the market price of H (last column) by
    a vectorised safeguarded Newton solve on the hedger's grid.
    """

    def __init__(self, cache: GridCache) -> None:
        self.cache = cache
        self.last_s_hat: FloatArray | None = None

    def implied_s(self, view: StepView, tol: float = 1e-9, max_iter: int = 50) -> FloatArray:
        """sqrt(v) that reprices H under the hedger's parameters (per path).

        Safeguarded Newton (bisection fallback) on the spline, warm-started
        from the previous rebalance and iterating only on unconverged paths.
        Paths whose target lies outside the grid's price range end at the
        nearest grid bound.
        """
        h = view.n_book
        grid = self.cache.get(float(view.tau[h]))
        F = view.F[:, h]
        K = float(view.K[h])
        D = float(view.D[h])
        target = view.price[:, h]
        is_call = bool(view.is_call[h])
        n = F.size
        lo = np.full(n, grid.s[0])
        hi = np.full(n, grid.s[-1])
        start = self.last_s_hat if (self.last_s_hat is not None
                                    and self.last_s_hat.shape == F.shape) else view.atm_iv[:, h]
        s = np.clip(np.nan_to_num(start, nan=0.5), lo, hi)
        active = np.arange(n)
        for _ in range(max_iter):
            if active.size == 0:
                break
            sa = s[active]
            px, vega = grid.price_vega(F[active], K, D, sa, is_call)
            f = px - target[active]
            lo_a = np.where(f < 0, sa, lo[active])
            hi_a = np.where(f >= 0, sa, hi[active])
            lo[active], hi[active] = lo_a, hi_a
            ok = vega > 1e-12
            nxt = np.where(ok, sa - f / np.where(ok, vega, 1.0), 0.5 * (lo_a + hi_a))
            nxt = np.where((nxt > lo_a) & (nxt < hi_a), nxt, 0.5 * (lo_a + hi_a))
            s[active] = nxt
            done = (np.abs(nxt - sa) < tol) | ((hi_a - lo_a) < tol)
            active = active[~done]
        return s

    def greeks(self, view: StepView) -> tuple[FloatArray, FloatArray]:
        s_hat = self.implied_s(view)
        self.last_s_hat = s_hat
        n = view.K.size
        delta = np.empty((view.n_paths, n))
        vega = np.empty((view.n_paths, n))
        for i in range(n):
            grid = self.cache.get(float(view.tau[i]))
            delta[:, i], vega[:, i] = grid.delta_vega(view.F[:, i], float(view.K[i]),
                                                      float(view.D[i]), s_hat,
                                                      bool(view.is_call[i]))
        return delta, vega


class CalibratedHestonProvider(HestonGreekProvider):
    """Historical replay: recalibrate Heston to every snapshot, COS FD Greeks."""

    def __init__(self, heston_cfg: Any = None, backend: str = "auto") -> None:
        self.heston_cfg = heston_cfg
        self.backend = backend
        self.fits: list[Any] = []

    def greeks(self, view: StepView) -> tuple[FloatArray, FloatArray]:
        from volengine.calibration.heston_calibrator import calibrate_heston

        if not view.smiles:
            raise ValueError("CalibratedHestonProvider needs view.smiles")
        quotes = pl.concat(list(view.smiles.values()))
        fit = calibrate_heston(quotes, self.heston_cfg, self.backend)
        self.fits.append(fit)
        p = fit.params
        n = view.K.size
        delta = np.empty((view.n_paths, n))
        vega = np.empty((view.n_paths, n))
        for i in range(n):
            g = heston_greeks(float(view.F[0, i]), float(view.D[i]), float(view.tau[i]),
                              np.array([view.K[i]]), np.array([view.is_call[i]]), p,
                              backend=self.backend)
            # Vega w.r.t. sqrt(v0) only (instantaneous vol), consistent with the grid provider.
            s0 = float(np.sqrt(p.v0))
            up = HestonParams(p.kappa, p.theta, p.sigma_v, p.rho, (s0 + 1e-4) ** 2)
            dn = HestonParams(p.kappa, p.theta, p.sigma_v, p.rho, max(s0 - 1e-4, 1e-6) ** 2)
            pu = heston_price(float(view.F[0, i]), float(view.D[i]), float(view.tau[i]),
                              np.array([view.K[i]]), np.array([view.is_call[i]]), up,
                              backend=self.backend)
            pd = heston_price(float(view.F[0, i]), float(view.D[i]), float(view.tau[i]),
                              np.array([view.K[i]]), np.array([view.is_call[i]]), dn,
                              backend=self.backend)
            delta[:, i] = g.delta[0]
            vega[:, i] = (pu[0] - pd[0]) / (s0 + 1e-4 - max(s0 - 1e-4, 1e-6))
        return delta, vega


# --------------------------------------------------------------------------- helpers


def market_smile_from_grid(cache: GridCache, s0: float, backend: str = "auto",
                           ) -> Callable[[float, float, FloatArray], FloatArray]:
    """(tau, F, K) -> market implied vols at inception from the DGP grid."""
    def smile(tau: float, F: float, K: FloatArray) -> FloatArray:
        grid = cache.get(tau)
        px = np.array([grid.price(np.array([F]), float(k), 1.0, np.array([s0]), bool(k >= F))[0]
                       for k in K])
        return implied_vol(px, F, K, tau, 1.0, K >= F, backend)
    return smile

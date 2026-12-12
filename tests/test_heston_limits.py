"""Heston COS pricer: limits, characteristic-function invariants, convergence.

Gate: as sigma_v -> 1e-5 with v0 = theta the COS price matches Black-76
within 1e-7 (both backends).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from tests.conftest import BACKENDS
from volengine.pricing import (
    HestonParams,
    black76_delta,
    black76_price,
    heston_cf,
    heston_greeks,
    heston_implied_vol,
    heston_price,
)
from volengine.pricing.heston import cos_interval, heston_cumulants

BS_LIMIT_TOL = 1e-7
STRESS = HestonParams(kappa=2.0, theta=0.5, sigma_v=1.2, rho=-0.6, v0=0.45)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("T", [0.02, 0.25, 1.0, 3.0])
@pytest.mark.parametrize("vol", [0.2, 0.8])
def test_black_scholes_limit(backend: str, T: float, vol: float) -> None:
    F, D = 100.0, math.exp(-0.03 * T)
    p = HestonParams(kappa=1.5, theta=vol**2, sigma_v=1e-5, rho=0.0, v0=vol**2)
    K = F * np.exp(np.linspace(-2.5, 2.5, 81) * vol * math.sqrt(T))
    call = K >= F
    hp = heston_price(F, D, T, K, call, p, backend=backend)
    bs = black76_price(F, K, T, D, vol, call)
    assert np.max(np.abs(hp - bs)) < BS_LIMIT_TOL


@pytest.mark.parametrize("backend", BACKENDS)
def test_black_scholes_limit_btc_scale(backend: str) -> None:
    """Same limit at Deribit scale: error relative to D F below 1e-9."""
    F, D, T, vol = 97_250.0, 0.99, 0.5, 0.55
    p = HestonParams(kappa=3.0, theta=vol**2, sigma_v=1e-5, rho=0.0, v0=vol**2)
    K = F * np.exp(np.linspace(-1.2, 1.2, 49))
    hp = heston_price(F, D, T, K, K >= F, p, backend=backend)
    bs = black76_price(F, K, T, D, vol, K >= F)
    assert np.max(np.abs(hp - bs)) / (D * F) < 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_deterministic_variance_limit(backend: str) -> None:
    """sigma_v -> 0 with v0 != theta: Black-76 at the integrated variance
    theta + (v0 - theta)(1 - e^{-kappa T}) / (kappa T)."""
    F, D, T = 100.0, 0.97, 0.8
    p = HestonParams(kappa=2.5, theta=0.36, sigma_v=1e-5, rho=0.0, v0=0.16)
    var = p.theta + (p.v0 - p.theta) * (1 - math.exp(-p.kappa * T)) / (p.kappa * T)
    K = np.linspace(50.0, 180.0, 27)
    hp = heston_price(F, D, T, K, K >= F, p, backend=backend)
    bs = black76_price(F, K, T, D, math.sqrt(var), K >= F)
    assert np.max(np.abs(hp - bs)) < BS_LIMIT_TOL


@pytest.mark.parametrize("backend", BACKENDS)
def test_limit_error_shrinks_with_vol_of_vol(backend: str) -> None:
    F, D, T, vol = 100.0, 1.0, 1.0, 0.5
    K = np.linspace(60.0, 160.0, 21)
    errs = []
    for sv in (1e-1, 1e-2, 1e-3, 1e-4):
        p = HestonParams(kappa=2.0, theta=vol**2, sigma_v=sv, rho=-0.5, v0=vol**2)
        errs.append(np.max(np.abs(heston_price(F, D, T, K, K >= F, p, backend=backend)
                                  - black76_price(F, K, T, D, vol, K >= F))))
    assert all(a > b for a, b in itertools.pairwise(errs))
    assert errs[-1] < 1e-2 * errs[0]


def test_characteristic_function_invariants() -> None:
    for T in (0.05, 1.0, 5.0):
        assert abs(heston_cf(np.array([0.0]), T, STRESS)[0] - 1.0) < 1e-14
        # E[F_T / F_0] = phi(-i) = 1: the forward is a martingale.
        assert abs(heston_cf(np.array([-1j]), T, STRESS)[0] - 1.0) < 1e-12
        u = np.linspace(0.1, 60.0, 400)
        phi = heston_cf(u, T, STRESS)
        assert np.all(np.abs(phi) <= 1.0 + 1e-14)
        np.testing.assert_allclose(heston_cf(-u, T, STRESS), np.conj(phi), atol=1e-14)


def test_little_trap_has_no_branch_cut_jumps() -> None:
    """Long maturity and high vol-of-vol: the original Heston form jumps across
    the principal branch of the complex log; the Albrecher form is continuous.

    Any characteristic function satisfies |phi'(u)| = |E[i X e^{iuX}]| <= E|X|
    <= sqrt(c2 + c1^2), so a finite-difference slope above that bound on a fine
    grid can only be a discontinuity."""
    p = HestonParams(kappa=0.5, theta=0.6, sigma_v=2.5, rho=-0.8, v0=0.6)
    T = 10.0
    u = np.linspace(0.0, 40.0, 40_001)
    phi = heston_cf(u, T, p)
    assert np.all(np.isfinite(phi))
    c1, c2, _ = heston_cumulants(T, p)
    slope = np.abs(np.diff(phi)) / (u[1] - u[0])
    assert slope.max() <= math.sqrt(c2 + c1 * c1) * (1.0 + 1e-6)


def test_cumulants_match_closed_form() -> None:
    p = STRESS
    for T in (0.1, 1.0, 4.0):
        c1, c2, c4 = heston_cumulants(T, p)
        e = math.exp(-p.kappa * T)
        c1_exact = (1 - e) * (p.theta - p.v0) / (2 * p.kappa) - 0.5 * p.theta * T
        assert abs(c1 - c1_exact) < 1e-6
        assert c2 > 0.0 and c4 >= 0.0
        a, b = cos_interval(T, p)
        assert a < c1 < b
        assert b - a > 10.0 * math.sqrt(c2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cos_converges_in_number_of_terms(backend: str) -> None:
    F, D, T = 100.0, 1.0, 2.0
    K = F * np.exp(np.linspace(-1.5, 1.0, 30))
    a = heston_price(F, D, T, K, K >= F, STRESS, n_terms=128, backend=backend)
    b = heston_price(F, D, T, K, K >= F, STRESS, n_terms=4096, L=14.0, backend=backend)
    assert np.max(np.abs(a - b)) < 1e-5
    c = heston_price(F, D, T, K, K >= F, STRESS, n_terms=32, backend=backend)
    assert np.max(np.abs(c - b)) > np.max(np.abs(a - b))


@pytest.mark.parametrize("backend", BACKENDS)
def test_put_call_parity_and_static_bounds(backend: str) -> None:
    F, D, T = 97_250.0, 0.985, 0.4
    K = F * np.exp(np.linspace(-1.0, 1.0, 81))
    calls = heston_price(F, D, T, K, np.ones_like(K, dtype=bool), STRESS, backend=backend)
    puts = heston_price(F, D, T, K, np.zeros_like(K, dtype=bool), STRESS, backend=backend)
    np.testing.assert_allclose(calls - puts, D * (F - K), atol=1e-9 * D * F)
    assert np.all(calls >= np.maximum(D * (F - K), 0.0) - 1e-9 * F)
    assert np.all(calls <= D * F)
    assert np.all(np.diff(calls) < 0.0)
    slopes = np.diff(calls) / np.diff(K)
    assert np.all(np.diff(slopes) > -1e-12)
    assert np.all((slopes > -D) & (slopes < 0.0))


@pytest.mark.parametrize("backend", BACKENDS)
def test_feller_violation_still_prices(backend: str) -> None:
    p = HestonParams(kappa=4.0, theta=0.31, sigma_v=2.7, rho=-0.22, v0=0.36)
    assert p.feller_ratio < 1.0
    F, D, T = 97_250.0, 0.99, 0.25
    K = F * np.exp(np.linspace(-0.8, 0.8, 33))
    iv = heston_implied_vol(F, D, T, K, p, backend=backend)
    assert np.all(np.isfinite(iv)) and np.all((iv > 0.1) & (iv < 3.0))


@pytest.mark.parametrize("backend", BACKENDS)
def test_negative_correlation_gives_downward_skew(backend: str) -> None:
    F, D, T = 100.0, 1.0, 0.5
    K = F * np.exp(np.linspace(-0.3, 0.3, 13))
    down = heston_implied_vol(F, D, T, K, HestonParams(2.0, 0.25, 0.8, -0.7, 0.25),
                              backend=backend)
    up = heston_implied_vol(F, D, T, K, HestonParams(2.0, 0.25, 0.8, 0.7, 0.25), backend=backend)
    assert np.all(np.diff(down) < 0.0)
    assert np.all(np.diff(up) > 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_greeks_signs_and_bs_limit(backend: str) -> None:
    F, D, T, vol = 100.0, 0.98, 0.5, 0.6
    K = np.array([70.0, 90.0, 100.0, 115.0, 150.0])
    g = heston_greeks(F, D, T, K, np.ones(5, dtype=bool), STRESS, backend=backend)
    assert np.all((g.delta > 0.0) & (g.delta < D))
    assert np.all(g.gamma > 0.0) and np.all(g.vega > 0.0)
    lim = HestonParams(1.5, vol**2, 1e-5, 0.0, vol**2)
    gl = heston_greeks(F, D, T, K, np.ones(5, dtype=bool), lim, backend=backend)
    np.testing.assert_allclose(gl.delta, black76_delta(F, K, T, D, vol, True), atol=1e-6)

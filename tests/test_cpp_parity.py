"""C++ kernels vs. the pure-Python references.

Gate: max absolute error between the Python reference and the C++ kernel is
below 1e-12 for every deterministic kernel (prices are compared relative to
D F so the bound is scale-free; at F = 1 it is an absolute bound). The QE
simulator uses a different RNG in each language, so its parity is
distributional; the C++ kernel is additionally checked for seed determinism
and thread-count invariance.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.conftest import requires_cpp
from volengine import cpp_module
from volengine.hedging import qe_paths_numpy
from volengine.pricing import (
    HestonParams,
    SabrParams,
    bartlett_delta,
    black76_price,
    black76_vega,
    heston_cf,
    heston_price,
    heston_price_batch,
    implied_vol,
    sabr_vol,
    sabr_vol_partials,
)
from volengine.pricing.heston import cos_interval, heston_cumulants

pytestmark = requires_cpp

PARITY_TOL = 1e-12

HESTON_SETS = [
    HestonParams(4.04, 0.314, 2.68, -0.218, 0.355),   # fitted to the snapshot (Feller < 1)
    HestonParams(1.5, 0.04, 0.3, -0.7, 0.05),         # equity-like
    HestonParams(2.0, 0.5, 1.2, -0.6, 0.45),          # stress
    HestonParams(0.8, 0.2, 0.05, 0.3, 0.1),           # near Black-Scholes, positive rho
]
SABR_SETS = [
    SabrParams(alpha=0.6, beta=1.0, rho=-0.4, nu=1.1),
    SabrParams(alpha=0.45, beta=1.0, rho=0.2, nu=2.5),
    SabrParams(alpha=60.0, beta=0.5, rho=-0.1, nu=0.8),
]


def test_norm_cdf_pdf() -> None:
    c = cpp_module()
    for x in np.linspace(-38.0, 8.0, 461):
        assert abs(c.norm_cdf(float(x)) - 0.5 * math.erfc(-x / math.sqrt(2.0))) < PARITY_TOL
        assert abs(c.norm_pdf(float(x)) - math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)) \
            < PARITY_TOL


def test_black76_price_and_vega() -> None:
    c = cpp_module()
    rng = np.random.default_rng(0)
    n = 5_000
    F = np.full(n, 1.0)
    K = np.exp(rng.uniform(-1.5, 1.5, n))
    T = rng.uniform(0.001, 3.0, n)
    D = np.exp(-0.05 * T)
    s = rng.uniform(0.01, 3.0, n)
    call = rng.random(n) < 0.5
    assert np.max(np.abs(c.black76_price_batch(F, K, T, D, s, call)
                         - black76_price(F, K, T, D, s, call))) < PARITY_TOL
    vega_c = np.array([c.black76_vega(1.0, k, t, d, v) for k, t, d, v in
                       zip(K[:500], T[:500], D[:500], s[:500], strict=True)])
    assert np.max(np.abs(vega_c - black76_vega(1.0, K[:500], T[:500], D[:500], s[:500]))) \
        < PARITY_TOL


def test_implied_vol_solver() -> None:
    rng = np.random.default_rng(1)
    n = 3_000
    F = np.full(n, 97_250.0)
    K = F * np.exp(rng.uniform(-1.0, 1.0, n))
    T = rng.uniform(0.003, 2.0, n)
    D = np.exp(-0.04 * T)
    s = rng.uniform(0.05, 2.5, n)
    call = rng.random(n) < 0.5
    px = black76_price(F, K, T, D, s, call)
    iv_c = implied_vol(px, F, K, T, D, call, backend="cpp")
    iv_p = implied_vol(px, F, K, T, D, call, backend="python")
    assert np.array_equal(np.isnan(iv_c), np.isnan(iv_p))
    ok = np.isfinite(iv_c)
    assert np.max(np.abs(iv_c[ok] - iv_p[ok])) < PARITY_TOL


@pytest.mark.parametrize("p", HESTON_SETS)
def test_heston_characteristic_function(p: HestonParams) -> None:
    c = cpp_module()
    u = np.linspace(0.0, 200.0, 2001)
    for T in (0.01, 0.5, 3.0):
        phi_c = np.asarray(c.heston_cf(u, T, p.kappa, p.theta, p.sigma_v, p.rho, p.v0))
        assert np.max(np.abs(phi_c - heston_cf(u, T, p))) < PARITY_TOL


@pytest.mark.parametrize("p", HESTON_SETS)
def test_heston_cumulants_and_interval(p: HestonParams) -> None:
    """c1 and c2 agree to 1e-12. c4 is a fourth finite difference of the CGF,
    which amplifies last-bit differences of the two complex-log
    implementations by ~h^-4, so it is compared at 1e-8 relative; it only sets
    the truncation width, and the prices themselves agree to 1e-12 (below)."""
    c = cpp_module()
    for T in (0.02, 0.7, 2.5):
        c1c, c2c, c4c = c.heston_cumulants(T, p.kappa, p.theta, p.sigma_v, p.rho, p.v0)
        c1p, c2p, c4p = heston_cumulants(T, p)
        assert abs(c1c - c1p) < PARITY_TOL
        assert abs(c2c - c2p) < PARITY_TOL
        assert abs(c4c - c4p) < 1e-8 * max(1.0, abs(c4p))
        ic = c.cos_interval(T, p.kappa, p.theta, p.sigma_v, p.rho, p.v0, 10.0)
        ip = cos_interval(T, p)
        assert np.max(np.abs(np.asarray(ic) - np.asarray(ip))) < 1e-9 * (ip[1] - ip[0])


@pytest.mark.parametrize("p", HESTON_SETS)
def test_heston_cos_prices(p: HestonParams) -> None:
    F, D = 1.0, 0.98
    K = np.exp(np.linspace(-1.5, 1.2, 55))
    call = K >= F
    for T in (0.01, 0.25, 1.0, 2.5):
        a = heston_price(F, D, T, K, call, p, backend="cpp")
        b = heston_price(F, D, T, K, call, p, backend="python")
        assert np.max(np.abs(a - b)) < PARITY_TOL


def test_heston_cos_batch_mixed_expiries() -> None:
    rng = np.random.default_rng(2)
    p = HESTON_SETS[0]
    n = 400
    T = rng.choice(np.array([0.02, 0.1, 0.4, 1.0]), n)
    F = np.exp(0.06 * T)
    D = np.exp(-0.04 * T)
    K = F * np.exp(rng.uniform(-0.8, 0.8, n))
    call = rng.random(n) < 0.5
    a = heston_price_batch(F, D, T, K, call, p, backend="cpp")
    b = heston_price_batch(F, D, T, K, call, p, backend="python")
    assert np.max(np.abs(a - b)) < PARITY_TOL


@pytest.mark.parametrize("p", SABR_SETS)
def test_sabr_vol_and_partials(p: SabrParams) -> None:
    F = 1.0 if p.beta == 1.0 else 100.0
    K = F * np.concatenate([np.exp(np.linspace(-1.2, 1.2, 61)), [1.0 + 5e-6, 1.0 - 5e-6, 1.0]])
    for T in (0.02, 0.5, 2.0):
        for obloj in (True, False):
            a = sabr_vol(F, K, T, p, obloj, backend="cpp")
            b = sabr_vol(F, K, T, p, obloj, backend="python")
            assert np.max(np.abs(a - b)) < PARITY_TOL
            pa = sabr_vol_partials(F, K, T, p, obloj, backend="cpp")
            pb = sabr_vol_partials(F, K, T, p, obloj, backend="python")
            for name in ("vol", "dF", "dalpha", "drho", "dnu"):
                x, y = getattr(pa, name), getattr(pb, name)
                scale = max(1.0, float(np.max(np.abs(y))))
                assert np.max(np.abs(x - y)) / scale < PARITY_TOL, name


def test_bartlett_delta() -> None:
    p = SABR_SETS[0]
    F, T, D = 1.0, 0.4, 0.99
    K = np.exp(np.linspace(-0.8, 0.8, 41))
    call = K >= F
    a = bartlett_delta(F, K, T, D, p, call, backend="cpp")
    b = bartlett_delta(F, K, T, D, p, call, backend="python")
    assert np.max(np.abs(a - b)) < PARITY_TOL


# --------------------------------------------------------------------------- QE simulator


def test_qe_seed_determinism_and_thread_invariance() -> None:
    c = cpp_module()
    p = HESTON_SETS[0]
    args = (97_250.0, 0.04, 0.0, 0.25, 30, 4_000, p.kappa, p.theta, p.sigma_v, p.rho, p.v0)
    S1, v1 = c.qe_simulate(*args, seed=3, n_threads=1)
    S2, v2 = c.qe_simulate(*args, seed=3, n_threads=4)
    S3, _ = c.qe_simulate(*args, seed=4, n_threads=2)
    np.testing.assert_array_equal(S1, S2)
    np.testing.assert_array_equal(v1, v2)
    assert not np.array_equal(S1, S3)


def test_qe_cpp_and_numpy_agree_in_distribution() -> None:
    """Same scheme, different RNGs: terminal moments agree within MC error."""
    c = cpp_module()
    p = HESTON_SETS[0]
    S0, r, T, n_steps, n = 100.0, 0.03, 0.5, 40, 40_000
    Sc, vc = c.qe_simulate(S0, r, 0.0, T, n_steps, n, p.kappa, p.theta, p.sigma_v, p.rho,
                           p.v0, seed=11)
    Sp, vp = qe_paths_numpy(S0, r, 0.0, T, n_steps, n, p, seed=11)
    for xc, xp in ((Sc[:, -1], Sp[:, -1]), (vc[:, -1], vp[:, -1]),
                   (np.log(Sc[:, -1]), np.log(Sp[:, -1]))):
        se = math.sqrt(xc.var() / n + xp.var() / n)
        assert abs(xc.mean() - xp.mean()) < 4.0 * se
    for q in (0.05, 0.5, 0.95):
        assert abs(np.quantile(Sc[:, -1], q) / np.quantile(Sp[:, -1], q) - 1.0) < 0.02
    v_mean = p.theta + (p.v0 - p.theta) * math.exp(-p.kappa * T)
    assert abs(vc[:, -1].mean() / v_mean - 1.0) < 0.02
    assert vc.min() >= 0.0 and vp.min() >= 0.0

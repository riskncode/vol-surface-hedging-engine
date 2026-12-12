"""Numerical helpers shared across layers.

* Gauss-Legendre nodes/weights on arbitrary intervals (used by quadrature
  cross-checks of the COS pricer and by P&L time integrals).
* Smoothing splines for noisy total-variance slices (Dupire needs smooth
  first and second derivatives).
* Seed helpers built on ``numpy.random.SeedSequence`` so every experiment is
  reproducible and independent streams never overlap.
"""

from __future__ import annotations

import itertools
import os
import random
from collections.abc import Callable
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import BSpline, make_smoothing_spline

FloatArray = NDArray[np.float64]


# --------------------------------------------------------------------------- quadrature


@lru_cache(maxsize=32)
def _legendre_reference(n: int) -> tuple[FloatArray, FloatArray]:
    x, w = np.polynomial.legendre.leggauss(n)
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def gauss_legendre(n: int, a: float = -1.0, b: float = 1.0) -> tuple[FloatArray, FloatArray]:
    """Nodes and weights of the ``n``-point Gauss-Legendre rule on ``[a, b]``.

    Exact for polynomials of degree ``2n - 1``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if not np.isfinite(a) or not np.isfinite(b) or b <= a:
        raise ValueError("require finite a < b")
    x, w = _legendre_reference(n)
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    return mid + half * x, half * w


def integrate_gauss_legendre(
    f: Callable[[FloatArray], ArrayLike],
    a: float,
    b: float,
    n: int = 64,
    panels: int = 1,
) -> float:
    """Composite Gauss-Legendre integral of a vectorised ``f`` over ``[a, b]``."""
    if panels < 1:
        raise ValueError("panels must be >= 1")
    edges = np.linspace(a, b, panels + 1)
    total = 0.0
    for lo, hi in itertools.pairwise(edges):
        x, w = gauss_legendre(n, float(lo), float(hi))
        total += float(np.dot(w, np.asarray(f(x), dtype=np.float64)))
    return total


# --------------------------------------------------------------------------- splines


def smoothing_spline(
    x: ArrayLike,
    y: ArrayLike,
    weights: ArrayLike | None = None,
    lam: float | None = None,
) -> BSpline:
    """Cubic smoothing spline (penalised on the second derivative).

    ``lam=None`` selects the penalty by generalised cross-validation. Inputs
    are sorted and duplicate abscissae are merged by weighted averaging, so
    noisy market slices can be passed directly. The returned ``BSpline``
    supports ``.derivative(1)`` and ``.derivative(2)``.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    wa = np.ones_like(xa) if weights is None else np.asarray(weights, dtype=np.float64)
    if xa.shape != ya.shape or xa.shape != wa.shape or xa.ndim != 1:
        raise ValueError("x, y and weights must be 1-D arrays of equal length")
    ok = np.isfinite(xa) & np.isfinite(ya) & np.isfinite(wa) & (wa > 0)
    xa, ya, wa = xa[ok], ya[ok], wa[ok]
    order = np.argsort(xa, kind="stable")
    xa, ya, wa = xa[order], ya[order], wa[order]
    ux, inverse = np.unique(xa, return_inverse=True)
    if ux.size != xa.size:
        wsum = np.bincount(inverse, weights=wa)
        ya = np.bincount(inverse, weights=wa * ya) / wsum
        wa = wsum
        xa = ux
    if xa.size < 5:
        raise ValueError("smoothing_spline needs at least 5 distinct points")
    return make_smoothing_spline(xa, ya, w=wa, lam=lam)


# --------------------------------------------------------------------------- seeds


def make_rng(seed: int | np.random.SeedSequence | None) -> np.random.Generator:
    """PCG64 generator from an int / SeedSequence (``None`` -> OS entropy)."""
    return np.random.default_rng(seed)


def spawn_rngs(seed: int, n: int) -> list[np.random.Generator]:
    """``n`` statistically independent generators derived from one seed."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


def derive_seed(seed: int, *keys: int) -> int:
    """Deterministic 63-bit child seed for C++ kernels (e.g. per expiry/regime)."""
    ss = np.random.SeedSequence(seed, spawn_key=tuple(int(k) for k in keys))
    return int(ss.generate_state(1, dtype=np.uint64)[0] >> np.uint64(1))


def set_global_seed(seed: int) -> None:
    """Seed Python's and NumPy's legacy global RNGs and PYTHONHASHSEED."""
    random.seed(seed)
    np.random.seed(seed % (2**32))  # noqa: NPY002 - legacy global state on purpose
    os.environ["PYTHONHASHSEED"] = str(seed)

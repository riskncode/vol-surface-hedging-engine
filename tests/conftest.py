"""Shared fixtures: the frozen offline snapshot, its cleaned and inverted
chain, and the SABR / Heston fits. Session-scoped so the expensive steps run
once per test session; everything is deterministic (fixed seeds)."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from volengine import HAS_CPP
from volengine.calibration import (
    HestonFit,
    SabrSurfaceFit,
    calibrate_heston,
    calibrate_sabr_surface,
)
from volengine.data import CleanChain, clean_chain, holdout_split, load_chain, offline_truth
from volengine.pricing import invert_quotes
from volengine.utils.config import (
    HedgingConfig,
    SurfaceConfig,
    load_hedging_config,
    load_surface_config,
)

requires_cpp = pytest.mark.skipif(not HAS_CPP, reason="C++ extension _volengine_cpp not built")

BACKENDS = ["python", pytest.param("cpp", marks=requires_cpp)]


def pytest_report_header(config: pytest.Config) -> str:
    return f"volengine C++ extension available: {HAS_CPP}"


@pytest.fixture(scope="session")
def surface_cfg() -> SurfaceConfig:
    return load_surface_config()


@pytest.fixture(scope="session")
def hedging_cfg() -> HedgingConfig:
    return load_hedging_config()


@pytest.fixture(scope="session")
def truth() -> dict[str, Any]:
    return offline_truth()


@pytest.fixture(scope="session")
def raw_chain(surface_cfg: SurfaceConfig) -> pl.DataFrame:
    return load_chain(surface_cfg, source="offline")


@pytest.fixture(scope="session")
def clean(raw_chain: pl.DataFrame, surface_cfg: SurfaceConfig) -> CleanChain:
    return clean_chain(raw_chain, surface_cfg)


@pytest.fixture(scope="session")
def quotes(clean: CleanChain) -> pl.DataFrame:
    return invert_quotes(clean.otm)


@pytest.fixture(scope="session")
def sabr_fit(quotes: pl.DataFrame, surface_cfg: SurfaceConfig) -> SabrSurfaceFit:
    return calibrate_sabr_surface(quotes, surface_cfg.sabr)


@pytest.fixture(scope="session")
def heston_fit(quotes: pl.DataFrame, surface_cfg: SurfaceConfig) -> HestonFit:
    return calibrate_heston(quotes, surface_cfg.heston)


@pytest.fixture(scope="session")
def holdout(quotes: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, Any]:
    """20% of strikes per expiry plus one intermediate expiry held out."""
    expiries = quotes["expiry"].unique().sort().to_list()
    mid_expiry = expiries[len(expiries) // 2]
    train, test = holdout_split(quotes, strike_fraction=0.2, seed=11, holdout_expiry=mid_expiry)
    return train, test, mid_expiry


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20260115)

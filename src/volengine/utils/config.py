"""Pydantic schemas for the YAML experiment configs.

Every field in ``configs/*.yaml`` is declared here with its type and domain,
so a typo or an out-of-range value fails at load time with a precise message
instead of silently changing an experiment. Models forbid unknown keys.
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Source checkout layout: <root>/src/volengine/utils/config.py. A non-editable
# install can point at a checkout with VOLENGINE_ROOT.
REPO_ROOT = Path(os.environ.get("VOLENGINE_ROOT", Path(__file__).resolve().parents[3]))
CONFIG_DIR = REPO_ROOT / "configs"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


Bounds = tuple[float, float]


def _check_bounds(name: str, b: Bounds) -> Bounds:
    lo, hi = b
    if not lo < hi:
        raise ValueError(f"{name}: lower bound {lo} must be < upper bound {hi}")
    return b


# --------------------------------------------------------------------------- surface


class DataSection(_Strict):
    currency: Literal["BTC", "ETH"] = "BTC"
    source: Literal["offline", "live"] = "offline"
    snapshot_path: str = "data/sample/deribit_btc_2026_snapshot.parquet"
    api_base_url: str = "https://www.deribit.com/api/v2"
    request_timeout_s: float = Field(10.0, gt=0)
    max_retries: int = Field(3, ge=0, le=10)
    snapshot_seed: int = 20260115

    def resolved_snapshot_path(self, root: Path = REPO_ROOT) -> Path:
        p = Path(self.snapshot_path)
        return p if p.is_absolute() else root / p


class FilterSection(_Strict):
    min_bid: float = Field(0.0, ge=0)
    max_rel_spread: float = Field(0.15, gt=0, le=2.0)
    min_open_interest: float = Field(1.0, ge=0)
    min_days_to_expiry: float = Field(2.0, ge=0)
    max_abs_log_moneyness: float = Field(1.5, gt=0)


class ExpiryBuckets(_Strict):
    targets_years: list[float] = Field(min_length=1)
    tolerance_years: float = Field(0.06, gt=0)
    holdout_expiry_index: int = Field(4, ge=0)

    @field_validator("targets_years")
    @classmethod
    def _increasing(cls, v: list[float]) -> list[float]:
        if any(t <= 0 for t in v):
            raise ValueError("expiry targets must be positive")
        if any(b <= a for a, b in itertools.pairwise(v)):
            raise ValueError("expiry targets must be strictly increasing")
        return v

    @model_validator(mode="after")
    def _holdout_inside(self) -> ExpiryBuckets:
        n = len(self.targets_years)
        if not 0 < self.holdout_expiry_index < n - 1:
            raise ValueError(
                "holdout_expiry_index must point to an intermediate expiry "
                f"(1..{n - 2}), got {self.holdout_expiry_index}"
            )
        return self


class ForwardBootstrap(_Strict):
    n_atm_pairs: int = Field(6, ge=2)
    weight_power: float = Field(1.0, ge=0)
    min_pairs: int = Field(3, ge=2)
    max_discount_rate: float = Field(0.25, gt=0)

    @model_validator(mode="after")
    def _pairs(self) -> ForwardBootstrap:
        if self.min_pairs > self.n_atm_pairs:
            raise ValueError("min_pairs cannot exceed n_atm_pairs")
        return self


class IVSolverSection(_Strict):
    sigma_lo: float = Field(1e-8, gt=0)
    sigma_hi: float = Field(10.0, gt=0)
    vega_floor: float = Field(1e-8, gt=0)
    xtol: float = Field(1e-15, gt=0)
    max_iter: int = Field(100, ge=1)
    use_cpp: bool = True

    @model_validator(mode="after")
    def _bracket(self) -> IVSolverSection:
        if self.sigma_lo >= self.sigma_hi:
            raise ValueError("sigma_lo must be < sigma_hi")
        return self


class SabrBounds(_Strict):
    alpha: Bounds = (1e-4, 5.0)
    rho: Bounds = (-0.999, 0.999)
    nu: Bounds = (1e-4, 5.0)

    @model_validator(mode="after")
    def _valid(self) -> SabrBounds:
        _check_bounds("alpha", self.alpha)
        _check_bounds("rho", self.rho)
        _check_bounds("nu", self.nu)
        if self.rho[0] <= -1 or self.rho[1] >= 1:
            raise ValueError("rho bounds must lie strictly inside (-1, 1)")
        if self.alpha[0] <= 0 or self.nu[0] < 0:
            raise ValueError("alpha must be positive and nu non-negative")
        return self


class SabrSection(_Strict):
    beta: float = Field(1.0, ge=0, le=1)
    obloj: bool = True
    weight_eps: float = Field(1e-6, gt=0)
    bounds: SabrBounds = SabrBounds()
    max_nfev: int = Field(400, ge=10)


class HestonBounds(_Strict):
    kappa: Bounds = (0.05, 15.0)
    theta: Bounds = (0.01, 2.0)
    sigma_v: Bounds = (0.05, 5.0)
    rho: Bounds = (-0.99, 0.5)
    v0: Bounds = (0.01, 2.0)

    @model_validator(mode="after")
    def _valid(self) -> HestonBounds:
        for name in ("kappa", "theta", "sigma_v", "rho", "v0"):
            _check_bounds(name, getattr(self, name))
        for name in ("kappa", "theta", "sigma_v", "v0"):
            if getattr(self, name)[0] <= 0:
                raise ValueError(f"{name} lower bound must be positive")
        if self.rho[0] <= -1 or self.rho[1] >= 1:
            raise ValueError("rho bounds must lie strictly inside (-1, 1)")
        return self

    def as_arrays(self) -> tuple[list[float], list[float]]:
        """(lower, upper) in parameter order (kappa, theta, sigma_v, rho, v0)."""
        order = ("kappa", "theta", "sigma_v", "rho", "v0")
        return [getattr(self, n)[0] for n in order], [getattr(self, n)[1] for n in order]


class HestonSection(_Strict):
    cos_terms: int = Field(128, ge=16)
    cos_L: float = Field(10.0, gt=0)
    global_search: Literal["sobol", "differential_evolution"] = "sobol"
    sobol_points: int = Field(32, ge=1)
    de_maxiter: int = Field(30, ge=1)
    de_popsize: int = Field(12, ge=4)
    local_method: Literal["least_squares", "L-BFGS-B"] = "least_squares"
    seed: int = 7
    bounds: HestonBounds = HestonBounds()

    @field_validator("sobol_points")
    @classmethod
    def _power_of_two(cls, v: int) -> int:
        if v & (v - 1):
            raise ValueError("sobol_points must be a power of two (balanced Sobol sample)")
        return v


class ValidationSection(_Strict):
    holdout_strike_fraction: float = Field(0.2, gt=0, lt=1)
    holdout_seed: int = 11


class Grid1D(_Strict):
    min: float
    max: float
    n: int = Field(ge=3)

    @model_validator(mode="after")
    def _ordered(self) -> Grid1D:
        if self.min >= self.max:
            raise ValueError("grid min must be < max")
        return self


class ArbitrageSection(_Strict):
    calendar_tol: float = Field(1e-10, ge=0)
    butterfly_tol: float = Field(1e-10, ge=0)
    k_grid: Grid1D = Grid1D(min=-1.0, max=1.0, n=121)
    t_grid_points: int = Field(40, ge=3)
    block_on_violation: bool = True


class SurfaceConfig(_Strict):
    data: DataSection = DataSection()
    filters: FilterSection = FilterSection()
    expiry_buckets: ExpiryBuckets
    forward_bootstrap: ForwardBootstrap = ForwardBootstrap()
    iv_solver: IVSolverSection = IVSolverSection()
    sabr: SabrSection = SabrSection()
    heston: HestonSection = HestonSection()
    validation: ValidationSection = ValidationSection()
    arbitrage: ArbitrageSection = ArbitrageSection()


# --------------------------------------------------------------------------- hedging


class HestonDGP(_Strict):
    kappa: float = Field(gt=0)
    theta: float = Field(gt=0)
    sigma_v: float = Field(gt=0)
    rho: float = Field(gt=-1, lt=1)
    v0: float = Field(gt=0)

    @property
    def feller_ratio(self) -> float:
        """2 kappa theta / sigma_v^2 (diagnostic only; QE handles ratio < 1)."""
        return 2.0 * self.kappa * self.theta / self.sigma_v**2


class SimulationSection(_Strict):
    dgp_source: Literal["fitted", "config"] = "fitted"  # fitted: Heston fit to the snapshot
    n_paths: int = Field(5000, ge=2)
    n_steps: int = Field(60, ge=1)
    horizon_years: float = Field(gt=0)
    spot: float = Field(gt=0)
    rate: float = 0.0
    dividend_yield: float = 0.0
    antithetic: bool = True
    psi_c: float = Field(1.5, ge=1.0, le=2.0)
    heston: HestonDGP

    @property
    def dt(self) -> float:
        return self.horizon_years / self.n_steps


class BookPosition(_Strict):
    kind: Literal["call", "put"]
    moneyness: float = Field(gt=0, description="strike / initial forward")
    expiry_years: float = Field(gt=0)
    quantity: float

    @field_validator("quantity")
    @classmethod
    def _nonzero(cls, v: float) -> float:
        if v == 0:
            raise ValueError("position quantity must be non-zero")
        return v


class BookSection(_Strict):
    positions: list[BookPosition] = Field(min_length=1)


class HedgeInstrument(_Strict):
    kind: Literal["call", "put"] = "call"
    moneyness: float = Field(1.0, gt=0)
    expiry_years: float = Field(gt=0)


class RebalanceSection(_Strict):
    mode: Literal["clock", "band"] = "clock"
    clock_every_n_steps: int = Field(1, ge=1)
    band_delta_tolerance: float = Field(0.05, ge=0)


class SpotCosts(_Strict):
    half_spread_bps: float = Field(0.5, ge=0)
    maker_fee_bps: float = Field(0.0)
    taker_fee_bps: float = Field(5.0, ge=0)
    use_taker: bool = True

    @property
    def fee_bps(self) -> float:
        return self.taker_fee_bps if self.use_taker else self.maker_fee_bps


class OptionCosts(_Strict):
    spread_regimes_bps: list[float] = Field(default_factory=lambda: [0.0, 5.0, 15.0])
    maker_fee_bps: float = 0.0
    taker_fee_bps: float = Field(3.0, ge=0)
    use_taker: bool = True

    @field_validator("spread_regimes_bps")
    @classmethod
    def _nonneg(cls, v: list[float]) -> list[float]:
        if not v or any(x < 0 for x in v):
            raise ValueError("spread regimes must be a non-empty list of non-negative bps")
        return v

    @property
    def fee_bps(self) -> float:
        return self.taker_fee_bps if self.use_taker else self.maker_fee_bps


class CostSection(_Strict):
    spot: SpotCosts = SpotCosts()
    option: OptionCosts = OptionCosts()
    option_fee_cap_premium_frac: float = Field(0.125, gt=0)  # Deribit: fee <= 12.5% of premium
    unwind_at_horizon: bool = False  # pay costs to close hedges at the horizon


class MisspecifiedHedger(_Strict):
    """Perturbation applied to the data-generating Heston parameters to build a
    hedger that uses the wrong model parameters (robustness ablation)."""

    enabled: bool = True
    kappa_mult: float = Field(0.5, gt=0)
    theta_mult: float = Field(1.25, gt=0)
    sigma_v_mult: float = Field(0.6, gt=0)
    rho_shift: float = 0.25


class EngineSection(_Strict):
    """Numerical settings of the hedging engine's Heston pricing grids."""

    grid_x_max: float = Field(1.5, gt=0)     # |ln(F/K)| range of the price grid
    grid_n_x: int = Field(121, ge=11)
    grid_n_s: int = Field(41, ge=5)          # sqrt(v) nodes
    grid_s_min: float = Field(0.02, gt=0)
    cos_terms: int = Field(128, ge=16)
    cos_L: float = Field(10.0, gt=0)
    sabr_beta: float = Field(1.0, ge=0, le=1)


class RiskSection(_Strict):
    es_level: float = Field(0.99, gt=0.5, lt=1.0)


StrategyName = Literal["unhedged", "bs_delta", "sabr_bartlett", "heston_delta_vega"]
ALL_STRATEGIES: tuple[StrategyName, ...] = (
    "unhedged",
    "bs_delta",
    "sabr_bartlett",
    "heston_delta_vega",
)


class HedgingConfig(_Strict):
    seed: int = 2026
    environment: Literal["synthetic", "historical"] = "synthetic"
    simulation: SimulationSection
    book: BookSection
    hedge_instrument: HedgeInstrument
    rebalance: RebalanceSection = RebalanceSection()
    costs: CostSection = CostSection()
    strategies: list[StrategyName] = Field(default_factory=lambda: list(ALL_STRATEGIES))
    risk: RiskSection = RiskSection()
    misspecified_hedger: MisspecifiedHedger = MisspecifiedHedger()
    engine: EngineSection = EngineSection()

    @model_validator(mode="after")
    def _horizon_inside_expiries(self) -> HedgingConfig:
        h = self.simulation.horizon_years
        tol = 1e-12
        for i, pos in enumerate(self.book.positions):
            if pos.expiry_years < h - tol:
                raise ValueError(
                    f"book position {i} expires at {pos.expiry_years}y, before the hedging "
                    f"horizon {h}y"
                )
        if self.hedge_instrument.expiry_years <= h + tol:
            raise ValueError("hedge instrument must expire strictly after the hedging horizon")
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("strategies must be unique")
        return self


# --------------------------------------------------------------------------- loaders


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level of a config must be a mapping")
    return raw


def load_surface_config(path: str | Path | None = None) -> SurfaceConfig:
    """Load and validate ``configs/deribit_btc_surface.yaml`` (or ``path``)."""
    p = Path(path) if path is not None else CONFIG_DIR / "deribit_btc_surface.yaml"
    return SurfaceConfig.model_validate(load_yaml(p))


def load_hedging_config(path: str | Path | None = None) -> HedgingConfig:
    """Load and validate ``configs/hedging_experiment.yaml`` (or ``path``)."""
    p = Path(path) if path is not None else CONFIG_DIR / "hedging_experiment.yaml"
    return HedgingConfig.model_validate(load_yaml(p))

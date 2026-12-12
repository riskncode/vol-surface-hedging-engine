"""Transaction-cost models for the hedge instruments.

Costs follow Deribit's conventions (all in USD):

* **Underlying (perpetual / spot):** ``|dq| * S * (half_spread_bps + fee_bps) / 1e4``.
* **Options:** the spread and the fee are quoted in bps of *underlying
  notional* (Deribit charges 0.03% of the underlying per option contract,
  capped at 12.5% of the option premium):

      cost = |dq| * [ S * half_spread_bps / 1e4
                      + min(S * fee_bps / 1e4, cap * premium) ].

Fee regimes in the ablation vary the option bid-ask spread (0 / 5 / 15 bps of
notional), the dominant cost of vega hedging with listed options.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from volengine.utils.config import CostSection

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CostModel:
    spot_half_spread_bps: float = 0.0
    spot_fee_bps: float = 0.0
    option_half_spread_bps: float = 0.0
    option_fee_bps: float = 0.0
    option_fee_cap_frac: float = 0.125
    label: str = "zero"

    @classmethod
    def zero(cls) -> CostModel:
        return cls()

    @classmethod
    def from_config(cls, costs: CostSection, option_spread_bps: float) -> CostModel:
        """Cost model for one option-spread regime (full spread in bps of notional)."""
        return cls(
            spot_half_spread_bps=costs.spot.half_spread_bps,
            spot_fee_bps=costs.spot.fee_bps,
            option_half_spread_bps=0.5 * option_spread_bps,
            option_fee_bps=costs.option.fee_bps,
            option_fee_cap_frac=costs.option_fee_cap_premium_frac,
            label=f"{option_spread_bps:g}bps",
        )

    @property
    def is_zero(self) -> bool:
        return (self.spot_half_spread_bps == 0 and self.spot_fee_bps == 0
                and self.option_half_spread_bps == 0 and self.option_fee_bps == 0)

    def spot_cost(self, dq: ArrayLike, S: ArrayLike) -> FloatArray:
        """Cost of trading ``dq`` units of the underlying at price ``S``."""
        rate = (self.spot_half_spread_bps + self.spot_fee_bps) * 1e-4
        return np.abs(np.asarray(dq, dtype=np.float64)) * np.asarray(S, dtype=np.float64) * rate

    def option_cost(self, dq: ArrayLike, S: ArrayLike, premium: ArrayLike) -> FloatArray:
        """Cost of trading ``dq`` option contracts with ``premium`` (USD) at underlying ``S``."""
        Sa = np.asarray(S, dtype=np.float64)
        spread = Sa * self.option_half_spread_bps * 1e-4
        fee = np.minimum(Sa * self.option_fee_bps * 1e-4,
                         self.option_fee_cap_frac * np.abs(np.asarray(premium, dtype=np.float64)))
        return np.abs(np.asarray(dq, dtype=np.float64)) * (spread + fee)

    def split(self, dq: ArrayLike, S: ArrayLike,
              premium: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """(spread cost, fee) of an option trade, for reporting fees separately."""
        Sa = np.asarray(S, dtype=np.float64)
        q = np.abs(np.asarray(dq, dtype=np.float64))
        spread = q * Sa * self.option_half_spread_bps * 1e-4
        prem = np.abs(np.asarray(premium, dtype=np.float64))
        fee = q * np.minimum(Sa * self.option_fee_bps * 1e-4, self.option_fee_cap_frac * prem)
        return spread, fee

    def split_spot(self, dq: ArrayLike, S: ArrayLike) -> tuple[FloatArray, FloatArray]:
        q = np.abs(np.asarray(dq, dtype=np.float64)) * np.asarray(S, dtype=np.float64)
        return q * self.spot_half_spread_bps * 1e-4, q * self.spot_fee_bps * 1e-4

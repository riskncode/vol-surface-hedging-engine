"""Pricing kernels: Black-76, implied vol, SABR, Heston COS, Dupire.

Every model function takes ``backend="auto" | "cpp" | "python"``; ``auto``
uses the compiled kernels when available and the pure-Python references
otherwise. Both paths implement the same algorithms (see the C++ parity gate).
"""

from volengine.pricing.black76 import (
    Black76Greeks,
    black76_delta,
    black76_gamma,
    black76_greeks,
    black76_price,
    black76_theta,
    black76_vanna,
    black76_vega,
    black76_volga,
)
from volengine.pricing.dupire import (
    LocalVolGrid,
    SliceInterpolatedSurface,
    gatheral_g,
    local_variance,
    surface_derivatives,
)
from volengine.pricing.heston import (
    HestonGreeks,
    HestonParams,
    heston_cf,
    heston_greeks,
    heston_implied_vol,
    heston_price,
    heston_price_batch,
)
from volengine.pricing.implied_vol import (
    IVSolverConfig,
    implied_vol,
    implied_vol_scalar,
    invert_quotes,
)
from volengine.pricing.sabr import (
    SabrParams,
    SabrPartials,
    bartlett_delta,
    sabr_price,
    sabr_vol,
    sabr_vol_partials,
)

__all__ = [
    "Black76Greeks",
    "HestonGreeks",
    "HestonParams",
    "IVSolverConfig",
    "LocalVolGrid",
    "SabrParams",
    "SabrPartials",
    "SliceInterpolatedSurface",
    "bartlett_delta",
    "black76_delta",
    "black76_gamma",
    "black76_greeks",
    "black76_price",
    "black76_theta",
    "black76_vanna",
    "black76_vega",
    "black76_volga",
    "gatheral_g",
    "heston_cf",
    "heston_greeks",
    "heston_implied_vol",
    "heston_price",
    "heston_price_batch",
    "implied_vol",
    "implied_vol_scalar",
    "invert_quotes",
    "local_variance",
    "sabr_price",
    "sabr_vol",
    "sabr_vol_partials",
    "surface_derivatives",
]

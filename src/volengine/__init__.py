"""vol-surface-hedging-engine: volatility-surface calibration and hedging.

Layers
------
``volengine.data``         Deribit chain ingestion, cleaning, forward bootstrap.
``volengine.pricing``      Black-76, implied vol, SABR, Heston COS, Dupire.
``volengine.calibration``  Static-arbitrage gates, SABR and Heston calibrators.
``volengine.hedging``      Cost models, hedging strategies, simulator, P&L explain.
``volengine.utils``        Config schemas and numerical helpers.

The compiled extension ``volengine._volengine_cpp`` provides the hot loops
(IV inversion, Heston COS, SABR with exact partials, Andersen QE Monte Carlo).
Every kernel has a pure-Python reference implementation, so the package stays
importable when the extension has not been built; ``HAS_CPP`` reports which
path is active.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

__version__ = "0.1.0"


def _load_cpp() -> ModuleType | None:
    try:
        return import_module("volengine._volengine_cpp")
    except ImportError:
        return None


_cpp: ModuleType | None = _load_cpp()
HAS_CPP: bool = _cpp is not None


def cpp_module() -> ModuleType:
    """Return the compiled extension or raise an informative ImportError."""
    if _cpp is None:
        raise ImportError(
            "volengine._volengine_cpp is not built. Run `pip install -e . "
            "--no-build-isolation` (or `python colab_setup.py`) from the repo root."
        )
    return _cpp


def use_cpp(backend: str = "auto") -> bool:
    """Resolve a ``backend`` argument: ``"cpp"``, ``"python"`` or ``"auto"``.

    ``auto`` selects the C++ kernels when the extension is built. Asking for
    ``cpp`` explicitly when it is not built raises ImportError.
    """
    if backend == "auto":
        return HAS_CPP
    if backend == "cpp":
        cpp_module()
        return True
    if backend == "python":
        return False
    raise ValueError(f"backend must be 'auto', 'cpp' or 'python', got {backend!r}")


__all__ = ["HAS_CPP", "__version__", "cpp_module", "use_cpp"]

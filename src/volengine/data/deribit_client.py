"""Deribit option-chain snapshots: live REST fetcher, parser and offline builder.

Two sources produce the *same raw schema* (the columns of Deribit's
``public/get_book_summary_by_currency`` response plus ``index_price``), so the
rest of the pipeline never knows where a chain came from:

* **live** - :class:`DeribitClient` calls the public REST API (no key needed)
  with retries and exponential back-off.
* **offline** - :func:`build_offline_snapshot` generates a deterministic,
  statically arbitrage-free BTC chain. Cloud / Colab IPs are sometimes
  rate-limited or geo-blocked by exchanges, and CI must never depend on the
  network, so this is the default source and the frozen file
  ``data/sample/deribit_btc_2026_snapshot.parquet`` is built from it.

Offline chain construction
--------------------------
The "true" surface is an SSVI surface (Gatheral & Jacquier 2014),

    w(k, t) = theta_t / 2 * (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)),
    phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma)),

with theta_t the ATM total variance from a positive forward-variance curve.
With eta (1 + |rho|) <= 2 and 0 < gamma <= 1/2 the surface is free of
butterfly and calendar arbitrage (GJ 2014, Thm 4.2 and Cor 4.1), and it is
nested by neither SABR nor Heston, so the later model comparison is fair.

Prices embed a forward basis F(0,T) = S0 exp(b T) and a USD discount factor
D(0,T) = exp(-r T) that the put-call-parity bootstrap must recover. Quotes are
expressed in BTC as on Deribit (``premium_btc = premium_usd / underlying``),
bid/ask come from an IV half-spread that widens in the wings and at the short
end, and are rounded outward to Deribit's tick grid. A handful of deliberately
bad quotes (crossed books and stale marks) exercise the cleaner.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import ndtr

from volengine.utils.config import REPO_ROOT, DataSection, SurfaceConfig, load_surface_config

log = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]

DERIBIT_API = "https://www.deribit.com/api/v2"
EXPIRY_HOUR_UTC = 8  # Deribit options expire at 08:00 UTC
SECONDS_PER_YEAR = 365.0 * 24.0 * 3600.0  # ACT/365F

_MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}
_MONTH_NAMES = {v: k for k, v in _MONTHS.items()}
_INSTRUMENT_RE = re.compile(
    r"^(?P<ccy>[A-Z]+)-(?P<day>\d{1,2})(?P<mon>[A-Z]{3})(?P<yy>\d{2})-(?P<strike>\d+(?:d\d+)?)-(?P<cp>[CP])$"
)

# Raw schema shared by live and offline sources (Deribit field names).
RAW_SCHEMA: dict[str, Any] = {
    "instrument_name": pl.Utf8,
    "bid_price": pl.Float64,          # BTC, null when there is no bid
    "ask_price": pl.Float64,          # BTC, null when there is no ask
    "mark_price": pl.Float64,         # BTC
    "mark_iv": pl.Float64,            # percent
    "underlying_price": pl.Float64,   # USD forward / future used by Deribit
    "underlying_index": pl.Utf8,
    "index_price": pl.Float64,        # USD spot index
    "interest_rate": pl.Float64,
    "open_interest": pl.Float64,      # contracts (1 contract = 1 BTC)
    "volume": pl.Float64,             # contracts, 24h
    "creation_timestamp": pl.Int64,   # ms since epoch
}


# --------------------------------------------------------------------------- instruments


@dataclass(frozen=True)
class Instrument:
    currency: str
    expiry: datetime
    strike: float
    option_type: str  # "C" or "P"

    @property
    def is_call(self) -> bool:
        return self.option_type == "C"


def parse_instrument_name(name: str) -> Instrument:
    """Parse ``BTC-27MAR26-100000-C`` (and ETH ``...-2d5-...`` decimal strikes)."""
    m = _INSTRUMENT_RE.match(name)
    if m is None:
        raise ValueError(f"not a Deribit option instrument: {name!r}")
    mon = m["mon"]
    if mon not in _MONTHS:
        raise ValueError(f"bad month in {name!r}")
    expiry = datetime(2000 + int(m["yy"]), _MONTHS[mon], int(m["day"]), EXPIRY_HOUR_UTC,
                      tzinfo=timezone.utc)
    strike = float(m["strike"].replace("d", "."))
    return Instrument(m["ccy"], expiry, strike, m["cp"])


def format_instrument_name(currency: str, expiry: datetime, strike: float, cp: str) -> str:
    strike_txt = f"{strike:.0f}" if float(strike).is_integer() else f"{strike}".replace(".", "d")
    return f"{currency}-{expiry.day}{_MONTH_NAMES[expiry.month]}{expiry:%y}-{strike_txt}-{cp}"


def year_fraction(start: datetime, end: datetime) -> float:
    """ACT/365F year fraction."""
    return (end - start).total_seconds() / SECONDS_PER_YEAR


# --------------------------------------------------------------------------- live client


class DeribitAPIError(RuntimeError):
    """Raised when the Deribit API is unreachable or returns an error payload."""


class DeribitClient:
    """Minimal client for Deribit's public (unauthenticated) REST endpoints."""

    def __init__(
        self,
        base_url: str = DERIBIT_API,
        timeout_s: float = 10.0,
        max_retries: int = 3,
        backoff_s: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._client = httpx.Client(
            timeout=timeout_s,
            transport=transport,
            headers={"User-Agent": "volengine/0.1 (research)", "Accept": "application/json"},
        )

    def __enter__(self) -> DeribitClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _get(self, method: str, params: dict[str, Any]) -> Any:
        """GET with retries on transient failures (timeouts, 429, 5xx).

        Client errors (4xx other than 429) and proxy refusals are not retried:
        a geo-block or firewall will not clear in a few seconds, and failing
        fast lets :func:`load_raw_chain` fall back to the offline snapshot.
        """
        url = f"{self.base_url}/public/{method}"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.get(url, params=params)
            except httpx.ProxyError as exc:
                raise DeribitAPIError(f"{method}: proxy refused the connection ({exc})") from exc
            except httpx.TransportError as exc:
                last_exc = exc
            else:
                code = resp.status_code
                if code == 429 or code >= 500:
                    last_exc = DeribitAPIError(f"{method}: HTTP {code}")
                elif code >= 400:
                    raise DeribitAPIError(f"{method}: HTTP {code} {resp.reason_phrase}")
                else:
                    try:
                        payload = resp.json()
                    except ValueError as exc:
                        raise DeribitAPIError(f"{method}: response is not JSON") from exc
                    if "error" in payload:
                        raise DeribitAPIError(f"{method}: {payload['error']}")
                    if "result" not in payload:
                        raise DeribitAPIError(f"{method}: payload has no 'result'")
                    return payload["result"]
            if attempt < self.max_retries:
                time.sleep(self.backoff_s * 2**attempt)
        raise DeribitAPIError(f"{method} failed after {self.max_retries + 1} attempts: {last_exc}")

    def get_book_summary(self, currency: str = "BTC", kind: str = "option") -> list[dict[str, Any]]:
        result = self._get("get_book_summary_by_currency", {"currency": currency, "kind": kind})
        if not isinstance(result, list):
            raise DeribitAPIError("unexpected book summary payload")
        return result

    def get_index_price(self, currency: str = "BTC") -> float:
        result = self._get("get_index_price", {"index_name": f"{currency.lower()}_usd"})
        return float(result["index_price"])

    def fetch_snapshot(self, currency: str = "BTC") -> pl.DataFrame:
        """Raw option chain snapshot in :data:`RAW_SCHEMA`."""
        rows = self.get_book_summary(currency, "option")
        index_price = self.get_index_price(currency)
        return raw_frame_from_records(rows, index_price)


def raw_frame_from_records(rows: Iterable[dict[str, Any]], index_price: float) -> pl.DataFrame:
    """Coerce API records into :data:`RAW_SCHEMA` (missing fields become null)."""
    records = []
    for r in rows:
        rec: dict[str, Any] = {col: r.get(col) for col in RAW_SCHEMA}
        rec["index_price"] = float(index_price)
        for col in ("bid_price", "ask_price"):
            # Deribit reports an empty side as null or 0.
            side = rec[col]
            if side is not None and float(side) <= 0.0:
                rec[col] = None
        records.append(rec)
    if not records:
        raise DeribitAPIError("empty option chain")
    return pl.DataFrame(records, schema=RAW_SCHEMA)


# --------------------------------------------------------------------------- normalisation


CANONICAL_COLUMNS = [
    "snapshot_ts", "instrument_name", "currency", "expiry", "strike", "option_type", "is_call",
    "T", "days_to_expiry", "bid", "ask", "mid", "mark", "bid_btc", "ask_btc", "mark_btc",
    "mark_iv", "rel_spread", "underlying_price", "index_price", "open_interest", "volume",
]


def normalize_raw(raw: pl.DataFrame, snapshot_ts: datetime | None = None) -> pl.DataFrame:
    """Raw Deribit schema -> canonical chain with USD premia and year fractions.

    USD premia follow Deribit's own convention: ``premium_usd = premium_btc *
    underlying_price`` (the per-expiry forward that Deribit marks against).
    ``mid`` is null unless both sides are quoted.
    """
    missing = set(RAW_SCHEMA) - set(raw.columns)
    if missing:
        raise ValueError(f"raw chain is missing columns: {sorted(missing)}")
    if snapshot_ts is None:
        ts_ms = raw["creation_timestamp"].max()
        if ts_ms is None:
            raise ValueError("cannot infer snapshot time: creation_timestamp is empty")
        snapshot_ts = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc)  # type: ignore[arg-type]

    parsed = [parse_instrument_name(n) for n in raw["instrument_name"].to_list()]
    expiry = [p.expiry for p in parsed]
    tau = np.array([year_fraction(snapshot_ts, e) for e in expiry])

    df = raw.with_columns(
        pl.lit(snapshot_ts).alias("snapshot_ts"),
        pl.Series("currency", [p.currency for p in parsed], dtype=pl.Utf8),
        pl.Series("expiry", expiry, dtype=pl.Datetime("us", "UTC")),
        pl.Series("strike", [p.strike for p in parsed], dtype=pl.Float64),
        pl.Series("option_type", [p.option_type for p in parsed], dtype=pl.Utf8),
        pl.Series("T", tau, dtype=pl.Float64),
    ).with_columns(
        (pl.col("option_type") == "C").alias("is_call"),
        (pl.col("T") * 365.0).alias("days_to_expiry"),
        pl.col("bid_price").alias("bid_btc"),
        pl.col("ask_price").alias("ask_btc"),
        pl.col("mark_price").alias("mark_btc"),
        (pl.col("bid_price") * pl.col("underlying_price")).alias("bid"),
        (pl.col("ask_price") * pl.col("underlying_price")).alias("ask"),
        (pl.col("mark_price") * pl.col("underlying_price")).alias("mark"),
        (pl.col("mark_iv") / 100.0).alias("mark_iv"),
    ).with_columns(
        pl.when(pl.col("bid").is_not_null() & pl.col("ask").is_not_null())
        .then(0.5 * (pl.col("bid") + pl.col("ask")))
        .otherwise(None)
        .alias("mid"),
    ).with_columns(
        ((pl.col("ask") - pl.col("bid")) / pl.col("mid")).alias("rel_spread"),
    )
    df = df.with_columns(pl.col("snapshot_ts").cast(pl.Datetime("us", "UTC")))
    return df.select(CANONICAL_COLUMNS).sort(["expiry", "strike", "option_type"])


# --------------------------------------------------------------------------- offline builder


@dataclass(frozen=True)
class SSVISurface:
    """SSVI total-variance surface with a power-law phi and a forward-variance curve.

    theta_t = integral_0^t xi(s) ds with xi(s) = xi_inf + (xi_0 - xi_inf) e^{-s / tau}
    (strictly positive, so theta_t is strictly increasing).
    """

    xi_inf: float = 0.245     # long-run forward variance (~49.5% vol)
    xi_0: float = 0.34        # short-end forward variance (~58% vol: event premium)
    tau: float = 0.08         # decay time of the short-end premium (years)
    rho: float = -0.18        # BTC: mild put skew with an upside call wing
    eta: float = 1.05
    gamma: float = 0.45

    def __post_init__(self) -> None:
        if not (0.0 < self.gamma <= 0.5):
            raise ValueError("gamma must lie in (0, 1/2]")
        if self.eta * (1.0 + abs(self.rho)) > 2.0:
            raise ValueError("eta (1 + |rho|) <= 2 is required for no butterfly arbitrage")
        if min(self.xi_inf, self.xi_0, self.tau) <= 0:
            raise ValueError("forward-variance parameters must be positive")

    def theta(self, t: FloatArray | float) -> FloatArray:
        t_arr = np.asarray(t, dtype=np.float64)
        return self.xi_inf * t_arr + (self.xi_0 - self.xi_inf) * self.tau * (
            1.0 - np.exp(-t_arr / self.tau)
        )

    def phi(self, theta: FloatArray) -> FloatArray:
        return self.eta / (theta**self.gamma * (1.0 + theta) ** (1.0 - self.gamma))

    def total_variance(self, k: FloatArray, t: FloatArray | float) -> FloatArray:
        th = self.theta(t)
        ph = self.phi(th)
        pk = ph * np.asarray(k, dtype=np.float64)
        return 0.5 * th * (1.0 + self.rho * pk + np.sqrt((pk + self.rho) ** 2 + 1.0 - self.rho**2))

    def implied_vol(self, k: FloatArray, t: FloatArray | float) -> FloatArray:
        t_arr = np.asarray(t, dtype=np.float64)
        return np.sqrt(self.total_variance(k, t_arr) / t_arr)


@dataclass(frozen=True)
class OfflineMarket:
    """Market state of the frozen snapshot."""

    snapshot_ts: datetime = datetime(2026, 1, 15, 8, 0, tzinfo=timezone.utc)
    index_price: float = 97_250.0
    basis: float = 0.065          # annualised futures basis: F = S exp(b T)
    usd_rate: float = 0.04        # D(0, T) = exp(-r T)
    surface: SSVISurface = field(default_factory=SSVISurface)
    expiries: tuple[str, ...] = (
        "16JAN26", "17JAN26", "23JAN26", "30JAN26", "6FEB26", "27FEB26",
        "27MAR26", "24APR26", "26JUN26", "25SEP26", "25DEC26",
    )

    def expiry_datetimes(self) -> list[datetime]:
        out = []
        for code in self.expiries:
            m = re.match(r"(\d{1,2})([A-Z]{3})(\d{2})", code)
            if m is None:
                raise ValueError(f"bad expiry code {code}")
            out.append(datetime(2000 + int(m[3]), _MONTHS[m[2]], int(m[1]), EXPIRY_HOUR_UTC,
                                tzinfo=timezone.utc))
        return out


def _black76_undiscounted(F: FloatArray, K: FloatArray, T: FloatArray, sigma: FloatArray,
                          is_call: NDArray[np.bool_]) -> FloatArray:
    s = sigma * np.sqrt(T)
    d1 = np.log(F / K) / s + 0.5 * s
    d2 = d1 - s
    call = F * ndtr(d1) - K * ndtr(d2)
    put = K * ndtr(-d2) - F * ndtr(-d1)
    return np.where(is_call, call, put)


def deribit_tick(price_btc: FloatArray) -> FloatArray:
    """Deribit BTC option tick: 0.0001 below 0.005 BTC, 0.0005 at or above."""
    return np.where(price_btc < 0.005, 0.0001, 0.0005)


def _strike_grid(F: float, T: float, atm_vol: float) -> FloatArray:
    """Deribit-like strike ladder: fine near the money, coarse in the wings."""
    sd = atm_vol * math.sqrt(T)
    lo = F * math.exp(-max(4.0 * sd, 0.12))
    hi = F * math.exp(max(3.5 * sd, 0.10))
    if T < 0.03:
        steps = ((0.0, 500.0), (0.04, 1000.0), (0.10, 2000.0))
    elif T < 0.15:
        steps = ((0.0, 1000.0), (0.08, 2000.0), (0.20, 5000.0))
    elif T < 0.5:
        steps = ((0.0, 2000.0), (0.15, 5000.0), (0.40, 10000.0))
    else:
        steps = ((0.0, 5000.0), (0.35, 10000.0), (0.80, 20000.0))
    strikes = set()
    for side in (-1.0, 1.0):
        k = round(F / steps[0][1]) * steps[0][1]
        while lo <= k <= hi:
            strikes.add(float(k))
            dist = abs(math.log(k / F))
            step = [s for thr, s in steps if dist >= thr][-1]
            k = (math.floor(k / step) - 1) * step if side < 0 else (math.floor(k / step) + 1) * step
    return np.array(sorted(s for s in strikes if s > 0))


def build_offline_snapshot(seed: int = 20260115, market: OfflineMarket | None = None,
                           currency: str = "BTC", inject_bad_quotes: bool = True,
                           strike_reference: float | None = None) -> pl.DataFrame:
    """Deterministic, statically arbitrage-free Deribit-style BTC chain (raw schema).

    ``strike_reference`` (an index level) fixes the listed strike ladder, so a
    sequence of snapshots built with moving index prices keeps the same
    instruments listed, as on the exchange.
    """
    mkt = market or OfflineMarket()
    rng = np.random.default_rng(seed)
    ts_ms = int(mkt.snapshot_ts.timestamp() * 1000)
    rows: list[dict[str, Any]] = []

    for expiry in mkt.expiry_datetimes():
        T = year_fraction(mkt.snapshot_ts, expiry)
        if T <= 0:
            continue
        F = mkt.index_price * math.exp(mkt.basis * T)
        D = math.exp(-mkt.usd_rate * T)
        atm_vol = float(mkt.surface.implied_vol(np.array([0.0]), T)[0])
        F_ladder = F if strike_reference is None else strike_reference * math.exp(mkt.basis * T)
        K = _strike_grid(F_ladder, T, atm_vol * 1.3 if strike_reference is not None else atm_vol)
        k = np.log(K / F)
        iv = mkt.surface.implied_vol(k, T)
        z = np.abs(k) / (atm_vol * math.sqrt(T))
        quarterly = expiry.month in (3, 6, 9, 12) and expiry.day >= 22

        for cp in ("C", "P"):
            is_call = np.full(K.shape, cp == "C")
            Tv = np.full(K.shape, T)
            Fv = np.full(K.shape, F)
            # Half spread in vol points: base + wing + short-dated widening.
            h = 0.004 + 0.0035 * z + 0.012 * math.exp(-T / 0.03)
            h = h * rng.uniform(0.85, 1.15, K.shape)
            fair_usd = D * _black76_undiscounted(Fv, K, Tv, iv, is_call)
            bid_usd = D * _black76_undiscounted(Fv, K, Tv, np.maximum(iv - h, 0.01), is_call)
            ask_usd = D * _black76_undiscounted(Fv, K, Tv, iv + h, is_call)
            mark_btc = fair_usd / F
            bid_raw = bid_usd / F
            ask_raw = ask_usd / F
            bid_btc = np.floor(bid_raw / deribit_tick(bid_raw) + 1e-9) * deribit_tick(bid_raw)
            ask_btc = np.ceil(ask_raw / deribit_tick(ask_raw) - 1e-9) * deribit_tick(ask_raw)
            ask_btc = np.maximum(ask_btc, 0.0001)
            # Open interest: concentrated near the money, larger on quarterlies,
            # OTM side more popular (puts below F, calls above).
            otm_side = (K >= F) if cp == "C" else (K < F)
            base_oi = (900.0 if quarterly else 250.0) * np.exp(-0.35 * z**2)
            base_oi = base_oi * np.where(otm_side, 1.0, 0.35)
            oi = np.round(base_oi * rng.lognormal(0.0, 0.6, K.shape), 1)
            oi = np.where(rng.random(K.shape) < 0.04, 0.0, oi)
            vol24 = np.round(oi * rng.uniform(0.0, 0.25, K.shape), 1)

            underlying_index = f"{currency}-{expiry.day}{_MONTH_NAMES[expiry.month]}{expiry:%y}"
            for i in range(K.size):
                bid = float(np.round(bid_btc[i], 4))
                rows.append({
                    "instrument_name": format_instrument_name(currency, expiry, float(K[i]), cp),
                    "bid_price": bid if bid > 0.0 else None,
                    "ask_price": float(np.round(ask_btc[i], 4)),
                    "mark_price": float(mark_btc[i]),
                    "mark_iv": float(100.0 * iv[i]),
                    "underlying_price": F,
                    "underlying_index": underlying_index,
                    "index_price": mkt.index_price,
                    "interest_rate": 0.0,
                    "open_interest": float(oi[i]),
                    "volume": float(vol24[i]),
                    "creation_timestamp": ts_ms,
                })

    raw = pl.DataFrame(rows, schema=RAW_SCHEMA)
    if inject_bad_quotes:
        raw = _inject_bad_quotes(raw, rng, mkt)
    return raw.sort("instrument_name")


def _inject_bad_quotes(raw: pl.DataFrame, rng: np.random.Generator,
                       mkt: OfflineMarket) -> pl.DataFrame:
    """Two crossed books and three stale (rich) quotes in liquid strikes."""
    df = normalize_raw(raw, mkt.snapshot_ts)
    candidates = df.filter(
        (pl.col("days_to_expiry") > 5.0)
        & ((pl.col("strike") / pl.col("underlying_price")).log().abs().is_between(0.03, 0.15))
        & (pl.col("open_interest") > 20.0)
        & pl.col("bid").is_not_null()
    )["instrument_name"].to_list()
    if len(candidates) < 5:
        return raw
    picks = rng.choice(np.array(candidates), size=5, replace=False).tolist()
    crossed, stale = set(picks[:2]), set(picks[2:])
    return raw.with_columns(
        pl.when(pl.col("instrument_name").is_in(list(crossed)))
        .then(pl.col("ask_price") * 0.97)   # bid > ask after this
        .when(pl.col("instrument_name").is_in(list(stale)))
        .then(pl.col("ask_price") * 1.35)
        .otherwise(pl.col("ask_price"))
        .alias("ask_price"),
        pl.when(pl.col("instrument_name").is_in(list(crossed)))
        .then(pl.col("ask_price"))          # old ask becomes the bid
        .when(pl.col("instrument_name").is_in(list(stale)))
        .then(pl.col("bid_price") * 1.35)
        .otherwise(pl.col("bid_price"))
        .alias("bid_price"),
    )


# --------------------------------------------------------------------------- loading


def write_snapshot(raw: pl.DataFrame, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw.write_parquet(p, compression="zstd", statistics=True)
    return p


def read_snapshot(path: str | Path) -> pl.DataFrame:
    raw = pl.read_parquet(path)
    missing = set(RAW_SCHEMA) - set(raw.columns)
    if missing:
        raise ValueError(f"{path}: not a raw Deribit snapshot (missing {sorted(missing)})")
    return raw.select(list(RAW_SCHEMA)).cast(RAW_SCHEMA)  # type: ignore[arg-type]


def load_raw_chain(cfg: SurfaceConfig | DataSection | None = None, source: str | None = None,
                   root: Path = REPO_ROOT) -> pl.DataFrame:
    """Raw chain from the configured source.

    ``live`` fetches from Deribit and silently-but-loudly (``logging.warning``)
    falls back to the frozen snapshot on any network/API failure. ``offline``
    reads the frozen parquet, generating it first if it does not exist.
    """
    data = cfg.data if isinstance(cfg, SurfaceConfig) else (cfg or load_surface_config().data)
    src = source or data.source
    path = data.resolved_snapshot_path(root)
    if src == "live":
        try:
            with DeribitClient(data.api_base_url, data.request_timeout_s, data.max_retries) as cli:
                return cli.fetch_snapshot(data.currency)
        except DeribitAPIError as exc:
            log.warning("Deribit live fetch failed (%s); using offline snapshot %s", exc, path)
    if not path.is_file():
        log.info("offline snapshot %s not found; building it (seed=%d)", path, data.snapshot_seed)
        write_snapshot(build_offline_snapshot(data.snapshot_seed, currency=data.currency), path)
    return read_snapshot(path)


def load_chain(cfg: SurfaceConfig | None = None, source: str | None = None,
               root: Path = REPO_ROOT) -> pl.DataFrame:
    """Canonical (normalised) chain from the configured source."""
    return normalize_raw(load_raw_chain(cfg, source, root))


def offline_truth(market: OfflineMarket | None = None) -> dict[str, Any]:
    """Ground truth embedded in the offline chain (for tests and notebooks)."""
    mkt = market or OfflineMarket()
    exps = mkt.expiry_datetimes()
    T = np.array([year_fraction(mkt.snapshot_ts, e) for e in exps])
    return {
        "expiry": exps,
        "T": T,
        "forward": mkt.index_price * np.exp(mkt.basis * T),
        "discount": np.exp(-mkt.usd_rate * T),
        "surface": mkt.surface,
        "snapshot_ts": mkt.snapshot_ts,
    }


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``python -m volengine.data.generate_snapshot``)."""
    p = argparse.ArgumentParser(description="Fetch or build a Deribit option-chain snapshot.")
    p.add_argument("--source", choices=["offline", "live"], default="offline")
    p.add_argument("--currency", default="BTC")
    p.add_argument("--seed", type=int, default=None, help="offline builder seed")
    p.add_argument("--out", type=Path, default=None, help="output parquet path")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_surface_config()
    out = args.out or cfg.data.resolved_snapshot_path()
    if args.source == "live":
        with DeribitClient(cfg.data.api_base_url, cfg.data.request_timeout_s,
                           cfg.data.max_retries) as cli:
            raw = cli.fetch_snapshot(args.currency)
    else:
        seed = cfg.data.snapshot_seed if args.seed is None else args.seed
        raw = build_offline_snapshot(seed, currency=args.currency)
    write_snapshot(raw, out)
    chain = normalize_raw(raw)
    print(f"wrote {out}: {raw.height} instruments, {chain['expiry'].n_unique()} expiries, "
          f"snapshot {chain['snapshot_ts'][0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

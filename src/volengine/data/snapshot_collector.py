"""Daily Deribit option-chain snapshot collector.

Builds the historical dataset that :func:`volengine.hedging.replay_historical`
replays: one raw chain per currency per day, fetched from Deribit's public
REST API (no key), stored as zstd Parquet in the same raw schema as the frozen
offline snapshot, and indexed by an append-only JSON-lines manifest.

Layout under ``out_dir`` (default ``data/snapshots``)::

    manifest.jsonl                                one line per attempt (written/skipped/failed)
    BTC/2026/12/deribit_btc_20261212T080512Z.parquet
    ETH/2026/12/deribit_eth_20261212T080514Z.parquet

Design choices
--------------
* **Raw, not cleaned.** The parquet is exactly what Deribit returned (coerced
  to :data:`RAW_SCHEMA`), so later changes to the cleaner or the bootstrap can
  be re-run on the history. A quality report from the current pipeline
  (quotes, expiries, clean OTM quotes, parity violations, implied rate) is
  recorded in the manifest so bad days are visible without reloading them.
* **One snapshot per UTC day by default.** A second run on the same day is a
  no-op (``--force`` overrides), so a scheduler that fires twice or a retried
  CI job cannot create duplicates.
* **Atomic writes.** Files are written to a temporary name and renamed, so a
  killed run never leaves a truncated parquet behind.
* **Fails loudly.** Network or API errors are retried with back-off, then
  recorded as ``failed`` in the manifest and reflected in a non-zero exit code
  (cron mail / CI alerts). Chains with fewer than ``min_instruments`` options
  are rejected as partial.
* **08:05 UTC by default**, five minutes after Deribit's daily expiry, so the
  expiring options are gone and every snapshot sits at the same time of day
  (consecutive snapshots are then exactly one day apart for the replay).

Usage::

    python -m volengine.data.collect_snapshots once                  # BTC, now, skip if done today
    python -m volengine.data.collect_snapshots once --currency BTC ETH \
        --out /content/drive/MyDrive/vse_snapshots
    python -m volengine.data.collect_snapshots daily --at 08:05      # long-running loop
    python -m volengine.data.collect_snapshots list                  # what has been collected
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl

from volengine.data.deribit_client import (
    RAW_SCHEMA,
    DeribitAPIError,
    DeribitClient,
    normalize_raw,
    read_snapshot,
)
from volengine.utils.config import REPO_ROOT, SurfaceConfig, load_surface_config

log = logging.getLogger(__name__)

DEFAULT_OUT_DIR = REPO_ROOT / "data" / "snapshots"
MANIFEST_NAME = "manifest.jsonl"
DEFAULT_AT_UTC = "08:05"

ClientFactory = Callable[[], DeribitClient]


# --------------------------------------------------------------------------- results


@dataclass
class CollectResult:
    """Outcome of one collection attempt for one currency."""

    currency: str
    status: str                      # "written" | "skipped" | "failed"
    run_ts: str                      # ISO time the attempt started (UTC)
    snapshot_ts: str | None = None   # exchange time of the chain (UTC)
    path: str | None = None          # relative to the manifest's directory
    sha256: str | None = None
    bytes: int | None = None
    attempts: int = 0
    error: str | None = None
    quality: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in ("written", "skipped")


# --------------------------------------------------------------------------- paths


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def snapshot_ts_of(raw: pl.DataFrame, fallback: datetime | None = None) -> datetime:
    """Exchange time of a raw chain: the latest ``creation_timestamp`` (ms, UTC)."""
    ts_ms = raw["creation_timestamp"].max() if "creation_timestamp" in raw.columns else None
    if ts_ms is None:
        if fallback is None:
            raise ValueError("raw chain has no creation_timestamp and no fallback time was given")
        return _utc(fallback)
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc)  # type: ignore[arg-type]


def snapshot_relpath(currency: str, ts: datetime) -> Path:
    ts = _utc(ts)
    name = f"deribit_{currency.lower()}_{ts:%Y%m%dT%H%M%S}Z.parquet"
    return Path(currency.upper()) / f"{ts:%Y}" / f"{ts:%m}" / name


def _write_atomic(raw: pl.DataFrame, path: Path) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        raw.write_parquet(tmp, compression="zstd", statistics=True)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest, path.stat().st_size


# --------------------------------------------------------------------------- manifest


def append_manifest(out_dir: Path, result: CollectResult) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / MANIFEST_NAME).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(result), default=str, sort_keys=True) + "\n")


def read_manifest(out_dir: str | Path) -> pl.DataFrame:
    """All recorded attempts (empty frame if nothing has been collected yet)."""
    path = Path(out_dir) / MANIFEST_NAME
    cols = {"currency": pl.Utf8, "status": pl.Utf8, "run_ts": pl.Utf8, "snapshot_ts": pl.Utf8,
            "path": pl.Utf8, "sha256": pl.Utf8, "bytes": pl.Int64, "attempts": pl.Int64,
            "error": pl.Utf8}
    if not path.is_file():
        return pl.DataFrame(schema={**cols, "n_instruments": pl.Int64, "n_clean": pl.Int64})
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        q = rec.pop("quality", {}) or {}
        rec["n_instruments"] = q.get("n_instruments")
        rec["n_clean"] = q.get("n_clean")
        rows.append(rec)
    return pl.DataFrame(rows, schema={**cols, "n_instruments": pl.Int64, "n_clean": pl.Int64})


def list_snapshots(out_dir: str | Path = DEFAULT_OUT_DIR,
                   currency: str | None = None) -> pl.DataFrame:
    """Written snapshots whose file still exists, oldest first."""
    out = Path(out_dir)
    m = read_manifest(out).filter(pl.col("status") == "written")
    if currency is not None:
        m = m.filter(pl.col("currency") == currency.upper())
    if m.height == 0:
        return m.with_columns(pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("ts"))
    m = m.with_columns(
        pl.col("snapshot_ts").str.to_datetime(time_zone="UTC", time_unit="us").alias("ts"),
    ).filter(pl.Series([(out / p).is_file() for p in m["path"].to_list()]))
    return m.unique(subset=["path"], keep="last").sort("ts")


def _collected_on(out_dir: Path, currency: str, day: date) -> bool:
    snaps = list_snapshots(out_dir, currency)
    return bool(snaps.height) and day in set(snaps["ts"].dt.date().to_list())


# --------------------------------------------------------------------------- quality


def quality_report(raw: pl.DataFrame, surface_cfg: SurfaceConfig | None = None) -> dict[str, Any]:
    """Cheap health check of a raw chain with the current cleaning pipeline.

    Never raises: a chain the cleaner cannot handle is still worth keeping,
    and the failure is recorded instead.
    """
    from volengine.data.chain_cleaner import clean_chain

    rep: dict[str, Any] = {
        "n_instruments": raw.height,
        "n_two_sided": int((raw["bid_price"].is_not_null() & raw["ask_price"].is_not_null()).sum()),
        "index_price": float(raw["index_price"][0]) if raw.height else None,
    }
    try:
        chain = normalize_raw(raw)
        rep["n_expiries"] = int(chain["expiry"].n_unique())
        cfg = surface_cfg or load_surface_config()
        cc = clean_chain(chain, cfg, bucket_expiries=False)
        rep["n_clean"] = int(cc.report["n_clean"])
        rep["n_clean_expiries"] = int(cc.report["n_expiries"])
        rep["parity_violations"] = int(cc.report["parity_violations"])
        rep["post_clean_violations"] = int(cc.report["post_clean_violations"])
        if cc.forwards.height:
            rep["median_implied_rate"] = float(cc.forwards["implied_rate"].median())  # type: ignore[arg-type]
            rep["median_basis"] = float(cc.forwards["basis_vs_index"].median())  # type: ignore[arg-type]
    except Exception as exc:
        rep["clean_error"] = f"{type(exc).__name__}: {exc}"
    return rep


# --------------------------------------------------------------------------- collection


def _default_factory(surface_cfg: SurfaceConfig) -> ClientFactory:
    d = surface_cfg.data
    return lambda: DeribitClient(d.api_base_url, d.request_timeout_s, d.max_retries)


def collect_once(currency: str = "BTC", out_dir: str | Path = DEFAULT_OUT_DIR, *,
                 force: bool = False, attempts: int = 3, retry_wait_s: float = 60.0,
                 min_instruments: int = 100, surface_cfg: SurfaceConfig | None = None,
                 client_factory: ClientFactory | None = None,
                 now: datetime | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> CollectResult:
    """Fetch, check and store one snapshot of ``currency``; record it in the manifest."""
    out = Path(out_dir)
    ccy = currency.upper()
    started = _utc(now or datetime.now(timezone.utc))
    res = CollectResult(currency=ccy, status="failed", run_ts=started.isoformat())
    cfg = surface_cfg or load_surface_config()

    if not force and _collected_on(out, ccy, started.date()):
        res.status = "skipped"
        res.error = f"already collected on {started.date()} (use --force to add another)"
        log.info("%s: %s", ccy, res.error)
        append_manifest(out, res)
        return res

    factory = client_factory or _default_factory(cfg)
    raw: pl.DataFrame | None = None
    for i in range(1, max(attempts, 1) + 1):
        res.attempts = i
        try:
            with factory() as cli:
                raw = cli.fetch_snapshot(ccy)
            if raw.height < min_instruments:
                raise DeribitAPIError(f"partial chain: {raw.height} instruments "
                                      f"(< {min_instruments})")
            break
        except DeribitAPIError as exc:
            raw = None
            res.error = str(exc)
            log.warning("%s: attempt %d/%d failed: %s", ccy, i, attempts, exc)
            permanent = "HTTP 4" in str(exc) and "HTTP 429" not in str(exc)
            if permanent or "proxy refused" in str(exc) or i == attempts:
                break
            sleep(retry_wait_s * 2 ** (i - 1))

    if raw is None:
        append_manifest(out, res)
        return res

    ts = snapshot_ts_of(raw, fallback=started)
    rel = snapshot_relpath(ccy, ts)
    res.sha256, res.bytes = _write_atomic(raw.select(list(RAW_SCHEMA)), out / rel)
    res.path = rel.as_posix()
    res.snapshot_ts = ts.isoformat()
    res.status = "written"
    res.error = None
    res.quality = quality_report(raw, cfg)
    append_manifest(out, res)
    q = res.quality
    log.info("%s: wrote %s (%d instruments, %s clean OTM quotes on %s expiries)", ccy, rel,
             raw.height, q.get("n_clean"), q.get("n_clean_expiries"))
    return res


# --------------------------------------------------------------------------- loading


def load_snapshot_sequence(out_dir: str | Path = DEFAULT_OUT_DIR, currency: str = "BTC",
                           start: date | None = None, end: date | None = None,
                           one_per_day: bool = True,
                           at_utc: str = DEFAULT_AT_UTC) -> list[pl.DataFrame]:
    """Collected raw chains in time order, ready for ``replay_historical``.

    With ``one_per_day`` the snapshot closest to ``at_utc`` is kept for each
    UTC day, so forced extra snapshots do not distort the rebalancing grid.
    """
    out = Path(out_dir)
    snaps = list_snapshots(out, currency)
    if snaps.height == 0:
        return []
    snaps = snaps.with_columns(pl.col("ts").dt.date().alias("day"))
    if start is not None:
        snaps = snaps.filter(pl.col("day") >= start)
    if end is not None:
        snaps = snaps.filter(pl.col("day") <= end)
    if one_per_day and snaps.height:
        hh, mm = _parse_hhmm(at_utc)
        target_min = hh * 60 + mm
        snaps = snaps.with_columns(
            ((pl.col("ts").dt.hour().cast(pl.Int32) * 60 + pl.col("ts").dt.minute().cast(pl.Int32)
              - target_min).abs()).alias("_dist"),
        ).sort(["day", "_dist", "ts"]).unique(subset=["day"], keep="first", maintain_order=True)
    return [read_snapshot(out / p) for p in snaps.sort("ts")["path"].to_list()]


# --------------------------------------------------------------------------- scheduling


def _parse_hhmm(s: str) -> tuple[int, int]:
    try:
        hh, mm = (int(x) for x in s.split(":"))
    except ValueError as exc:
        raise ValueError(f"time must be HH:MM (UTC), got {s!r}") from exc
    if not (0 <= hh < 24 and 0 <= mm < 60):
        raise ValueError(f"time must be HH:MM (UTC), got {s!r}")
    return hh, mm


def next_run_time(now: datetime, at_utc: str = DEFAULT_AT_UTC) -> datetime:
    """The next ``HH:MM`` UTC strictly after ``now``."""
    hh, mm = _parse_hhmm(at_utc)
    now = _utc(now)
    run = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return run if run > now else run + timedelta(days=1)


def run_daily(currencies: Sequence[str] = ("BTC",), out_dir: str | Path = DEFAULT_OUT_DIR, *,
              at_utc: str = DEFAULT_AT_UTC, run_now: bool = True, max_runs: int | None = None,
              now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
              sleep: Callable[[float], None] = time.sleep,
              **collect_kw: Any) -> list[CollectResult]:
    """Collect every day at ``at_utc`` until interrupted (or ``max_runs`` days).

    With ``run_now`` the first collection happens immediately (skipped if the
    day is already covered), which makes restarts after a reboot safe.
    """
    results: list[CollectResult] = []
    runs = 0
    first = True
    while max_runs is None or runs < max_runs:
        if not (first and run_now):
            target = next_run_time(now_fn(), at_utc)
            wait = (target - now_fn()).total_seconds()
            log.info("next collection at %s (in %.1f h)", target.isoformat(), wait / 3600)
            sleep(max(wait, 0.0))
        first = False
        for ccy in currencies:
            results.append(collect_once(ccy, out_dir, now=now_fn(), sleep=sleep, **collect_kw))
        runs += 1
    return results


# --------------------------------------------------------------------------- CLI


def _print_table(df: pl.DataFrame) -> None:
    with pl.Config(tbl_rows=200, tbl_cols=12, fmt_str_lengths=60):
        print(df)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``python -m volengine.data.collect_snapshots {once,daily,list}``."""
    p = argparse.ArgumentParser(
        description="Collect daily Deribit option-chain snapshots for historical replay.")
    sub = p.add_subparsers(dest="cmd")

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR,
                        help=f"snapshot store (default: {DEFAULT_OUT_DIR})")
        sp.add_argument("--currency", nargs="+", default=["BTC"], choices=["BTC", "ETH"])

    once = sub.add_parser("once", help="collect one snapshot per currency now")
    common(once)
    once.add_argument("--force", action="store_true", help="collect even if today is covered")
    once.add_argument("--attempts", type=int, default=3)
    once.add_argument("--retry-wait", type=float, default=60.0, help="seconds, doubled per retry")
    once.add_argument("--min-instruments", type=int, default=100)

    daily = sub.add_parser("daily", help="long-running loop: collect every day at --at")
    common(daily)
    daily.add_argument("--at", default=DEFAULT_AT_UTC, help="HH:MM UTC (default 08:05)")
    daily.add_argument("--no-run-now", action="store_true", help="wait for the first --at")
    daily.add_argument("--attempts", type=int, default=3)
    daily.add_argument("--retry-wait", type=float, default=60.0)
    daily.add_argument("--min-instruments", type=int, default=100)

    ls = sub.add_parser("list", help="show collected snapshots and recent failures")
    common(ls)

    args = p.parse_args(argv if argv is None or len(argv) else ["once"])
    if args.cmd is None:
        args = p.parse_args(["once", *(argv or [])])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.cmd == "list":
        snaps = list_snapshots(args.out)
        snaps = snaps.filter(pl.col("currency").is_in(args.currency))
        print(f"{snaps.height} snapshots in {args.out}")
        if snaps.height:
            _print_table(snaps.select("currency", "snapshot_ts", "n_instruments", "n_clean",
                                      "bytes", "path"))
        fails = read_manifest(args.out).filter(pl.col("status") == "failed").tail(10)
        if fails.height:
            print("recent failures:")
            _print_table(fails.select("currency", "run_ts", "attempts", "error"))
        return 0

    kw = {"attempts": args.attempts, "retry_wait_s": args.retry_wait,
          "min_instruments": args.min_instruments}
    if args.cmd == "once":
        results = [collect_once(c, args.out, force=args.force, **kw) for c in args.currency]
    else:
        results = run_daily(args.currency, args.out, at_utc=args.at, run_now=not args.no_run_now,
                            **kw)
    for r in results:
        q = r.quality
        detail = (f"{r.path} ({q.get('n_instruments')} instruments, {q.get('n_clean')} clean)"
                  if r.status == "written" else (r.error or ""))
        print(f"{r.currency}: {r.status} {detail}")
    return 0 if all(r.ok for r in results) else 1

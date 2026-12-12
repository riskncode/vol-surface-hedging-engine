"""Daily snapshot collector, run fully offline against a mocked Deribit API.

The mock serves chains produced by the offline builder in Deribit's JSON shape,
so the real client, parser, writer, manifest and loader code paths all run.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import pytest

from volengine.data import (
    build_offline_snapshot,
    collect_once,
    list_snapshots,
    load_snapshot_sequence,
    next_run_time,
    read_manifest,
    run_daily,
)
from volengine.data.deribit_client import DeribitClient
from volengine.data.snapshot_collector import main
from volengine.hedging import replay_historical, synthetic_snapshot_sequence
from volengine.utils.config import HedgingConfig, SurfaceConfig

NOW = datetime(2026, 12, 12, 8, 5, 30, tzinfo=timezone.utc)


def deribit_handler(chains: list[pl.DataFrame], calls: list[str] | None = None,
                    status: int = 200) -> Callable[[httpx.Request], httpx.Response]:
    """Serve ``chains`` one per book-summary call (the last one repeats)."""
    state = {"i": 0}

    def handle(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        if calls is not None:
            calls.append(method)
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "nope"}})
        raw = chains[min(state["i"], len(chains) - 1)]
        if method == "get_book_summary_by_currency":
            state["i"] += 1
            return httpx.Response(200, json={"result": raw.drop("index_price").to_dicts()})
        if method == "get_index_price":
            index = float(raw["index_price"][0])
            return httpx.Response(200, json={"result": {"index_price": index}})
        return httpx.Response(404)

    return handle


def factory(handler: Callable[[httpx.Request], httpx.Response]) -> Callable[[], DeribitClient]:
    return lambda: DeribitClient(transport=httpx.MockTransport(handler), max_retries=0,
                                 backoff_s=0.0)


@pytest.fixture(scope="module")
def chain() -> pl.DataFrame:
    return build_offline_snapshot(seed=3, inject_bad_quotes=False)


def test_collect_writes_parquet_and_manifest(tmp_path: Path, chain: pl.DataFrame,
                                             surface_cfg: SurfaceConfig) -> None:
    res = collect_once("BTC", tmp_path, client_factory=factory(deribit_handler([chain])),
                       surface_cfg=surface_cfg, now=NOW)
    assert res.status == "written" and res.ok and res.attempts == 1
    path = tmp_path / res.path
    assert path.is_file() and path.suffix == ".parquet"
    assert res.path.startswith("BTC/2026/01/deribit_btc_20260115T0800")   # exchange time
    back = pl.read_parquet(path)
    assert back.height == chain.height
    np.testing.assert_allclose(back["bid_price"].fill_null(-1).to_numpy(),
                               chain["bid_price"].fill_null(-1).to_numpy())
    assert not list(tmp_path.rglob("*.tmp"))
    q = res.quality
    assert q["n_instruments"] == chain.height and q["n_clean"] > 100
    assert q["post_clean_violations"] == 0 and 0.03 < q["median_implied_rate"] < 0.05
    m = read_manifest(tmp_path)
    assert m.height == 1 and m["status"][0] == "written" and m["sha256"][0] == res.sha256


def test_second_run_same_day_is_skipped_unless_forced(tmp_path: Path, chain: pl.DataFrame,
                                                      surface_cfg: SurfaceConfig) -> None:
    calls: list[str] = []
    f = factory(deribit_handler([chain], calls))
    day = datetime(2026, 1, 15, 9, 0, tzinfo=timezone.utc)   # same UTC day as the chain
    assert collect_once("BTC", tmp_path, client_factory=f, surface_cfg=surface_cfg,
                        now=day).status == "written"
    n_calls = len(calls)
    again = collect_once("BTC", tmp_path, client_factory=f, surface_cfg=surface_cfg, now=day)
    assert again.status == "skipped" and again.ok and len(calls) == n_calls   # no API traffic
    later = chain.with_columns(pl.col("creation_timestamp") + 3_600_000)
    forced = collect_once("BTC", tmp_path, client_factory=factory(deribit_handler([later])),
                          surface_cfg=surface_cfg, now=day, force=True)
    assert forced.status == "written"
    assert list_snapshots(tmp_path, "BTC").height == 2
    assert read_manifest(tmp_path)["status"].to_list() == ["written", "skipped", "written"]


def test_transient_errors_are_retried_then_recorded(tmp_path: Path,
                                                    surface_cfg: SurfaceConfig) -> None:
    calls: list[str] = []
    waits: list[float] = []
    res = collect_once("BTC", tmp_path, client_factory=factory(deribit_handler([], calls, 503)),
                       surface_cfg=surface_cfg, now=NOW, attempts=3, retry_wait_s=10.0,
                       sleep=waits.append)
    assert res.status == "failed" and not res.ok and res.attempts == 3
    assert "503" in (res.error or "")
    assert waits == [10.0, 20.0]
    assert not list(tmp_path.rglob("*.parquet"))
    assert read_manifest(tmp_path)["status"].to_list() == ["failed"]


def test_client_errors_fail_fast(tmp_path: Path, surface_cfg: SurfaceConfig) -> None:
    waits: list[float] = []
    res = collect_once("BTC", tmp_path, client_factory=factory(deribit_handler([], None, 403)),
                       surface_cfg=surface_cfg, now=NOW, attempts=5, sleep=waits.append)
    assert res.status == "failed" and res.attempts == 1 and waits == []


def test_partial_chain_is_rejected(tmp_path: Path, chain: pl.DataFrame,
                                   surface_cfg: SurfaceConfig) -> None:
    res = collect_once("BTC", tmp_path, client_factory=factory(deribit_handler([chain.head(20)])),
                       surface_cfg=surface_cfg, now=NOW, attempts=2, sleep=lambda s: None)
    assert res.status == "failed" and "partial chain" in (res.error or "")


def test_next_run_time() -> None:
    assert next_run_time(datetime(2026, 12, 12, 7, 0, tzinfo=timezone.utc)) == \
        datetime(2026, 12, 12, 8, 5, tzinfo=timezone.utc)
    assert next_run_time(datetime(2026, 12, 12, 8, 5, tzinfo=timezone.utc)) == \
        datetime(2026, 12, 13, 8, 5, tzinfo=timezone.utc)
    assert next_run_time(datetime(2026, 12, 31, 23, 0, tzinfo=timezone.utc), "00:30") == \
        datetime(2027, 1, 1, 0, 30, tzinfo=timezone.utc)
    with pytest.raises(ValueError):
        next_run_time(NOW, "25:00")


def _daily_chains(n: int) -> list[pl.DataFrame]:
    """Synthetic consecutive-day chains, stamped as if collected at 08:05 UTC."""
    out = []
    for i, c in enumerate(synthetic_snapshot_sequence(n_snapshots=n, dt_days=1.0, seed=7)):
        ts = datetime(2026, 1, 15, 8, 5, tzinfo=timezone.utc) + timedelta(days=i)
        out.append(c.with_columns(pl.lit(int(ts.timestamp() * 1000)).alias("creation_timestamp")))
    return out


def test_daily_loop_and_replay_on_collected_history(tmp_path: Path, surface_cfg: SurfaceConfig,
                                                    hedging_cfg: HedgingConfig) -> None:
    chains = _daily_chains(4)
    clock = {"t": datetime(2026, 1, 15, 8, 5, 1, tzinfo=timezone.utc)}

    def sleep(seconds: float) -> None:
        clock["t"] += timedelta(seconds=seconds)

    results = run_daily(["BTC"], tmp_path, at_utc="08:05", max_runs=4,
                        now_fn=lambda: clock["t"], sleep=sleep,
                        client_factory=factory(deribit_handler(chains)), surface_cfg=surface_cfg)
    assert [r.status for r in results] == ["written"] * 4
    assert clock["t"].date() == date(2026, 1, 18)

    # An extra forced snapshot at noon must not enter the one-per-day sequence.
    noon = chains[1].with_columns(pl.col("creation_timestamp") + 4 * 3_600_000)
    collect_once("BTC", tmp_path, client_factory=factory(deribit_handler([noon])),
                 surface_cfg=surface_cfg, force=True, now=clock["t"])
    assert list_snapshots(tmp_path, "BTC").height == 5
    seq = load_snapshot_sequence(tmp_path, "BTC")
    assert len(seq) == 4
    ts = [int(c["creation_timestamp"].max()) for c in seq]
    assert np.all(np.diff(ts) == 86_400_000)
    assert len(load_snapshot_sequence(tmp_path, "BTC", start=date(2026, 1, 16),
                                      end=date(2026, 1, 17))) == 2

    res = replay_historical(seq, hedging_cfg, surface_cfg,
                            strategies=["unhedged", "bs_delta", "heston_delta_vega"])
    assert res.market.n_steps == 3
    assert res.table["mean_pnl"].is_finite().all()


def test_cli_exit_codes_and_list(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "manifest.jsonl").write_text(json.dumps({
        "currency": "BTC", "status": "failed", "run_ts": NOW.isoformat(), "snapshot_ts": None,
        "path": None, "sha256": None, "bytes": None, "attempts": 3, "error": "HTTP 503",
        "quality": {}}) + "\n")
    assert main(["list", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "0 snapshots" in out and "HTTP 503" in out

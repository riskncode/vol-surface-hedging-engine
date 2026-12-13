# vol-surface-hedging-engine

**Volatility-surface calibration and delta / delta-vega hedging research engine for Deribit BTC options.**
C++20 kernels (implied vol, Heston COS, SABR, Andersen QE) exposed to Python through pybind11 and
scikit-build-core; Python orchestration for data, calibration, hedging and reporting. Everything
builds, tests and runs offline in Google Colab from one notebook.

> **Research memo.** Every number below is produced by `benchmarks/` on the frozen 2026-01-15
> Deribit BTC snapshot (offline, deterministic) and can be regenerated in about a minute with the
> [Colab run-sheet](#colab-run-sheet). Tables live in `docs/results/`, figures in `docs/figures/`.

## Summary

1. **Surface.** From 900 raw quotes the pipeline keeps 180 clean OTM quotes on 8 expiries,
   recovers the forward curve to about 1 bp and the USD discount rate to about 5 bp *from put-call
   parity alone*, and removes every planted bad quote, leaving zero parity, monotonicity or
   convexity violations.
2. **Calibration.** SABR (Hagan + Obloj, one slice per expiry) generalises to held-out strikes and a
   held-out expiry within **about 13 bp** of implied vol, inside the 50-300 bp quoted spreads. A
   single 5-parameter Heston fit costs **100-150 ms** and generalises within 35-80 bp; its fitted
   Feller ratio of 0.35 says BTC's short-dated smiles need very high vol-of-vol. Both fitted surfaces
   pass the calendar and Gatheral butterfly gates before any Dupire extraction.
3. **Hedging.** Under the Heston dynamics fitted to the snapshot, delta-only hedges (Black-Scholes or
   SABR Bartlett) cut a short option book's P&L standard deviation from 161k to 89k USD.
   **Adding a vega leg with the right model cuts it to 3.8k and the 99% Expected Shortfall from
   282k to 17k USD**, net of option spreads up to 15 bp.
4. **Model risk has a price.** The same delta-vega hedger run with wrong Heston parameters stalls at
   an error floor of about **8k USD** however often it rebalances, while the correct hedger keeps
   improving like sqrt(dt). The gap is a dollar measure of what calibration quality is worth.
5. **Engineering.** On one thread the C++ kernels are 6-16x faster than the Python references for
   implied vol, SABR, Heston COS and calibration, and 2x faster than the already-vectorised NumPy
   QE Monte Carlo (about 6x on 4 threads). Implied vol for 10k options takes 1.5 ms on 4 threads,
   a full 8-expiry Heston calibration 100-150 ms, and the kernels agree with the references to
   1e-12. 134 tests enforce five verification gates.

## Evidence pack

### 1. Out-of-sample calibration

20% of strikes per expiry and the whole 99-day expiry are held out (54 of 180 quotes); "wing" means
beyond one standard deviation of moneyness.

| Model | In-sample RMSE (bp) | OOS strikes RMSE (bp) | OOS expiry RMSE (bp) | Max wing error (bp) | Arbitrage violations (%) | Wall time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Black-Scholes (flat) | 323.3 | 235.9 | 311.4 | 1156.3 | 0.00 | 9.6 |
| SABR (Hagan + Obloj) | 10.7 | 12.6 | 12.9 | 30.5 | 0.00 | 40.0 |
| Heston (COS) | 69.9 | 76.5 | 33.7 | 95.4 | 0.27 | 132.9 |

Arbitrage violations are counted on the full 121 x 40 (k, T) gate mesh, k in [-1, 1]. Heston (COS): all 13 flagged mesh points lie at T <= 8 days and |k| >= 0.75, where the model's OTM price is at most 3e-13 x F, below the pricer's accuracy, so g(k) there is numerical noise rather than a tradable butterfly.

Leave-one-expiry-out cross-validation (notebook 02) is more mixed: when an expiry sits in a wide
gap (the 71-day fold leaves 22 to 99 days to bridge), interpolating SABR slices misses by about 46 bp
while Heston's single dynamics land within about 18 bp.

### 2. Hedging ablation (net of transaction costs)

5,000 Andersen-QE paths x 60 rebalances over 30 days under the Heston model fitted to the snapshot (kappa 4.04, theta 0.314, sigma_v 2.68, rho -0.22, v0 0.355; Feller ratio 0.35). The desk is short 10 BTC each of a 60-day 90% put, ATM call and 110% call; the vega leg is a 90-day ATM call. P&L in USD.

| Strategy | P&L std (5 bp) | ES 99% (0 / 5 / 15 bp) | Mean P&L (0 / 5 / 15 bp) | Spot turnover (BTC) | Option turnover | Fees + spread paid (5 bp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unhedged | 161,098 | 889,718 / 889,718 / 889,718 | -1,051 / -1,051 / -1,051 | 0.0 | 0.0 | 0 |
| BS delta | 89,163 | 282,316 / 282,316 / 282,316 | -2,554 / -2,554 / -2,554 | 50.9 | 0.0 | 2,646 |
| SABR Bartlett delta | 88,448 | 286,994 / 286,994 / 286,994 | -2,611 / -2,611 / -2,611 | 53.9 | 0.0 | 2,808 |
| Heston delta-vega | 3,775 | 15,956 / 16,997 / 19,174 | -2,275 / -3,221 / -5,112 | 20.7 | 39.9 | 3,200 |
| Heston delta-vega, misspecified | 8,642 | 31,657 / 32,575 / 34,427 | -2,370 / -3,278 / -5,092 | 24.4 | 38.4 | 3,303 |

Costs: spot 0.5 bp half-spread + 5 bp taker fee; options pay half the quoted spread (0 / 5 / 15 bp
of underlying notional) plus a 3 bp fee capped at 12.5% of premium, Deribit's rule. Only the
delta-vega hedgers trade options, so only their rows move with the option spread. Full per-regime
tables, attribution means and turnover are in
[`docs/results/evidence_pack.md`](docs/results/evidence_pack.md).

| Rebalances in 30 days | BS delta std | Heston DV std | Misspecified Heston DV std |
| ---: | ---: | ---: | ---: |
| 15 | 92,074 | 7,351 | 10,929 |
| 30 | 88,969 | 4,959 | 9,063 |
| 60 | 88,943 | 3,659 | 8,402 |
| 120 | 89,406 | 2,577 | 8,141 |

### 3. Python vs. C++20

![Python vs C++ speedup](docs/figures/speedup_python_vs_cpp.png)

| Workload | Python (ms) | C++ 1 thread (ms) | C++ 4 threads (ms) | Speedup (1 thread) |
| --- | ---: | ---: | --- | ---: |
| Implied vol, 10k options | 54.98 | 3.55 | 1.50 | 15 |
| Heston COS, 10k options / 8 expiries | 67.13 | 6.74 | - | 10 |
| Heston COS, 10k options / 10k expiries | 4371.76 | 277.43 | - | 16 |
| SABR vol (Hagan + Obloj), 10k strikes | 2.08 | 0.34 | - | 6 |
| QE Monte Carlo, 50k paths x 60 steps | 289.32 | 188.67 | 51.83 | 2 |
| Heston calibration, 8 expiries (180 quotes) | 1432.15 | 97.14 | - | 15 |

Machine: x86_64, 4 logical cores, Python 3.13.18.

### 4. Diagnostic figures

**(a) SABR surface with market bid/ask IV bands**, quoted region only.

![IV surface](docs/figures/fig_a_iv_surface.png)

**(b) Gatheral g(k) butterfly density factor and Dupire local vol.** g stays above 0.11 everywhere
on the mesh, so the local-vol extraction is allowed.

![g(k) and local vol](docs/figures/fig_b_density_localvol.png)

**(c) Hedged P&L distributions**: BS delta vs. Heston delta-vega (left, log counts), and the
delta-vega hedger with the correct vs. the misspecified model (right).

![P&L histograms](docs/figures/fig_c_pnl_histograms.png)

**(d) Hedging error vs. rebalance frequency.**

![rebalance convergence](docs/figures/fig_d_rebalance_convergence.png)

### Limitations and open items

* **Data.** The snapshot is a synthetic, statically arbitrage-free SSVI chain with Deribit
  conventions (tick rounding, IV-based spreads, planted bad quotes), not a recording. Ground truth
  is known, which is what makes the bootstrap and calibration checks exact. `load_chain(source="live")`
  pulls real chains from Deribit's public API when reachable, and the
  [daily collector](#collecting-real-deribit-history) builds the real history the replay needs.
* **Hedging is simulated in the model's own world.** The ablation measures discretisation, cost and
  model-parameter risk under Heston dynamics; it does not capture jumps or regime changes. The
  misspecified-hedger rows and the replay are the first steps beyond that.
* **Engine speed target missed.** The spec's 1.5 s for 5,000 paths x 60 steps is met by the delta
  policies but not by the whole Heston pipeline: each Heston hedger takes 1.2-2.3 s and building
  the simulated option prices another 1.7-2.0 s on 4 cores. Most of that is roughly 5,000
  single-threaded COS grid evaluations, which batching or threading should bring under target.
* **One parity exception.** The fourth Heston cumulant (used only to size the COS truncation range)
  is a fourth finite difference and agrees between C++ and Python to 1e-8, not 1e-12; the prices
  it feeds agree to 1e-12. See `tests/test_cpp_parity.py`.

## Colab run-sheet

Upload the repository zip (for example the one `colab_setup.py --stages export` produces) to
`MyDrive/`, then run these three cells. Cell 1 takes 2-4 minutes on a standard 2-vCPU runtime,
cells 2 and 3 about a minute each. To start from git instead, replace the `unzip` line with
`!git clone --depth 1 <repo-url> /content/vol-surface-hedging-engine`.

**Cell 1: get the repo, install, compile the C++20 extension, self-check**

```python
from google.colab import drive
drive.mount("/content/drive")
!unzip -q -o /content/drive/MyDrive/vol-surface-hedging-engine.zip -d /content
%cd /content/vol-surface-hedging-engine
!python colab_setup.py --stages install build verify
```

**Cell 2: tests (5 verification gates), lint, type checks**

```python
!python -m pytest -q
!python -m ruff check .
!python -m mypy
```

**Cell 3: regenerate every table and figure, then export**

```python
!MPLBACKEND=Agg python benchmarks/bench_python_vs_cpp.py
!MPLBACKEND=Agg python benchmarks/bench_hedging_ablation.py
!python colab_setup.py --stages export --drive
```

Or open `notebooks/00_colab_build_and_verify.ipynb` and choose Runtime -> Run all. Notebooks
`01_surface_diagnostics`, `02_sabr_vs_heston_fit` and `03_delta_vega_hedging_study` each start
with a Colab-aware cell that finds the repo, compiles the extension if needed and renders inline.

## Repository layout

```text
cpp/                      C++20 kernels + pybind11 bindings (scikit-build-core target)
src/volengine/data        Deribit client, daily snapshot collector, offline builder, cleaner, parity bootstrap
src/volengine/pricing     Black-76, implied vol, SABR, Heston COS, Dupire (Python references + C++ dispatch)
src/volengine/calibration Static-arbitrage gates, SABR slices, global Heston
src/volengine/hedging     Cost models, strategies, simulator (synthetic + replay), P&L attribution
src/volengine/utils       Pydantic config schemas, numerics helpers
configs/                  Surface and hedging-experiment YAML
tests/                    134 tests, 5 verification gates
benchmarks/               Latency benchmark and evidence-pack generator
notebooks/                00 build & verify, 01 surface, 02 SABR vs Heston, 03 hedging study
docs/figures, docs/results Generated figures and tables
colab_setup.py            One-command install / build / verify / test / lint / bench / export
scripts/                  publish_to_github.sh (init, commit, create repo, push)
.github/                  CI, daily snapshot workflow, issue/PR templates, Dependabot
```

Publishing: see [docs/GITHUB_SETUP.md](docs/GITHUB_SETUP.md). Licensed under the [MIT licence](LICENSE); see also [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md) and [CITATION.cff](CITATION.cff).

## Build

```bash
pip install scikit-build-core pybind11 cmake ninja numpy scipy polars pyarrow httpx pydantic pyyaml matplotlib
pip install -e . --no-build-isolation
python colab_setup.py --target . --stages verify   # kernel self-checks
```

In Google Colab, upload or clone the repo to `/content/vol-surface-hedging-engine`
and run `!python /content/vol-surface-hedging-engine/colab_setup.py`, which
installs dependencies, compiles the extension (2 parallel jobs), runs the
self-checks, tests, lint and benchmarks, and exports a zip.

Set `VOLENGINE_NATIVE=OFF` to build a portable binary without `-march=native`.

## C++ kernels (`volengine._volengine_cpp`)

| Kernel | Header | Method |
| --- | --- | --- |
| Implied volatility | `cpp/include/iv_solver.hpp` | Black-76 in forward coordinates, Corrado-Miller / inflection-point start, bracketed Newton, Brent fallback |
| Heston pricing | `cpp/include/heston_cos.hpp` | Albrecher "Little Heston Trap" characteristic function, Fang-Oosterlee COS (N = 128, L = 10), put coefficients + parity |
| SABR | `cpp/include/sabr_hagan.hpp` | Hagan (2002) and Obloj (2008) leading term, explicit ATM Taylor branch, exact partials via forward-mode AD |
| Heston Monte Carlo | `cpp/include/qe_simulator.hpp` | Andersen (2008) QE scheme with martingale correction, antithetic pairs, multi-threaded, thread-count-invariant RNG |

## Data layer (`volengine.data`)

| Module | Role |
| --- | --- |
| `deribit_client.py` | Public REST fetcher (`get_book_summary_by_currency`, `get_index_price`) with retries on 429/5xx and fail-fast on 4xx/proxy refusals; parser to a canonical chain (USD premia, ACT/365F year fractions); deterministic offline chain builder |
| `forward_bootstrap.py` | WLS put-call parity fit per expiry (slope -D, intercept DF) with robust outlier rejection, then term-structure smoothing of D(0,T) and forward refit |
| `chain_cleaner.py` | Liquidity filters (no bid, crossed, spread > 15%, OI, < 2 days), parity gate, OTM selection, and a greedy static-arbitrage gate (bounds, strict monotonicity, slope >= -D, convexity) |

The frozen snapshot `data/sample/deribit_btc_2026_snapshot.parquet` (900 BTC
options, 11 expiries, 2026-01-15 08:00 UTC) is generated by
`python -m volengine.data.generate_snapshot`. Its true surface is an
arbitrage-free SSVI surface (nested by neither SABR nor Heston), with a 6.5%
futures basis and a 4% USD discount rate embedded for the bootstrap to
recover, Deribit tick rounding, IV-based bid/ask spreads and five planted bad
quotes (two crossed books, three stale marks). `load_chain(source="live")`
uses Deribit when reachable and falls back to the snapshot otherwise.

## Collecting real Deribit history

`volengine.data.collect_snapshots` stores one raw Deribit chain per currency per day (public API,
no key) so `replay_historical` and notebook 03 can run on real data instead of the offline
stand-in.

```bash
python -m volengine.data.collect_snapshots once                       # today's BTC chain -> data/snapshots/
python -m volengine.data.collect_snapshots once --currency BTC ETH --out /content/drive/MyDrive/vse_snapshots
python -m volengine.data.collect_snapshots daily --at 08:05           # always-on machine: loop forever
python -m volengine.data.collect_snapshots list                       # what has been collected, recent failures
```

* **Storage.** `<out>/<CCY>/<YYYY>/<MM>/deribit_<ccy>_<timestamp>Z.parquet` in the same raw schema as
  the frozen snapshot (raw, so a better cleaner can be re-run on the history later), plus an
  append-only `manifest.jsonl` with one line per attempt: status, SHA-256, and a quality report
  from the current pipeline (instruments, two-sided quotes, clean OTM quotes, parity violations,
  implied rate and basis).
* **Safe to over-schedule.** One snapshot per UTC day: a second run the same day is a no-op
  (`--force` overrides). Writes are atomic; partial chains (< 100 options) are rejected.
* **Fails loudly.** Timeouts, 429 and 5xx are retried with back-off, 4xx and proxy refusals fail
  fast; failures are logged in the manifest and the exit code is 1, so cron mail or CI alerts fire.
* **Replay.** `load_snapshot_sequence(out_dir, "BTC", start, end)` returns one chain per day (the one
  closest to 08:05 UTC), ready for `replay_historical(chains, cfg)`. Notebook 03 uses collected
  snapshots automatically once at least three days exist (`VSE_SNAPSHOT_DIR` points it elsewhere).

**Scheduling options** (08:05 UTC = 13:35 IST, five minutes after Deribit's daily expiry):

| Where | How |
| --- | --- |
| GitHub Actions (recommended, hands-free) | `.github/workflows/collect_snapshots.yml` runs daily, commits the parquet files to an orphan `data-snapshots` branch (main stays small) and uploads them as an artifact. A second slot at 14:35 UTC retries if GitHub drops the morning run (a currency already collected that day is skipped). Enable Actions on the repo; trigger it once by hand from the Actions tab to create the branch. GitHub pauses scheduled workflows after 60 days without repo activity. |
| Laptop / server (cron) | `5 8 * * * cd /path/to/vol-surface-hedging-engine && .venv/bin/python -m volengine.data.collect_snapshots once >> data/snapshots/cron.log 2>&1` (the cron time is in the machine's time zone; on an IST machine use `35 13 * * *`). On Windows, Task Scheduler with the same command. |
| Always-on machine | `python -m volengine.data.collect_snapshots daily` (restarts are safe: an already-covered day is skipped). |
| Colab | Colab cannot schedule itself; run `once --out /content/drive/MyDrive/vse_snapshots` whenever you open a session, or use one of the options above and copy the store to Drive. |

## Pricing and calibration

Every model function takes `backend="auto" | "cpp" | "python"`; the Python
references implement the same algorithms as the C++ kernels (agreement ~1e-15).

| Module | Contents |
| --- | --- |
| `pricing/black76.py` | Price, delta, gamma, vega, vanna, volga, theta in forward coordinates |
| `pricing/implied_vol.py` | Line-by-line Python port of the C++ solver; `invert_quotes` adds bid/mid/ask IVs, `dsigma` and market vega |
| `pricing/sabr.py` | Hagan / Obloj vol, exact partials (complex-step in Python, dual numbers in C++), Bartlett delta |
| `pricing/heston.py` | Little-Trap characteristic function, COS pricer, finite-difference delta / gamma / vega / vanna |
| `pricing/dupire.py` | Gatheral g(k), surface derivatives, Dupire local variance, slice-interpolated total-variance surface |
| `calibration/arbitrage.py` | Calendar (dw/dT >= 0) and butterfly (g >= 0) gates; Dupire extraction blocked on failure |
| `calibration/sabr_calibrator.py` | Per-expiry TRF fit with inverse-spread weights and exact Jacobian, 3-point multi-start |
| `calibration/heston_calibrator.py` | Vega-normalised global objective; Sobol (32 + data-driven start) or differential evolution, then Levenberg-Marquardt in logit coordinates or L-BFGS-B |

## Hedging engine (`volengine.hedging`)

The synthetic environment simulates Heston paths with Andersen QE under the
Heston model **fitted to the snapshot** (`simulation.dgp_source: fitted`), so
the hedging study runs on the same dynamics the calibration recovered. A short
option book is hedged with spot (delta) or spot plus a longer-dated option
(delta-vega), self-financing, with costs in bps of underlying notional and the
Deribit option fee cap of 12.5% of premium.

| Module | Contents |
| --- | --- |
| `hedging/cost_models.py` | Spot and option half-spread + fee, fee cap, cost split into spread and fees |
| `hedging/strategies.py` | Unhedged, BS delta, SABR Bartlett delta, Heston delta-vega (bicubic-Hermite COS grids, implied sqrt(v) backed out of the hedge option), a **misspecified Heston** hedger, and a recalibrating hedger for replay |
| `hedging/pnl_attribution.py` | Second-order Greek explain (delta, gamma, theta, vega, vanna, volga, carry, costs) with tracked residual; VaR / ES99 (Acerbi-Tasche) |
| `hedging/simulator.py` | Path generation, clock or band rebalancing, `run_synthetic_experiment`, `bs_hedge_error_gbm`, snapshot-sequence replay |

Checks run by `colab_setup.py --stages verify`: GBM hedging error scales as
O(sqrt(dt)); attribution terms sum to P&L to 1e-10 USD; Heston delta-vega
beats BS delta under the fitted DGP.

## Verification gates (`tests/`)

`python -m pytest -q` runs 134 tests in about 10 s (offline, deterministic).

| Gate | Assertion | Where |
| --- | --- | --- |
| 1. C++ parity | Python reference vs. C++ kernel max abs error < 1e-12 (Black-76, IV solver, Heston CF and COS prices, SABR vols and exact partials, Bartlett delta); QE agrees in distribution, is seed-deterministic and thread-count invariant | `test_cpp_parity.py` |
| 2. Black-Scholes limit | Heston COS = Black-76 within 1e-7 as sigma_v -> 1e-5 with v0 = theta (4 maturities x 2 vols, both backends) | `test_heston_limits.py` |
| 3. Martingale | QE discounted forward E[S_T e^{-(r-q)T}] within 2 MC standard errors of S0 (Feller ratio 0.35, both backends) | `test_hedging_engine.py` |
| 4. Continuous zero-cost limit | GBM BS delta-hedge error has log-log slope -0.5 +/- 0.1 in the step count | `test_hedging_engine.py` |
| 5. Out-of-sample smile | 20% of strikes per expiry + one intermediate expiry held out; SABR < 40 bp (strikes) / 80 bp (expiry), Heston < 150 bp | `test_arbitrage_bounds.py` |

Further invariants: forward/discount recovery against the embedded truth and
exact recovery from noiseless quotes, planted crossed/stale quotes removed,
round-trip IV < 1e-10 on 10k options including deep wings and 1-day expiries,
Little-Heston-Trap continuity, COS convergence and static bounds, calendar and
butterfly gates with planted violations, per-path P&L conservation, fee cap,
cost monotonicity, Acerbi-Tasche ES, band rebalancing and historical replay.

## Benchmarks (`benchmarks/`)

```bash
python benchmarks/bench_python_vs_cpp.py      # ~20 s: latency table + docs/figures/speedup_python_vs_cpp.png
python benchmarks/bench_hedging_ablation.py   # ~30 s: OOS calibration, hedging ablation, replay, figures (a)-(d)
```

Both write Markdown and JSON to `docs/results/` and PNGs to `docs/figures/`
(`--quick` for a smoke run). `docs/results/evidence_pack.md` holds the
generated calibration, ablation, timing, rebalance-sweep and replay tables.

## Configs

* `configs/deribit_btc_surface.yaml` - liquidity filters, expiry buckets, solver and optimiser bounds.
* `configs/hedging_experiment.yaml` - QE data-generating process, option book, rebalancing rule, fee regimes.

Both are validated by the Pydantic schemas in `src/volengine/utils/config.py`.

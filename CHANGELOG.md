# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-12

First public version.

### Added
- **C++20 kernels** (`cpp/`, pybind11 + scikit-build-core): safeguarded Newton-Brent Black-76
  implied vol, Heston COS pricer with the Albrecher "Little Heston Trap", Hagan / Obloj SABR with
  exact partials, Andersen QE Monte Carlo with martingale correction; GIL released, multi-threaded.
- **Data layer**: Deribit public REST client with an offline fallback, deterministic arbitrage-free
  offline snapshot (`data/sample/`), liquidity filters, put-call-parity forward / discount bootstrap,
  OTM selection and a static-arbitrage cleaning gate.
- **Daily snapshot collector** (`python -m volengine.data.collect_snapshots`) with a manifest,
  quality reports, one-per-day de-duplication, a replay loader and a scheduled GitHub Actions
  workflow that stores snapshots on the `data-snapshots` branch.
- **Pricing and calibration**: Python references of every kernel, SABR slice calibration (TRF,
  exact Jacobian), two-stage Heston calibration, calendar and Gatheral butterfly gates, Dupire
  local volatility.
- **Hedging engine**: cost models with Deribit's option-fee cap, unhedged / BS delta / SABR Bartlett
  / Heston delta-vega (correct and misspecified) policies, clock and band rebalancing,
  self-financing accounting, second-order Greek P&L attribution, VaR / ES, historical replay.
- **Verification**: 134 tests covering five gates (C++ parity, Black-Scholes limit, QE martingale,
  continuous zero-cost limit, out-of-sample smile).
- **Benchmarks and evidence pack**: Python vs. C++ latency, out-of-sample calibration, hedging
  ablation, figures in `docs/figures/`.
- **Notebooks** 00-03 and `colab_setup.py` for one-click Colab build, test, benchmark and export.

### Known limitations
- The full Heston hedging pipeline for 5,000 paths x 60 steps takes about 3-4 s on 4 cores, above
  the 1.5 s target (see README, "Limitations and open items").

// Black-76 pricing and safeguarded Newton-Brent implied-volatility inversion.
//
// All quantities are in forward coordinates: forward F(0,T), strike K, year
// fraction T and discount factor D(0,T). Internally prices are normalised by
// D*F so that every tolerance is scale-free (BTC options quote in the
// thousands of USD while ETH options quote in the tens).
#pragma once

#include <cstddef>

namespace volengine {

// Standard normal pdf and cdf (cdf via erfc for full relative accuracy in the
// lower tail).
double norm_pdf(double x) noexcept;
double norm_cdf(double x) noexcept;

// Black-76 undiscounted-forward price: D * (F N(d1) - K N(d2)) for calls and
// D * (K N(-d2) - F N(-d1)) for puts. sigma <= 0 or T <= 0 returns the
// discounted intrinsic value.
double black76_price(double F, double K, double T, double D, double sigma,
                     bool is_call) noexcept;

// Analytical Black-76 vega: D * F * sqrt(T) * phi(d1).
double black76_vega(double F, double K, double T, double D,
                    double sigma) noexcept;

struct IVSolverConfig {
    double sigma_lo = 1e-8;      // lower bracket for the volatility
    double sigma_hi = 10.0;      // initial upper bracket (expanded up to 100)
    double vega_floor = 1e-8;    // normalised-vega floor triggering Brent
    double xtol = 1e-15;         // absolute tolerance on sigma
    int max_iter = 100;          // iteration cap for Newton and for Brent
};

// Corrado-Miller initial guess with Brenner-Subrahmanyam fallback, computed
// on the normalised out-of-the-money option (F = 1, D = 1).
double iv_initial_guess(double k_ratio, double T, double otm_price,
                        bool otm_is_call) noexcept;

// Implied volatility of a Black-76 price. Returns NaN when the price violates
// the static bounds (below intrinsic or above the forward/strike cap) and
// 0.0 when the time value is exactly zero.
//
// Algorithm: (1) normalise by D*F, (2) map to the out-of-the-money option via
// put-call parity, (3) safeguarded Newton with a maintained root bracket
// (an overshooting step inside the global bounds becomes a bisection step),
// (4) fall back to Brent's method whenever the normalised vega drops below
// cfg.vega_floor or a Newton step leaves [sigma_lo, sigma_hi].
double implied_vol(double price, double F, double K, double T, double D,
                   bool is_call, const IVSolverConfig& cfg = {}) noexcept;

// Batch versions operating on raw contiguous buffers (used by the bindings
// with the GIL released).
void black76_price_batch(const double* F, const double* K, const double* T,
                         const double* D, const double* sigma,
                         const bool* is_call, double* out,
                         std::size_t n) noexcept;

// Batches of 4096+ options are split across n_threads worker threads
// (0 -> hardware concurrency); each option is solved independently so the
// result does not depend on the thread count.
void implied_vol_batch(const double* price, const double* F, const double* K,
                       const double* T, const double* D, const bool* is_call,
                       double* out, std::size_t n,
                       const IVSolverConfig& cfg = {}, int n_threads = 0) noexcept;

}  // namespace volengine

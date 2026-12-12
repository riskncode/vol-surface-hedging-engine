// Heston characteristic function (Albrecher et al. 2007 "Little Heston Trap"
// formulation) and the Fang-Oosterlee (2008) COS pricer in forward measure.
//
// The characteristic function is that of X_T = ln(F_T / F_0) under the
// T-forward measure, so the forward is a martingale and no rate enters:
//
//   xi  = kappa - sigma_v * rho * i u
//   d   = sqrt(xi^2 + sigma_v^2 (u^2 + i u))
//   g2  = (xi - d) / (xi + d)   [(xi - d) evaluated as -sigma_v^2 (u^2 + iu) / (xi + d)]
//   C   = kappa theta / sigma_v^2 [ (xi - d) T - 2 ln((1 - g2 e^{-dT}) / (1 - g2)) ]
//   D   = (xi - d) / sigma_v^2 * (1 - e^{-dT}) / (1 - g2 e^{-dT})
//   phi = exp(C + D v0)
//
// Using (xi - d) rather than (xi + d) keeps |g2 e^{-dT}| < 1 so the complex
// logarithm never crosses its branch cut.
#pragma once

#include <complex>
#include <cstddef>

namespace volengine {

struct HestonParams {
    double kappa;    // mean-reversion speed
    double theta;    // long-run variance
    double sigma_v;  // volatility of variance
    double rho;      // spot/variance correlation
    double v0;       // initial variance
};

struct COSConfig {
    int n_terms = 128;  // number of cosine modes N
    double L = 10.0;    // truncation width in cumulant units
};

// log(1 + z) for complex z, accurate for small |z|.
std::complex<double> complex_log1p(std::complex<double> z) noexcept;

// phi(u; T) for complex u (real u for pricing, u = -i s for the cumulant
// generating function).
std::complex<double> heston_cf(std::complex<double> u, double T,
                               const HestonParams& p) noexcept;

struct Cumulants {
    double c1;
    double c2;
    double c4;
};

// Cumulants of X_T obtained by central finite differences of the cumulant
// generating function K(s) = ln phi(-i s; T). Never used for pricing
// directly; they only size the COS truncation interval.
Cumulants heston_cumulants(double T, const HestonParams& p) noexcept;

// Truncation interval [a, b] = c1 -/+ L sqrt(c2 + sqrt(c4)).
void cos_interval(double T, const HestonParams& p, double L, double& a,
                  double& b) noexcept;

// Price a vector of European options sharing (F, D, T). Puts are priced
// from the COS expansion with the bounded put payoff coefficients
//   V_k = 2/(b-a) K (psi_k(a', 0) - chi_k(a', 0)),
// and calls follow from put-call parity C = P + D (F - K) (Fang-Oosterlee's
// recommendation: the call coefficients grow like e^{b} and lose all accuracy
// on wide truncation ranges). Results are floored at zero.
void heston_cos_price(double F, double D, double T, const double* K,
                      const bool* is_call, double* out, std::size_t n,
                      const HestonParams& p, const COSConfig& cfg = {}) noexcept;

// Batch over options with arbitrary (F, D, T); consecutive runs that share
// (F, D, T) reuse the characteristic-function evaluations.
void heston_cos_price_batch(const double* F, const double* D, const double* T,
                            const double* K, const bool* is_call, double* out,
                            std::size_t n, const HestonParams& p,
                            const COSConfig& cfg = {}) noexcept;

}  // namespace volengine

// Andersen (2008) Quadratic-Exponential (QE) Monte Carlo for Heston.
//
// Variance step (exact first two conditional moments of v_{t+dt} | v_t):
//   m   = theta + (v - theta) e^{-kappa dt}
//   s^2 = v sigma^2 e^{-kappa dt} (1 - e^{-kappa dt}) / kappa
//         + theta sigma^2 (1 - e^{-kappa dt})^2 / (2 kappa)
//   psi = s^2 / m^2
//   psi <= psi_c : v' = a (b + Z)^2,  b^2 = 2/psi - 1 + sqrt(2/psi) sqrt(2/psi - 1),
//                  a = m / (1 + b^2)
//   psi >  psi_c : v' = 0 w.p. p, else ln((1 - p)/(1 - U)) / beta,
//                  p = (psi - 1)/(psi + 1), beta = (1 - p)/m
// so v' >= 0 always, even when the Feller condition fails.
//
// Log-spot step with central discretisation (gamma1 = gamma2 = 1/2):
//   ln S' = ln S + (r - q) dt + K0* + K1 v + K2 v' + sqrt(K3 v + K4 v') Z
// where K0* is Andersen's martingale correction that makes E[S' | S, v] equal
// S e^{(r - q) dt} exactly under the discretised variance law.
#pragma once

#include <cstddef>
#include <cstdint>

namespace volengine {

struct QEConfig {
    double S0;
    double r;
    double q;
    double T;
    int n_steps;
    std::size_t n_paths;
    double kappa;
    double theta;
    double sigma_v;
    double rho;
    double v0;
    std::uint64_t seed = 42;
    bool antithetic = true;
    bool martingale_correction = true;
    double psi_c = 1.5;
    int n_threads = 0;  // 0 -> std::thread::hardware_concurrency()
};

// Fills S_out and v_out, each of shape (n_paths, n_steps + 1) in row-major
// order. Paths are generated from per-path counter-based seeds, so results do
// not depend on the number of threads. With antithetic sampling, path 2i+1
// uses the negated Gaussian draws and the complementary uniforms of path 2i.
void qe_simulate(const QEConfig& cfg, double* S_out, double* v_out);

// SplitMix64-seeded xoshiro256** generator; exposed for testing.
class Xoshiro256 {
  public:
    explicit Xoshiro256(std::uint64_t seed) noexcept;
    std::uint64_t next() noexcept;
    double uniform() noexcept;   // in (0, 1)
    double normal() noexcept;    // Box-Muller with caching

  private:
    std::uint64_t s_[4];
    bool has_spare_ = false;
    double spare_ = 0.0;
};

}  // namespace volengine

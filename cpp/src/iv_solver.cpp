#include "iv_solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

namespace volengine {

namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kInvSqrt2Pi = 0.39894228040143267794;
constexpr double kSqrt2Pi = 2.50662827463100050242;
constexpr double kPi = 3.14159265358979323846;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Normalised (F = 1, D = 1) Black-76 option with strike ratio k = K / F.
// ln(k) and sqrt(T) are computed once per option; the solver then evaluates
// price and vega from a single d1.
struct NormOption {
    double k;
    double log_k;
    double sqrt_t;
    bool is_call;

    NormOption(double k_, double T, bool call)
        : k(k_), log_k(std::log(k_)), sqrt_t(std::sqrt(T)), is_call(call) {}

    double price(double sigma) const noexcept {
        if (sigma <= 0.0) {
            return is_call ? std::max(1.0 - k, 0.0) : std::max(k - 1.0, 0.0);
        }
        const double s = sigma * sqrt_t;
        const double d1 = -log_k / s + 0.5 * s;
        const double d2 = d1 - s;
        return is_call ? norm_cdf(d1) - k * norm_cdf(d2)
                       : k * norm_cdf(-d2) - norm_cdf(-d1);
    }

    // Returns the price and writes the normalised vega sqrt(T) phi(d1).
    double price_vega(double sigma, double& vega) const noexcept {
        const double s = sigma * sqrt_t;
        const double d1 = -log_k / s + 0.5 * s;
        const double d2 = d1 - s;
        vega = sqrt_t * norm_pdf(d1);
        return is_call ? norm_cdf(d1) - k * norm_cdf(d2)
                       : k * norm_cdf(-d2) - norm_cdf(-d1);
    }
};

double norm_black(double k, double T, double sigma, bool is_call) noexcept {
    if (T <= 0.0) {
        return is_call ? std::max(1.0 - k, 0.0) : std::max(k - 1.0, 0.0);
    }
    return NormOption(k, T, is_call).price(sigma);
}

double norm_vega(double k, double T, double sigma) noexcept {
    if (sigma <= 0.0 || T <= 0.0) {
        return 0.0;
    }
    double vega;
    NormOption(k, T, true).price_vega(sigma, vega);
    return vega;
}

// Brent's method on f(sigma) = opt.price(sigma) - target over [a, b] with
// f(a) <= 0 <= f(b).
double brent_solve(const NormOption& opt, double target, double a, double b,
                   const IVSolverConfig& cfg) noexcept {
    double fa = opt.price(a) - target;
    double fb = opt.price(b) - target;
    if (fa == 0.0) return a;
    if (fb == 0.0) return b;
    if ((fa > 0.0) == (fb > 0.0)) return kNaN;

    double c = a;
    double fc = fa;
    double d = b - a;
    double e = d;
    for (int iter = 0; iter < 4 * cfg.max_iter; ++iter) {
        if ((fb > 0.0) == (fc > 0.0)) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if (std::fabs(fc) < std::fabs(fb)) {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        const double tol =
            2.0 * std::numeric_limits<double>::epsilon() * std::fabs(b) +
            0.5 * cfg.xtol;
        const double m = 0.5 * (c - b);
        if (std::fabs(m) <= tol || fb == 0.0) {
            return b;
        }
        if (std::fabs(e) >= tol && std::fabs(fa) > std::fabs(fb)) {
            double p;
            double q;
            const double s = fb / fa;
            if (a == c) {
                p = 2.0 * m * s;
                q = 1.0 - s;
            } else {
                const double qq = fa / fc;
                const double r = fb / fc;
                p = s * (2.0 * m * qq * (qq - r) - (b - a) * (r - 1.0));
                q = (qq - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0.0) {
                q = -q;
            } else {
                p = -p;
            }
            if (2.0 * p < std::min(3.0 * m * q - std::fabs(tol * q),
                                   std::fabs(e * q))) {
                e = d;
                d = p / q;
            } else {
                d = m;
                e = m;
            }
        } else {
            d = m;
            e = m;
        }
        a = b;
        fa = fb;
        b += (std::fabs(d) > tol) ? d : (m > 0.0 ? tol : -tol);
        fb = opt.price(b) - target;
    }
    return b;
}

}  // namespace

double norm_pdf(double x) noexcept { return kInvSqrt2Pi * std::exp(-0.5 * x * x); }

double norm_cdf(double x) noexcept { return 0.5 * std::erfc(-x * kInvSqrt2); }

double black76_price(double F, double K, double T, double D, double sigma,
                     bool is_call) noexcept {
    if (!(F > 0.0) || !(K > 0.0) || !(D > 0.0)) {
        return kNaN;
    }
    return D * F * norm_black(K / F, T, sigma, is_call);
}

double black76_vega(double F, double K, double T, double D,
                    double sigma) noexcept {
    if (!(F > 0.0) || !(K > 0.0) || !(D > 0.0)) {
        return kNaN;
    }
    return D * F * norm_vega(K / F, T, sigma);
}

double iv_initial_guess(double k, double T, double otm_price,
                        bool otm_is_call) noexcept {
    // Convert to the call price for the Corrado-Miller formula (F = 1, D = 1).
    const double c = otm_is_call ? otm_price : otm_price + (1.0 - k);
    const double sqrtT = std::sqrt(T);
    const double half_gap = 0.5 * (1.0 - k);
    const double base = c - half_gap;
    const double disc = base * base - (1.0 - k) * (1.0 - k) / kPi;
    double guess;
    if (disc >= 0.0 && base > 0.0) {
        guess = kSqrt2Pi / (1.0 + k) * (base + std::sqrt(disc)) / sqrtT;
    } else {
        // Outside Corrado-Miller's domain (deep wings): start at the
        // inflection point of the price in sigma, sigma* = sqrt(2 |ln k| / T),
        // from which Newton converges monotonically; at the money use
        // Brenner-Subrahmanyam on the time value.
        const double lk = std::fabs(std::log(k));
        guess = (lk > 0.0) ? std::sqrt(2.0 * lk / T) : kSqrt2Pi * otm_price / sqrtT;
    }
    if (!std::isfinite(guess) || guess <= 0.0) {
        guess = 0.5;
    }
    return guess;
}

double implied_vol(double price, double F, double K, double T, double D,
                   bool is_call, const IVSolverConfig& cfg) noexcept {
    if (!(F > 0.0) || !(K > 0.0) || !(T > 0.0) || !(D > 0.0) ||
        !std::isfinite(price)) {
        return kNaN;
    }
    const double k = K / F;
    double p = price / (D * F);

    // Static bounds on the quoted option.
    const double intrinsic = is_call ? std::max(1.0 - k, 0.0) : std::max(k - 1.0, 0.0);
    const double upper = is_call ? 1.0 : k;
    const double bound_tol = 1e-14 * std::max(1.0, k);
    if (p < intrinsic - bound_tol || p >= upper) {
        return kNaN;
    }

    // Map to the out-of-the-money option (time value only).
    const bool otm_call = (k >= 1.0);
    double target;
    if (otm_call == is_call) {
        target = p;
    } else {
        // Parity: C - P = 1 - k (normalised).
        target = is_call ? p - (1.0 - k) : p + (1.0 - k);
    }
    if (target <= bound_tol) {
        return 0.0;
    }
    const double cap = otm_call ? 1.0 : k;
    if (target >= cap) {
        return kNaN;
    }

    const NormOption opt(k, T, otm_call);
    // Global bounds [sigma_lo, sigma_hi]. The upper bound is only verified
    // (and expanded up to 100) when a Brent fallback actually needs it.
    const double global_lo = cfg.sigma_lo;
    double global_hi = cfg.sigma_hi;
    auto ensure_upper = [&](double& hi_ref) -> bool {
        while (opt.price(global_hi) < target) {
            if (global_hi >= 100.0) {
                return false;
            }
            global_hi *= 2.0;
        }
        hi_ref = std::max(hi_ref, global_hi);
        return true;
    };
    auto fallback = [&](double lo_b, double hi_b, bool hi_is_root_bound) {
        if (!hi_is_root_bound && !ensure_upper(hi_b)) {
            return kNaN;
        }
        return brent_solve(opt, target, lo_b, hi_b, cfg);
    };

    // Safeguarded Newton. [lo, hi] is the root bracket tightened at every
    // iterate. A Newton step that leaves the global bounds, or a vega below
    // the floor, hands over to Brent on the current bracket; a step that
    // stays inside the global bounds but overshoots the current bracket is
    // replaced by a bisection step (rtsafe-style), which keeps the
    // quadratic-convergence path for the common case.
    double lo = global_lo;
    double hi = global_hi;
    bool hi_bounds_root = false;  // true once some iterate had f > 0
    double sigma = std::clamp(iv_initial_guess(k, T, target, otm_call), lo, hi);
    for (int iter = 0; iter < cfg.max_iter; ++iter) {
        double vega;
        const double f = opt.price_vega(sigma, vega) - target;
        if (f == 0.0) {
            return sigma;
        }
        if (f > 0.0) {
            hi = sigma;
            hi_bounds_root = true;
        } else {
            lo = sigma;
        }
        if (vega < cfg.vega_floor) {
            return fallback(lo, hi, hi_bounds_root);
        }
        double next = sigma - f / vega;
        if (!(next > global_lo && next < global_hi)) {
            return fallback(lo, hi, hi_bounds_root);
        }
        if (!(next > lo && next < hi)) {
            next = 0.5 * (lo + hi);
        }
        if (std::fabs(next - sigma) <= cfg.xtol + 1e-14 * sigma ||
            (hi - lo) <= cfg.xtol + 1e-15 * hi) {
            return next;
        }
        sigma = next;
    }
    return fallback(lo, hi, hi_bounds_root);
}

void black76_price_batch(const double* F, const double* K, const double* T,
                         const double* D, const double* sigma,
                         const bool* is_call, double* out,
                         std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = black76_price(F[i], K[i], T[i], D[i], sigma[i], is_call[i]);
    }
}

void implied_vol_batch(const double* price, const double* F, const double* K,
                       const double* T, const double* D, const bool* is_call,
                       double* out, std::size_t n, const IVSolverConfig& cfg,
                       int n_threads) noexcept {
    auto work = [&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i) {
            out[i] = implied_vol(price[i], F[i], K[i], T[i], D[i], is_call[i], cfg);
        }
    };
    std::size_t threads = n_threads > 0 ? static_cast<std::size_t>(n_threads)
                                        : std::thread::hardware_concurrency();
    if (threads == 0) threads = 1;
    // Thread start-up costs ~20 us; only split batches that amortise it.
    threads = std::min<std::size_t>(threads, std::max<std::size_t>(1, n / 2048));
    if (threads <= 1) {
        work(0, n);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(threads);
    const std::size_t chunk = (n + threads - 1) / threads;
    try {
        for (std::size_t t = 0; t < threads; ++t) {
            const std::size_t first = t * chunk;
            const std::size_t last = std::min(n, first + chunk);
            if (first >= last) break;
            pool.emplace_back(work, first, last);
        }
    } catch (...) {
        // Thread creation failed (e.g. resource limits): finish serially.
        for (auto& th : pool) th.join();
        work(pool.size() * chunk, n);
        return;
    }
    for (auto& th : pool) th.join();
}

}  // namespace volengine

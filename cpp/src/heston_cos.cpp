#include "heston_cos.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace volengine {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

bool valid_params(const HestonParams& p) noexcept {
    return p.kappa > 0.0 && p.theta > 0.0 && p.sigma_v > 0.0 && p.v0 >= 0.0 &&
           p.rho > -1.0 && p.rho < 1.0;
}

// Cumulant generating function K(s) = ln E[exp(s X_T)].
double cgf(double s, double T, const HestonParams& p) noexcept {
    const std::complex<double> u(0.0, -s);
    const std::complex<double> phi = heston_cf(u, T, p);
    return std::log(phi.real());
}

// Fills cos(k*theta), sin(k*theta) for k = 0..n-1 using complex rotation,
// re-anchored with exact sincos every 32 steps to bound round-off growth.
void fill_trig(double theta, int n, double* c, double* s) noexcept {
    const double c1 = std::cos(theta);
    const double s1 = std::sin(theta);
    double ck = 1.0;
    double sk = 0.0;
    for (int k = 0; k < n; ++k) {
        if ((k & 31) == 0) {
            ck = std::cos(k * theta);
            sk = std::sin(k * theta);
        }
        c[k] = ck;
        s[k] = sk;
        const double cn = ck * c1 - sk * s1;
        const double sn = sk * c1 + ck * s1;
        ck = cn;
        sk = sn;
    }
}

// Sum over k of A_k * (2/(b-a)) * (psi_k(c,d) - chi_k(c,d)) (put payoff
// 1 - e^y per unit strike), with the k = 0 term halved. A holds
// Re(phi(u_k) e^{-i u_k a}); the interval for y = ln(F_T/K) is [a', b'] =
// [x + a, x + b] which leaves u_k unchanged.
double cos_sum(const std::vector<double>& A, double width, double ap, double c,
               double d, std::vector<double>& cc,
               std::vector<double>& sc, std::vector<double>& cd,
               std::vector<double>& sd) noexcept {
    const int n = static_cast<int>(A.size());
    if (!(d > c)) {
        return 0.0;
    }
    if (c == ap) {
        std::fill(cc.begin(), cc.begin() + n, 1.0);  // cos(0) = 1
        std::fill(sc.begin(), sc.begin() + n, 0.0);  // sin(0) = 0
    } else {
        fill_trig(kPi * (c - ap) / width, n, cc.data(), sc.data());
    }
    fill_trig(kPi * (d - ap) / width, n, cd.data(), sd.data());
    const double ec = std::exp(c);
    const double ed = std::exp(d);
    double total = 0.0;
    for (int k = 0; k < n; ++k) {
        const double w = k * kPi / width;
        const double chi =
            (cd[k] * ed - cc[k] * ec + w * (sd[k] * ed - sc[k] * ec)) /
            (1.0 + w * w);
        const double psi = (k == 0) ? (d - c) : (sd[k] - sc[k]) / w;
        const double term = A[k] * (psi - chi);
        total += (k == 0) ? 0.5 * term : term;
    }
    return 2.0 / width * total;
}

}  // namespace

std::complex<double> complex_log1p(std::complex<double> z) noexcept {
    // Kahan's trick: log1p(z) = log(w) * z / (w - 1) with w = 1 + z, which is
    // accurate to a few ulps for small |z| and exact when w rounds to 1.
    const std::complex<double> w = 1.0 + z;
    const std::complex<double> wm1 = w - 1.0;
    if (wm1 == std::complex<double>(0.0, 0.0)) {
        return z;
    }
    return std::log(w) * (z / wm1);
}

std::complex<double> heston_cf(std::complex<double> u, double T,
                               const HestonParams& p) noexcept {
    using cd = std::complex<double>;
    const cd i(0.0, 1.0);
    const double s2 = p.sigma_v * p.sigma_v;
    const cd q = u * u + i * u;
    const cd xi = p.kappa - p.sigma_v * p.rho * i * u;
    const cd d = std::sqrt(xi * xi + s2 * q);
    const cd xpd = xi + d;
    // (xi - d) / sigma_v^2 = -q / (xi + d): rationalised so that the
    // sigma_v -> 0 (Black-Scholes) limit has no catastrophic cancellation.
    const cd xmd_s2 = -q / xpd;
    const cd g2 = s2 * xmd_s2 / xpd;  // (xi - d) / (xi + d)
    const cd edt = std::exp(-d * T);
    const cd one_m_edt = 1.0 - edt;
    // ln((1 - g2 e^{-dT}) / (1 - g2)) = log1p(g2 (1 - e^{-dT}) / (1 - g2))
    const cd log_term = complex_log1p(g2 * one_m_edt / (1.0 - g2));
    const cd C = p.kappa * p.theta * (xmd_s2 * T - 2.0 * log_term / s2);
    const cd Dterm = xmd_s2 * one_m_edt / (1.0 - g2 * edt);
    return std::exp(C + Dterm * p.v0);
}

Cumulants heston_cumulants(double T, const HestonParams& p) noexcept {
    Cumulants out{};
    const double h1 = 1e-4;
    const double h2 = 1e-3;
    const double h4 = 2e-2;
    out.c1 = (cgf(h1, T, p) - cgf(-h1, T, p)) / (2.0 * h1);
    out.c2 = (cgf(h2, T, p) - 2.0 * cgf(0.0, T, p) + cgf(-h2, T, p)) / (h2 * h2);
    out.c4 = (cgf(2.0 * h4, T, p) - 4.0 * cgf(h4, T, p) + 6.0 * cgf(0.0, T, p) -
              4.0 * cgf(-h4, T, p) + cgf(-2.0 * h4, T, p)) /
             (h4 * h4 * h4 * h4);
    const double var_proxy = std::max(p.v0, p.theta) * T;
    if (!std::isfinite(out.c1)) {
        out.c1 = -0.5 * var_proxy;
    }
    if (!std::isfinite(out.c2) || out.c2 <= 0.0) {
        out.c2 = var_proxy * (1.0 + p.sigma_v);
    }
    if (!std::isfinite(out.c4) || out.c4 < 0.0) {
        out.c4 = 0.0;
    }
    return out;
}

void cos_interval(double T, const HestonParams& p, double L, double& a,
                  double& b) noexcept {
    const Cumulants c = heston_cumulants(T, p);
    const double half = L * std::sqrt(c.c2 + std::sqrt(c.c4));
    a = c.c1 - half;
    b = c.c1 + half;
}

void heston_cos_price(double F, double D, double T, const double* K,
                      const bool* is_call, double* out, std::size_t n,
                      const HestonParams& p, const COSConfig& cfg) noexcept {
    if (!(F > 0.0) || !(D > 0.0) || !(T > 0.0) || !valid_params(p) ||
        cfg.n_terms < 2) {
        for (std::size_t j = 0; j < n; ++j) out[j] = kNaN;
        return;
    }
    double a;
    double b;
    cos_interval(T, p, cfg.L, a, b);
    const double width = b - a;
    const int N = cfg.n_terms;

    std::vector<double> A(N);
    for (int k = 0; k < N; ++k) {
        const double u = k * kPi / width;
        const std::complex<double> phi = heston_cf(u, T, p);
        const std::complex<double> shift = std::polar(1.0, -u * a);
        A[k] = (phi * shift).real();
    }
    std::vector<double> cc(N), sc(N), cdv(N), sd(N);

    for (std::size_t j = 0; j < n; ++j) {
        const double k_strike = K[j];
        if (!(k_strike > 0.0)) {
            out[j] = kNaN;
            continue;
        }
        const double x = std::log(F / k_strike);
        const double ap = x + a;
        const double bp = x + b;
        // Puts are priced directly from the COS expansion and calls follow
        // from put-call parity C = P + D (F - K). Call payoff coefficients
        // carry e^{y} over [0, b'] and blow up for wide truncation ranges,
        // whereas the put payoff is bounded by K.
        const double hi = std::min(bp, 0.0);
        double put = k_strike * cos_sum(A, width, ap, ap, hi, cc, sc, cdv, sd);
        put = std::max(D * put, 0.0);
        const double price = is_call[j] ? put + D * (F - k_strike) : put;
        out[j] = std::max(price, 0.0);
    }
}

void heston_cos_price_batch(const double* F, const double* D, const double* T,
                            const double* K, const bool* is_call, double* out,
                            std::size_t n, const HestonParams& p,
                            const COSConfig& cfg) noexcept {
    std::size_t start = 0;
    while (start < n) {
        std::size_t end = start + 1;
        while (end < n && F[end] == F[start] && D[end] == D[start] &&
               T[end] == T[start]) {
            ++end;
        }
        heston_cos_price(F[start], D[start], T[start], K + start,
                         is_call + start, out + start, end - start, p, cfg);
        start = end;
    }
}

}  // namespace volengine

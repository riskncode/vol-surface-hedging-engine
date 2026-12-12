// SABR implied volatility: Hagan et al. (2002) lognormal expansion and the
// Obloj (2008) corrected leading term, with exact first-order partial
// derivatives obtained by forward-mode automatic differentiation.
//
// Model (forward measure):
//   dF = alpha F^beta dW1,  dalpha = nu alpha dW2,  d<W1, W2> = rho dt.
//
// Obloj (2008) leading term, with c = 1 - beta and l = ln(F/K):
//   I0 = nu l / x(z),  z = nu (F^c - K^c) / (alpha c),
//   x(z) = ln((sqrt(1 - 2 rho z + z^2) + z - rho) / (1 - rho)).
// We evaluate it as I0 = A(l) * z / x(z) with A(l) = alpha c l /
// (F^c (1 - e^{-c l})) and z = nu l / A(l), which is algebraically identical
// and has a removable singularity at l = 0. Inside the ATM band
// |F - K| / F < 1e-5 both factors use second-order Taylor series so there is
// no 0/0 cancellation, and away from it x(z) uses a cancellation-free form.
//
// Both variants share the Hagan time correction
//   1 + [c^2 alpha^2 / (24 (FK)^c) + rho beta nu alpha / (4 (FK)^{c/2})
//        + (2 - 3 rho^2) nu^2 / 24] T.
//
// Derivatives with respect to (F, alpha, rho, nu) are exact (not finite
// differences): every operation is overloaded on a dual-number type.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>

namespace volengine {

// Forward-mode dual number carrying N directional derivatives.
template <int N>
struct Dual {
    double v = 0.0;
    std::array<double, N> d{};

    Dual() = default;
    Dual(double value) : v(value) { d.fill(0.0); }  // NOLINT(implicit)
    static Dual variable(double value, int index) {
        Dual out(value);
        out.d[index] = 1.0;
        return out;
    }
};

template <int N>
Dual<N> operator+(const Dual<N>& a, const Dual<N>& b) {
    Dual<N> r(a.v + b.v);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i];
    return r;
}
template <int N>
Dual<N> operator-(const Dual<N>& a, const Dual<N>& b) {
    Dual<N> r(a.v - b.v);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] - b.d[i];
    return r;
}
template <int N>
Dual<N> operator-(const Dual<N>& a) {
    Dual<N> r(-a.v);
    for (int i = 0; i < N; ++i) r.d[i] = -a.d[i];
    return r;
}
template <int N>
Dual<N> operator*(const Dual<N>& a, const Dual<N>& b) {
    Dual<N> r(a.v * b.v);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
    return r;
}
template <int N>
Dual<N> operator/(const Dual<N>& a, const Dual<N>& b) {
    Dual<N> r(a.v / b.v);
    const double inv = 1.0 / (b.v * b.v);
    for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] * b.v - a.v * b.d[i]) * inv;
    return r;
}
template <int N> Dual<N> operator+(const Dual<N>& a, double b) { return a + Dual<N>(b); }
template <int N> Dual<N> operator+(double a, const Dual<N>& b) { return Dual<N>(a) + b; }
template <int N> Dual<N> operator-(const Dual<N>& a, double b) { return a - Dual<N>(b); }
template <int N> Dual<N> operator-(double a, const Dual<N>& b) { return Dual<N>(a) - b; }
template <int N> Dual<N> operator*(const Dual<N>& a, double b) { return a * Dual<N>(b); }
template <int N> Dual<N> operator*(double a, const Dual<N>& b) { return Dual<N>(a) * b; }
template <int N> Dual<N> operator/(const Dual<N>& a, double b) { return a / Dual<N>(b); }
template <int N> Dual<N> operator/(double a, const Dual<N>& b) { return Dual<N>(a) / b; }

namespace ad {

inline double value(double x) { return x; }
template <int N> double value(const Dual<N>& x) { return x.v; }

inline double log(double x) { return std::log(x); }
inline double log1p(double x) { return std::log1p(x); }
inline double exp(double x) { return std::exp(x); }
inline double expm1(double x) { return std::expm1(x); }
inline double sqrt(double x) { return std::sqrt(x); }
inline double pow(double x, double e) { return std::pow(x, e); }

template <int N>
Dual<N> chain(const Dual<N>& x, double fx, double dfx) {
    Dual<N> r(fx);
    for (int i = 0; i < N; ++i) r.d[i] = dfx * x.d[i];
    return r;
}
template <int N> Dual<N> log(const Dual<N>& x) { return chain(x, std::log(x.v), 1.0 / x.v); }
template <int N> Dual<N> log1p(const Dual<N>& x) { return chain(x, std::log1p(x.v), 1.0 / (1.0 + x.v)); }
template <int N> Dual<N> exp(const Dual<N>& x) { const double e = std::exp(x.v); return chain(x, e, e); }
template <int N> Dual<N> expm1(const Dual<N>& x) { return chain(x, std::expm1(x.v), std::exp(x.v)); }
template <int N> Dual<N> sqrt(const Dual<N>& x) { const double s = std::sqrt(x.v); return chain(x, s, 0.5 / s); }
template <int N>
Dual<N> pow(const Dual<N>& x, double e) {
    const double pe = std::pow(x.v, e);
    return chain(x, pe, e * std::pow(x.v, e - 1.0));
}

}  // namespace ad

// Threshold on |F - K| / F below which the ATM Taylor branch is used.
inline constexpr double kSabrAtmBand = 1e-5;

// x(z) = ln((sqrt(1 - 2 rho z + z^2) + z - rho) / (1 - rho)) evaluated without
// catastrophic cancellation for small |z| and for large negative z.
template <class S>
S sabr_xz(const S& z, const S& rho) {
    const S A = 1.0 - 2.0 * rho * z + z * z;
    const S sA = ad::sqrt(A);
    if (std::fabs(ad::value(z)) < 0.5) {
        // sqrt(A) + z - rho - (1 - rho) = (z^2 - 2 rho z) / (sqrt(A) + 1) + z
        const S num = (z * z - 2.0 * rho * z) / (sA + 1.0) + z;
        return ad::log1p(num / (1.0 - rho));
    }
    const S w = z - rho;
    if (ad::value(w) >= 0.0) {
        return ad::log((sA + w) / (1.0 - rho));
    }
    // sqrt(A) + w = (1 - rho^2) / (sqrt(A) - w), since A = w^2 + 1 - rho^2.
    return ad::log((1.0 - rho * rho) / ((sA - w) * (1.0 - rho)));
}

template <class S>
S sabr_vol_generic(const S& F, double K, double T, const S& alpha, double beta,
                   const S& rho, const S& nu, bool obloj) {
    const double c = 1.0 - beta;
    const S l = ad::log(F / K);
    const bool atm = std::fabs(ad::value(F) - K) / ad::value(F) < kSabrAtmBand;

    const S FK = F * K;
    const S fk_c = ad::pow(FK, c);
    const S fk_half = ad::pow(FK, 0.5 * c);
    const S correction =
        1.0 + (c * c * alpha * alpha / (24.0 * fk_c) +
               rho * beta * nu * alpha / (4.0 * fk_half) +
               (2.0 - 3.0 * rho * rho) * nu * nu / 24.0) * T;

    S lead;
    S z;
    if (obloj) {
        if (c == 0.0) {
            lead = alpha;
        } else if (atm) {
            const S cl = c * l;
            lead = alpha / ad::pow(F, c) * (1.0 + 0.5 * cl + cl * cl / 12.0);
        } else {
            const S cl = c * l;
            lead = alpha / ad::pow(F, c) * cl / (-ad::expm1(-cl));
        }
        z = nu * l / lead;
    } else {
        const S l2 = l * l;
        lead = alpha / (fk_half * (1.0 + c * c * l2 / 24.0 +
                                   c * c * c * c * l2 * l2 / 1920.0));
        z = nu / alpha * fk_half * l;
    }

    S zx;
    if (atm || std::fabs(ad::value(z)) < 1e-6) {
        zx = 1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho * rho) * z * z / 12.0;
    } else {
        zx = z / sabr_xz(z, rho);
    }
    return lead * zx * correction;
}

// Plain implied volatility.
double sabr_vol(double F, double K, double T, double alpha, double beta,
                double rho, double nu, bool obloj = true) noexcept;

struct SabrVolPartials {
    double vol;
    double dF;
    double dalpha;
    double drho;
    double dnu;
};

// Implied volatility with exact partials d/dF, d/dalpha, d/drho, d/dnu.
SabrVolPartials sabr_vol_partials(double F, double K, double T, double alpha,
                                  double beta, double rho, double nu,
                                  bool obloj = true) noexcept;

void sabr_vol_batch(double F, const double* K, double T, double alpha,
                    double beta, double rho, double nu, bool obloj, double* out,
                    std::size_t n) noexcept;

void sabr_vol_partials_batch(double F, const double* K, double T, double alpha,
                             double beta, double rho, double nu, bool obloj,
                             double* vol, double* dF, double* dalpha,
                             double* drho, double* dnu, std::size_t n) noexcept;

}  // namespace volengine

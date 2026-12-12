#include "sabr_hagan.hpp"

#include <limits>

namespace volengine {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

bool valid_inputs(double F, double K, double T, double alpha, double beta,
                  double rho, double nu) noexcept {
    return F > 0.0 && K > 0.0 && T >= 0.0 && alpha > 0.0 && beta >= 0.0 &&
           beta <= 1.0 && rho > -1.0 && rho < 1.0 && nu >= 0.0;
}

}  // namespace

double sabr_vol(double F, double K, double T, double alpha, double beta,
                double rho, double nu, bool obloj) noexcept {
    if (!valid_inputs(F, K, T, alpha, beta, rho, nu)) {
        return kNaN;
    }
    return sabr_vol_generic<double>(F, K, T, alpha, beta, rho, nu, obloj);
}

SabrVolPartials sabr_vol_partials(double F, double K, double T, double alpha,
                                  double beta, double rho, double nu,
                                  bool obloj) noexcept {
    if (!valid_inputs(F, K, T, alpha, beta, rho, nu)) {
        return {kNaN, kNaN, kNaN, kNaN, kNaN};
    }
    using D4 = Dual<4>;
    const D4 Fd = D4::variable(F, 0);
    const D4 ad_alpha = D4::variable(alpha, 1);
    const D4 rd = D4::variable(rho, 2);
    const D4 nd = D4::variable(nu, 3);
    const D4 vol = sabr_vol_generic<D4>(Fd, K, T, ad_alpha, beta, rd, nd, obloj);
    return {vol.v, vol.d[0], vol.d[1], vol.d[2], vol.d[3]};
}

void sabr_vol_batch(double F, const double* K, double T, double alpha,
                    double beta, double rho, double nu, bool obloj, double* out,
                    std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = sabr_vol(F, K[i], T, alpha, beta, rho, nu, obloj);
    }
}

void sabr_vol_partials_batch(double F, const double* K, double T, double alpha,
                             double beta, double rho, double nu, bool obloj,
                             double* vol, double* dF, double* dalpha,
                             double* drho, double* dnu, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        const SabrVolPartials r =
            sabr_vol_partials(F, K[i], T, alpha, beta, rho, nu, obloj);
        vol[i] = r.vol;
        dF[i] = r.dF;
        dalpha[i] = r.dalpha;
        drho[i] = r.drho;
        dnu[i] = r.dnu;
    }
}

}  // namespace volengine

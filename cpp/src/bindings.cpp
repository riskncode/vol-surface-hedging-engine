// pybind11 module _volengine_cpp.
//
// Every array argument is a contiguous float64 buffer
// (py::array_t<double, c_style | forcecast>): already-contiguous NumPy arrays
// are passed through without a copy. Output arrays are allocated while the
// GIL is held and filled inside py::gil_scoped_release blocks.
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "heston_cos.hpp"
#include "iv_solver.hpp"
#include "qe_simulator.hpp"
#include "sabr_hagan.hpp"

namespace py = pybind11;
using namespace volengine;

namespace {

using DArr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using BArr = py::array_t<bool, py::array::c_style | py::array::forcecast>;

std::size_t check_1d(const py::array& a, const char* name) {
    if (a.ndim() != 1) {
        throw std::invalid_argument(std::string(name) + " must be one-dimensional");
    }
    return static_cast<std::size_t>(a.shape(0));
}

void check_same(std::size_t n, std::size_t m, const char* name) {
    if (n != m) {
        throw std::invalid_argument(std::string(name) + " has mismatched length");
    }
}

DArr new_like(std::size_t n) { return DArr(static_cast<py::ssize_t>(n)); }

HestonParams make_params(double kappa, double theta, double sigma_v, double rho,
                         double v0) {
    return HestonParams{kappa, theta, sigma_v, rho, v0};
}

}  // namespace

PYBIND11_MODULE(_volengine_cpp, m) {
    m.doc() = "C++20 kernels for vol-surface-hedging-engine: Black-76 / IV, "
              "Heston COS, SABR (Hagan/Obloj) and Andersen QE Monte Carlo.";

    // ------------------------------------------------------------------ Black-76
    m.def("norm_cdf", &norm_cdf, py::arg("x"));
    m.def("norm_pdf", &norm_pdf, py::arg("x"));
    m.def("black76_price", &black76_price, py::arg("F"), py::arg("K"),
          py::arg("T"), py::arg("D"), py::arg("sigma"), py::arg("is_call"));
    m.def("black76_vega", &black76_vega, py::arg("F"), py::arg("K"),
          py::arg("T"), py::arg("D"), py::arg("sigma"));

    m.def(
        "black76_price_batch",
        [](const DArr& F, const DArr& K, const DArr& T, const DArr& D,
           const DArr& sigma, const BArr& is_call) {
            const std::size_t n = check_1d(F, "F");
            check_same(n, check_1d(K, "K"), "K");
            check_same(n, check_1d(T, "T"), "T");
            check_same(n, check_1d(D, "D"), "D");
            check_same(n, check_1d(sigma, "sigma"), "sigma");
            check_same(n, check_1d(is_call, "is_call"), "is_call");
            DArr out = new_like(n);
            double* o = out.mutable_data();
            {
                py::gil_scoped_release release;
                black76_price_batch(F.data(), K.data(), T.data(), D.data(),
                                    sigma.data(), is_call.data(), o, n);
            }
            return out;
        },
        py::arg("F"), py::arg("K"), py::arg("T"), py::arg("D"),
        py::arg("sigma"), py::arg("is_call"));

    m.def(
        "implied_vol",
        [](double price, double F, double K, double T, double D, bool is_call,
           double vega_floor, double xtol, int max_iter) {
            IVSolverConfig cfg;
            cfg.vega_floor = vega_floor;
            cfg.xtol = xtol;
            cfg.max_iter = max_iter;
            return implied_vol(price, F, K, T, D, is_call, cfg);
        },
        py::arg("price"), py::arg("F"), py::arg("K"), py::arg("T"),
        py::arg("D"), py::arg("is_call"), py::arg("vega_floor") = 1e-8,
        py::arg("xtol") = 1e-15, py::arg("max_iter") = 100);

    m.def(
        "implied_vol_batch",
        [](const DArr& price, const DArr& F, const DArr& K, const DArr& T,
           const DArr& D, const BArr& is_call, double vega_floor, double xtol,
           int max_iter, int n_threads) {
            const std::size_t n = check_1d(price, "price");
            check_same(n, check_1d(F, "F"), "F");
            check_same(n, check_1d(K, "K"), "K");
            check_same(n, check_1d(T, "T"), "T");
            check_same(n, check_1d(D, "D"), "D");
            check_same(n, check_1d(is_call, "is_call"), "is_call");
            IVSolverConfig cfg;
            cfg.vega_floor = vega_floor;
            cfg.xtol = xtol;
            cfg.max_iter = max_iter;
            DArr out = new_like(n);
            double* o = out.mutable_data();
            {
                py::gil_scoped_release release;
                implied_vol_batch(price.data(), F.data(), K.data(), T.data(),
                                  D.data(), is_call.data(), o, n, cfg, n_threads);
            }
            return out;
        },
        py::arg("price"), py::arg("F"), py::arg("K"), py::arg("T"),
        py::arg("D"), py::arg("is_call"), py::arg("vega_floor") = 1e-8,
        py::arg("xtol") = 1e-15, py::arg("max_iter") = 100,
        py::arg("n_threads") = 0);

    // ------------------------------------------------------------------- Heston
    m.def(
        "heston_cf",
        [](const DArr& u, double T, double kappa, double theta, double sigma_v,
           double rho, double v0) {
            const std::size_t n = check_1d(u, "u");
            const HestonParams p = make_params(kappa, theta, sigma_v, rho, v0);
            py::array_t<std::complex<double>> out(static_cast<py::ssize_t>(n));
            auto* o = out.mutable_data();
            const double* ud = u.data();
            {
                py::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i) {
                    o[i] = heston_cf(std::complex<double>(ud[i], 0.0), T, p);
                }
            }
            return out;
        },
        py::arg("u"), py::arg("T"), py::arg("kappa"), py::arg("theta"),
        py::arg("sigma_v"), py::arg("rho"), py::arg("v0"));

    m.def(
        "heston_cumulants",
        [](double T, double kappa, double theta, double sigma_v, double rho,
           double v0) {
            const Cumulants c =
                heston_cumulants(T, make_params(kappa, theta, sigma_v, rho, v0));
            return py::make_tuple(c.c1, c.c2, c.c4);
        },
        py::arg("T"), py::arg("kappa"), py::arg("theta"), py::arg("sigma_v"),
        py::arg("rho"), py::arg("v0"));

    m.def(
        "cos_interval",
        [](double T, double kappa, double theta, double sigma_v, double rho,
           double v0, double L) {
            double a;
            double b;
            cos_interval(T, make_params(kappa, theta, sigma_v, rho, v0), L, a, b);
            return py::make_tuple(a, b);
        },
        py::arg("T"), py::arg("kappa"), py::arg("theta"), py::arg("sigma_v"),
        py::arg("rho"), py::arg("v0"), py::arg("L") = 10.0);

    m.def(
        "heston_cos_price",
        [](double F, double D, double T, const DArr& K, const BArr& is_call,
           double kappa, double theta, double sigma_v, double rho, double v0,
           int n_terms, double L) {
            const std::size_t n = check_1d(K, "K");
            check_same(n, check_1d(is_call, "is_call"), "is_call");
            COSConfig cfg;
            cfg.n_terms = n_terms;
            cfg.L = L;
            const HestonParams p = make_params(kappa, theta, sigma_v, rho, v0);
            DArr out = new_like(n);
            double* o = out.mutable_data();
            {
                py::gil_scoped_release release;
                heston_cos_price(F, D, T, K.data(), is_call.data(), o, n, p, cfg);
            }
            return out;
        },
        py::arg("F"), py::arg("D"), py::arg("T"), py::arg("K"),
        py::arg("is_call"), py::arg("kappa"), py::arg("theta"),
        py::arg("sigma_v"), py::arg("rho"), py::arg("v0"),
        py::arg("n_terms") = 128, py::arg("L") = 10.0);

    m.def(
        "heston_cos_price_batch",
        [](const DArr& F, const DArr& D, const DArr& T, const DArr& K,
           const BArr& is_call, double kappa, double theta, double sigma_v,
           double rho, double v0, int n_terms, double L) {
            const std::size_t n = check_1d(K, "K");
            check_same(n, check_1d(F, "F"), "F");
            check_same(n, check_1d(D, "D"), "D");
            check_same(n, check_1d(T, "T"), "T");
            check_same(n, check_1d(is_call, "is_call"), "is_call");
            COSConfig cfg;
            cfg.n_terms = n_terms;
            cfg.L = L;
            const HestonParams p = make_params(kappa, theta, sigma_v, rho, v0);
            DArr out = new_like(n);
            double* o = out.mutable_data();
            {
                py::gil_scoped_release release;
                heston_cos_price_batch(F.data(), D.data(), T.data(), K.data(),
                                       is_call.data(), o, n, p, cfg);
            }
            return out;
        },
        py::arg("F"), py::arg("D"), py::arg("T"), py::arg("K"),
        py::arg("is_call"), py::arg("kappa"), py::arg("theta"),
        py::arg("sigma_v"), py::arg("rho"), py::arg("v0"),
        py::arg("n_terms") = 128, py::arg("L") = 10.0);

    // --------------------------------------------------------------------- SABR
    m.def("sabr_vol", &sabr_vol, py::arg("F"), py::arg("K"), py::arg("T"),
          py::arg("alpha"), py::arg("beta"), py::arg("rho"), py::arg("nu"),
          py::arg("obloj") = true);

    m.def(
        "sabr_vol_batch",
        [](double F, const DArr& K, double T, double alpha, double beta,
           double rho, double nu, bool obloj) {
            const std::size_t n = check_1d(K, "K");
            DArr out = new_like(n);
            double* o = out.mutable_data();
            {
                py::gil_scoped_release release;
                sabr_vol_batch(F, K.data(), T, alpha, beta, rho, nu, obloj, o, n);
            }
            return out;
        },
        py::arg("F"), py::arg("K"), py::arg("T"), py::arg("alpha"),
        py::arg("beta"), py::arg("rho"), py::arg("nu"), py::arg("obloj") = true);

    m.def(
        "sabr_vol_partials",
        [](double F, const DArr& K, double T, double alpha, double beta,
           double rho, double nu, bool obloj) {
            const std::size_t n = check_1d(K, "K");
            DArr vol = new_like(n);
            DArr dF = new_like(n);
            DArr dalpha = new_like(n);
            DArr drho = new_like(n);
            DArr dnu = new_like(n);
            double* pv = vol.mutable_data();
            double* pF = dF.mutable_data();
            double* pa = dalpha.mutable_data();
            double* pr = drho.mutable_data();
            double* pn = dnu.mutable_data();
            {
                py::gil_scoped_release release;
                sabr_vol_partials_batch(F, K.data(), T, alpha, beta, rho, nu,
                                        obloj, pv, pF, pa, pr, pn, n);
            }
            py::dict out;
            out["vol"] = vol;
            out["dF"] = dF;
            out["dalpha"] = dalpha;
            out["drho"] = drho;
            out["dnu"] = dnu;
            return out;
        },
        py::arg("F"), py::arg("K"), py::arg("T"), py::arg("alpha"),
        py::arg("beta"), py::arg("rho"), py::arg("nu"), py::arg("obloj") = true);

    m.attr("SABR_ATM_BAND") = kSabrAtmBand;

    // ----------------------------------------------------------------------- QE
    m.def(
        "qe_simulate",
        [](double S0, double r, double q, double T, int n_steps,
           std::size_t n_paths, double kappa, double theta, double sigma_v,
           double rho, double v0, std::uint64_t seed, bool antithetic,
           bool martingale_correction, double psi_c, int n_threads) {
            QEConfig cfg{};
            cfg.S0 = S0;
            cfg.r = r;
            cfg.q = q;
            cfg.T = T;
            cfg.n_steps = n_steps;
            cfg.n_paths = n_paths;
            cfg.kappa = kappa;
            cfg.theta = theta;
            cfg.sigma_v = sigma_v;
            cfg.rho = rho;
            cfg.v0 = v0;
            cfg.seed = seed;
            cfg.antithetic = antithetic;
            cfg.martingale_correction = martingale_correction;
            cfg.psi_c = psi_c;
            cfg.n_threads = n_threads;
            if (n_steps < 1 || n_paths < 1) {
                throw std::invalid_argument("n_steps and n_paths must be positive");
            }
            const auto rows = static_cast<py::ssize_t>(n_paths);
            const auto cols = static_cast<py::ssize_t>(n_steps) + 1;
            py::array_t<double> S({rows, cols});
            py::array_t<double> v({rows, cols});
            double* ps = S.mutable_data();
            double* pv = v.mutable_data();
            {
                py::gil_scoped_release release;
                qe_simulate(cfg, ps, pv);
            }
            return py::make_tuple(S, v);
        },
        py::arg("S0"), py::arg("r"), py::arg("q"), py::arg("T"),
        py::arg("n_steps"), py::arg("n_paths"), py::arg("kappa"),
        py::arg("theta"), py::arg("sigma_v"), py::arg("rho"), py::arg("v0"),
        py::arg("seed") = 42, py::arg("antithetic") = true,
        py::arg("martingale_correction") = true, py::arg("psi_c") = 1.5,
        py::arg("n_threads") = 0);

    m.attr("__version__") = "0.1.0";
}

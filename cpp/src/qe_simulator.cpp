#include "qe_simulator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

namespace volengine {

namespace {

constexpr double kTwoPi = 6.28318530717958647692;

std::uint64_t splitmix64(std::uint64_t& x) noexcept {
    std::uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline std::uint64_t rotl(std::uint64_t x, int k) noexcept {
    return (x << k) | (x >> (64 - k));
}

struct StepConstants {
    double dt;
    double e;        // exp(-kappa dt)
    double K0;
    double K1;
    double K2;
    double K3;
    double K4;
    double A;        // K2 + K4 / 2
    double drift;    // (r - q) dt
};

struct Draws {
    double zv;
    double u;
    double zs;
};

// One QE step; returns the new variance and writes the new log spot.
inline double qe_step(const QEConfig& cfg, const StepConstants& c, double v,
                      double& log_s, const Draws& w) noexcept {
    const double kappa = cfg.kappa;
    const double theta = cfg.theta;
    const double s2v = cfg.sigma_v * cfg.sigma_v;
    const double m = theta + (v - theta) * c.e;
    const double s2 = v * s2v * c.e * (1.0 - c.e) / kappa +
                      theta * s2v * (1.0 - c.e) * (1.0 - c.e) / (2.0 * kappa);
    const double psi = s2 / (m * m);

    double v_next;
    double k0 = c.K0;
    if (psi <= cfg.psi_c) {
        const double inv = 2.0 / psi;
        const double b2 = inv - 1.0 + std::sqrt(inv) * std::sqrt(inv - 1.0);
        const double b = std::sqrt(b2);
        const double a = m / (1.0 + b2);
        v_next = a * (b + w.zv) * (b + w.zv);
        if (cfg.martingale_correction && c.A < 1.0 / (2.0 * a)) {
            const double one_m = 1.0 - 2.0 * c.A * a;
            k0 = -c.A * b2 * a / one_m + 0.5 * std::log(one_m) -
                 (c.K1 + 0.5 * c.K3) * v;
        }
    } else {
        const double p = (psi - 1.0) / (psi + 1.0);
        const double beta = (1.0 - p) / m;
        v_next = (w.u <= p) ? 0.0 : std::log((1.0 - p) / (1.0 - w.u)) / beta;
        if (cfg.martingale_correction && c.A < beta) {
            k0 = -std::log(p + beta * (1.0 - p) / (beta - c.A)) -
                 (c.K1 + 0.5 * c.K3) * v;
        }
    }
    const double var_term = std::max(c.K3 * v + c.K4 * v_next, 0.0);
    log_s += c.drift + k0 + c.K1 * v + c.K2 * v_next + std::sqrt(var_term) * w.zs;
    return v_next;
}

void simulate_pair_block(const QEConfig& cfg, const StepConstants& c,
                         std::size_t first_group, std::size_t last_group,
                         std::size_t group_size, double* S_out, double* v_out) {
    const int n_steps = cfg.n_steps;
    const std::size_t stride = static_cast<std::size_t>(n_steps) + 1;
    std::vector<Draws> draws(static_cast<std::size_t>(n_steps));
    const double log_s0 = std::log(cfg.S0);

    for (std::size_t g = first_group; g < last_group; ++g) {
        Xoshiro256 rng(cfg.seed * 0x100000001B3ULL + g);
        for (int t = 0; t < n_steps; ++t) {
            draws[t].zv = rng.normal();
            draws[t].u = rng.uniform();
            draws[t].zs = rng.normal();
        }
        for (std::size_t member = 0; member < group_size; ++member) {
            const std::size_t path = g * group_size + member;
            if (path >= cfg.n_paths) {
                break;
            }
            const bool flip = (member == 1);
            double* S_row = S_out + path * stride;
            double* v_row = v_out + path * stride;
            double v = cfg.v0;
            double log_s = log_s0;
            S_row[0] = cfg.S0;
            v_row[0] = v;
            for (int t = 0; t < n_steps; ++t) {
                Draws w = draws[t];
                if (flip) {
                    w.zv = -w.zv;
                    w.u = 1.0 - w.u;
                    w.zs = -w.zs;
                }
                v = qe_step(cfg, c, v, log_s, w);
                S_row[t + 1] = std::exp(log_s);
                v_row[t + 1] = v;
            }
        }
    }
}

}  // namespace

Xoshiro256::Xoshiro256(std::uint64_t seed) noexcept {
    std::uint64_t x = seed;
    for (auto& s : s_) {
        s = splitmix64(x);
    }
}

std::uint64_t Xoshiro256::next() noexcept {
    const std::uint64_t result = rotl(s_[1] * 5, 7) * 9;
    const std::uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return result;
}

double Xoshiro256::uniform() noexcept {
    // 53 random bits mapped to the open interval (0, 1).
    return (static_cast<double>(next() >> 11) + 0.5) * 0x1.0p-53;
}

double Xoshiro256::normal() noexcept {
    if (has_spare_) {
        has_spare_ = false;
        return spare_;
    }
    const double u1 = uniform();
    const double u2 = uniform();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double ang = kTwoPi * u2;
    spare_ = r * std::sin(ang);
    has_spare_ = true;
    return r * std::cos(ang);
}

void qe_simulate(const QEConfig& cfg, double* S_out, double* v_out) {
    if (!(cfg.S0 > 0.0) || !(cfg.T > 0.0) || cfg.n_steps < 1 ||
        cfg.n_paths < 1 || !(cfg.kappa > 0.0) || !(cfg.theta > 0.0) ||
        !(cfg.sigma_v > 0.0) || !(cfg.v0 >= 0.0) || !(cfg.rho > -1.0) ||
        !(cfg.rho < 1.0) || !(cfg.psi_c >= 1.0 && cfg.psi_c <= 2.0)) {
        throw std::invalid_argument("qe_simulate: invalid model or grid parameters");
    }

    StepConstants c{};
    c.dt = cfg.T / cfg.n_steps;
    c.e = std::exp(-cfg.kappa * c.dt);
    const double g1 = 0.5;
    const double g2 = 0.5;
    const double kr = cfg.kappa * cfg.rho / cfg.sigma_v;
    c.K0 = -cfg.rho * cfg.kappa * cfg.theta * c.dt / cfg.sigma_v;
    c.K1 = g1 * c.dt * (kr - 0.5) - cfg.rho / cfg.sigma_v;
    c.K2 = g2 * c.dt * (kr - 0.5) + cfg.rho / cfg.sigma_v;
    c.K3 = g1 * c.dt * (1.0 - cfg.rho * cfg.rho);
    c.K4 = g2 * c.dt * (1.0 - cfg.rho * cfg.rho);
    c.A = c.K2 + 0.5 * c.K4;
    c.drift = (cfg.r - cfg.q) * c.dt;

    const std::size_t group_size = cfg.antithetic ? 2 : 1;
    const std::size_t n_groups = (cfg.n_paths + group_size - 1) / group_size;

    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    std::size_t n_threads =
        cfg.n_threads > 0 ? static_cast<std::size_t>(cfg.n_threads) : hw;
    n_threads = std::max<std::size_t>(1, std::min(n_threads, n_groups));

    if (n_threads == 1) {
        simulate_pair_block(cfg, c, 0, n_groups, group_size, S_out, v_out);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    const std::size_t chunk = (n_groups + n_threads - 1) / n_threads;
    for (std::size_t t = 0; t < n_threads; ++t) {
        const std::size_t first = t * chunk;
        const std::size_t last = std::min(n_groups, first + chunk);
        if (first >= last) break;
        workers.emplace_back(simulate_pair_block, std::cref(cfg), std::cref(c),
                             first, last, group_size, S_out, v_out);
    }
    for (auto& w : workers) {
        w.join();
    }
}

}  // namespace volengine

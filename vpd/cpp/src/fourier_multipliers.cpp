#include "fourier_multipliers.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
constexpr double INF = std::numeric_limits<double>::infinity();

void require(bool ok, const char* name, const char* rule) {
    if (!ok) throw std::invalid_argument(std::string(name) + " requires " + rule);
}

bool finite_nonneg(double x) { return std::isfinite(x) && x >= 0.0; }
bool finite_pos(double x) { return std::isfinite(x) && x > 0.0; }
}

HeatMultiplier::HeatMultiplier(double t) : t_(t) {
    require(finite_nonneg(t), "HeatMultiplier", "finite t >= 0");
}

double HeatMultiplier::log_value(double lambda) const {
    return -t_ * lambda;
}

double HeatMultiplier::dlog_value(double) const {
    return -t_;
}

double HeatMultiplier::log_bound() const {
    return 0.0;
}

BandpassMultiplier::BandpassMultiplier(double t, double s) : t_(t), s_(s) {
    require(finite_nonneg(t) && finite_pos(s), "BandpassMultiplier", "finite t >= 0 and s > 0");
}

double BandpassMultiplier::log_value(double lambda) const {
    if (lambda <= 0.0) return -INF;
    return -t_ * lambda + std::log(-std::expm1(-s_ * lambda));
}

double BandpassMultiplier::dlog_value(double lambda) const {
    if (lambda <= 0.0) return INF;
    return -t_ + s_ / std::expm1(s_ * lambda);
}

double BandpassMultiplier::log_bound() const {
    if (t_ <= 0.0) return 0.0;
    return log_value(std::log1p(s_ / t_) / s_);
}

SobolevMultiplier::SobolevMultiplier(double t, double s) : t_(t), s_(s) {
    require(finite_nonneg(t) && std::isfinite(s), "SobolevMultiplier", "finite t >= 0 and finite s");
}

double SobolevMultiplier::log_value(double lambda) const {
    if (lambda <= 0.0) return s_ > 0.0 ? INF : (s_ == 0.0 ? 0.0 : -INF);
    return -s_ * std::log(lambda) - t_ * lambda;
}

double SobolevMultiplier::dlog_value(double lambda) const {
    if (lambda <= 0.0) return s_ > 0.0 ? -INF : -t_;
    return -s_ / lambda - t_;
}

double SobolevMultiplier::log_bound() const {
    if (s_ > 0.0) return INF;
    if (s_ == 0.0) return 0.0;
    return t_ > 0.0 ? log_value(-s_ / t_) : INF;
}

MaternMultiplier::MaternMultiplier(double a, double p) : a_(a), p_(p) {
    require(finite_nonneg(a) && finite_nonneg(p), "MaternMultiplier", "finite a >= 0 and p >= 0");
}

double MaternMultiplier::log_value(double lambda) const {
    return -p_ * std::log1p(a_ * lambda);
}

double MaternMultiplier::dlog_value(double lambda) const {
    return -p_ * a_ / (1.0 + a_ * lambda);
}

double MaternMultiplier::log_bound() const {
    return 0.0;
}

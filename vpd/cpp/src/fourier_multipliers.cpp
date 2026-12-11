#include "fourier_multipliers.hpp"

namespace {
constexpr double INF = std::numeric_limits<double>::infinity();
}

HeatMultiplier::HeatMultiplier(double t) : t_(t) {}

double HeatMultiplier::log_value(double lambda) const {
    return -t_ * lambda;
}

double HeatMultiplier::dlog_value(double) const {
    return -t_;
}

double HeatMultiplier::log_bound() const {
    return t_ >= 0.0 ? 0.0 : INF;
}

BandpassMultiplier::BandpassMultiplier(double t, double s) : t_(t), s_(s) {}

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

SobolevMultiplier::SobolevMultiplier(double t, double s) : t_(t), s_(s) {}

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
    if (s_ == 0.0) return t_ >= 0.0 ? 0.0 : INF;
    return t_ > 0.0 ? log_value(-s_ / t_) : INF;
}

MaternMultiplier::MaternMultiplier(double a, double p) : a_(a), p_(p) {}

double MaternMultiplier::log_value(double lambda) const {
    return -p_ * std::log1p(a_ * lambda);
}

double MaternMultiplier::dlog_value(double lambda) const {
    return -p_ * a_ / (1.0 + a_ * lambda);
}

double MaternMultiplier::log_bound() const {
    return (a_ >= 0.0 && p_ >= 0.0) ? 0.0 : INF;
}

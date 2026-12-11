#include "vpd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

VPD::VPD(std::shared_ptr<Heat_Kernel> kernel, bool normalize) : kernel(std::move(kernel)), normalize(normalize) {}

std::vector<double> VPD::pd_diff(const PersistenceDiagram& pd1, const PersistenceDiagram& pd2) const {
    std::vector<double> vpd1 = pd_to_vpd(pd1);
    const std::vector<double> vpd2 = pd_to_vpd(pd2);

    for (std::size_t i = 0; i < vpd1.size(); ++i) {
        vpd1[i] -= vpd2[i];
    }
    return vpd1;
}

std::vector<double> VPD::pd_to_vpd(const PersistenceDiagram& pd) const {
    const int64_t D = this->kernel->dim;
    const int64_t P = this->kernel->points_per_axis();
    const double resolution = this->kernel->resolution;
    const bool one_dim = (this->kernel->n == 1);
    const double y_max = one_dim ? static_cast<double>(P) : static_cast<double>(P - 1);

    std::vector<double> vpd(static_cast<std::size_t>(D), 0.0);
    if (pd.empty()) {
        return vpd;
    }

    double grounded = 0.0;
    
    auto deposit = [&](int64_t x, int64_t y, double w) {
        if (w <= 0.0) return;
        if (x == y) {
            grounded += w;
            return;
        }
        const int64_t idx = one_dim ? (y - 1) : (y * (y - 1) / 2 + x);
        vpd[static_cast<std::size_t>(idx)] += w;
    };

    for (const auto& point : pd) {
        const double birth = one_dim ? 0.0 : point[0];
        const double death = point[1];
        if (!std::isfinite(birth) || !std::isfinite(death) || birth < 0.0 || death < birth || death * resolution > y_max) {
            throw std::invalid_argument(
                "point (" + std::to_string(point[0]) + ", " + std::to_string(point[1]) +
                ") outside lattice domain 0 <= birth <= death <= " + std::to_string(y_max / resolution));
        }

        const double gx = birth * resolution;
        const double gy = death * resolution;
        const auto x0 = static_cast<int64_t>(std::floor(gx));
        const auto y0 = static_cast<int64_t>(std::floor(gy));
        const double fx = gx - static_cast<double>(x0);
        const double fy = gy - static_cast<double>(y0);

        if (one_dim) {
            deposit(0, y0, 1.0 - fy);
            deposit(0, y0 + 1, fy);
        } else if (fy >= fx) {
            deposit(x0    , y0    , 1.0 - fy);
            deposit(x0    , y0 + 1, fy - fx);
            deposit(x0 + 1, y0 + 1, fx);
        } else {
            deposit(x0,     y0,     1.0 - fx);
            deposit(x0 + 1, y0,     fx - fy);
            deposit(x0 + 1, y0 + 1, fy);
        }
    }

    double total = grounded;
    for (double v : vpd) {
        total += v;
    }
    const auto n_points = static_cast<double>(pd.size());
    if (std::abs(total - n_points) >= 1e-6 * std::max(1.0, n_points)) {
        throw std::runtime_error("mass leak: partition of unity violated");
    }

    if (this->normalize) {
        for (double& v : vpd) {
            v /= n_points;
        }
    }

    return vpd;
}

std::vector<double> VPD::vpd_loss_vector_(const PersistenceDiagram& pd1, const PersistenceDiagram& pd2, bool subtract_zero_embedding) const {
    const std::vector<double> difference_vpd = pd_diff(pd1, pd2);

    const auto R = static_cast<std::size_t>(this->kernel->R);
    const auto dim = static_cast<std::size_t>(this->kernel->dim);
    const std::vector<double>& thetas = this->kernel->thetas;
    if (thetas.size() != R * dim) {
        throw std::runtime_error(
            "kernel thetas have size " + std::to_string(thetas.size()) +
            ", expected R * dim = " + std::to_string(R * dim) + " (has the kernel been built?)");
    }

    const double scale = std::sqrt(1.0 / static_cast<double>(R));
    const double offset = subtract_zero_embedding ? 1.0 : 0.0;

    // Output is interleaved: [cos_0, sin_0, cos_1, sin_1, ...]
    std::vector<double> vpd_loss_vector(2 * R);
    for (std::size_t r = 0; r < R; ++r) {
        // \langle \alpha, \theta^{(r)} \rangle, with thetas stored row-major as [R, dim]
        const double* theta_r = thetas.data() + r * dim;
        double dot = 0.0;
        for (std::size_t j = 0; j < dim; ++j) {
            dot += theta_r[j] * difference_vpd[j];
        }
        vpd_loss_vector[2 * r]     = scale * (std::cos(dot) - offset);
        vpd_loss_vector[2 * r + 1] = scale * std::sin(dot);
    }

    return vpd_loss_vector;
}

double VPD::vpd_loss(const PersistenceDiagram& pd1, const PersistenceDiagram& pd2) const {
    const std::vector<double> vpd_loss_vector = vpd_loss_vector_(pd1, pd2, true);
    double loss = 0.0;
    for (double v : vpd_loss_vector) {
        loss += v * v;
    }
    return loss;
}

std::vector<double> VPD::get_vpd(const PersistenceDiagram& pd) const {
    return pd_to_vpd(pd);
}

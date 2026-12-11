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

    std::vector<double> vpd(static_cast<std::size_t>(D), 0.0);
    if (pd.empty()) {
        return vpd;
    }

    // Maps a lattice point (xi, yi) to its index in the flattened upper-triangular grid.
    auto tri = [&](int64_t xi, int64_t yi) -> int64_t {
        const int64_t yl = std::clamp<int64_t>(yi, 1, P - 1);
        const int64_t xl = std::min(std::clamp<int64_t>(xi, 0, P - 2), yl - 1);
        const int64_t idx = one_dim ? (yl - 1) : (yl * (yl - 1) / 2 + xl);
        return std::clamp<int64_t>(idx, 0, D - 1);
    };

    for (const auto& point : pd) {
        const double gx = point[0] * resolution;
        const double gy = point[1] * resolution;

        const double x0f = std::floor(gx);
        const double y0f = std::floor(gy);
        const double fx = gx - x0f;
        const double fy = gy - y0f;
        const auto x0 = static_cast<int64_t>(x0f);
        const auto y0 = static_cast<int64_t>(y0f);

        if (one_dim) {
            vpd[tri(x0, y0)]     += (1 - fy);
            vpd[tri(x0, y0 + 1)] += fy;
        } else {
            vpd[tri(x0,     y0)]     += (1 - fx) * (1 - fy);
            vpd[tri(x0 + 1, y0)]     +=      fx  * (1 - fy);
            vpd[tri(x0,     y0 + 1)] += (1 - fx) *      fy;
            vpd[tri(x0 + 1, y0 + 1)] +=      fx  *      fy;
        }
    }

    double total = 0.0;
    for (double v : vpd) {
        total += v;
    }
    const auto n_points = static_cast<double>(pd.size());
    if (std::abs(total - n_points) >= 1e-6) {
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

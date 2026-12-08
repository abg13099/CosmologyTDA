#pragma once

#include <array>
#include <memory>
#include <vector>

#include "heat_kernel.hpp"

// A persistence diagram: one (birth, death) pair per point.
using PersistenceDiagram = std::vector<std::array<double, 2>>;

class VPD {
private:
    std::shared_ptr<Heat_Kernel> kernel;
    bool normalize;

    std::vector<double> pd_diff(const PersistenceDiagram& pd1, const PersistenceDiagram& pd2) const;
    std::vector<double> pd_to_vpd(const PersistenceDiagram& pd) const;

public:
    explicit VPD(std::shared_ptr<Heat_Kernel> kernel, bool normalize = false);

    /**
     * @brief Computes the loss between two persistence diagrams
     *
     * This function computes the VPD algebraic distance loss between two persistence diagrams.
     *
     * @param[in] pd1 The first persistence diagram.
     * @param[in] pd2 The second persistence diagram.
     * @param[in] subtract_zero_embedding Whether to subtract the zero embedding from the cosine values.
     *
     * @return A vector of length 2R holding interleaved (cos, sin) features for each sampled theta.
    */
    std::vector<double> vpd_loss_vector_(const PersistenceDiagram& pd1, const PersistenceDiagram& pd2, bool subtract_zero_embedding = false) const;

    /**
     * @brief Computes the vpd loss between two persistence diagrams.
     *
     * @param[in] pd1 The first persistence diagram.
     * @param[in] pd2 The second persistence diagram.
     *
     * @return The VPD algebraic distance loss between the two persistence diagrams.
    */
    double vpd_loss(const PersistenceDiagram& pd1, const PersistenceDiagram& pd2) const;

    /**
     * @brief Computes the VPD representation of a persistence diagram.
     *
     * This function returns a VPD vector representing the persistence diagram.
     *
     * @param[in] pd The first persistence diagram.
     *
     * @return The VPD vector representing the persistence diagram.
    */
    std::vector<double> get_vpd(const PersistenceDiagram& pd) const;

    const std::vector<double>& get_thetas() const { return kernel->thetas; }
    const std::vector<double>& get_weights() const { return kernel->weights; }
    std::shared_ptr<Heat_Kernel> get_kernel() const { return kernel; }
};

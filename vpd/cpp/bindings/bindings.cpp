#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "heat_kernel.hpp"
#include "sampling_method.hpp"
#include "random_sampling.hpp"
#include "rejection_sampling.hpp"
#include "metropolis_hastings_sampling.hpp"
#include "mala_sampling.hpp"
#include "graph_representation.hpp"
#include "complete_graph.hpp"
#include "lattice_graph.hpp"
#include "vpd.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_cpp, m) {
  py::enum_<Graph_Representation_Type>(m, "Graph_Representation")
    .value("COMPLETE", Graph_Representation_Type::COMPLETE)
    .value("LATTICE", Graph_Representation_Type::LATTICE);
  py::class_<Heat_Kernel, std::shared_ptr<Heat_Kernel>>(m, "Heat_Kernel")

    .def(py::init<int, int, double, int>(),
        py::arg("n"),
        py::arg("axis_dim"),
        py::arg("resolution"),
        py::arg("R"))
    .def(py::init<int, int, double, int, const std::vector<double>&, const std::vector<double>&>(),
        py::arg("n"),
        py::arg("axis_dim"),
        py::arg("resolution"),
        py::arg("R"),
        py::arg("thetas"),
        py::arg("weights"))
    .def_readonly("dim", &Heat_Kernel::dim)
    .def_readonly("n", &Heat_Kernel::n)
    .def_readonly("axis_dim", &Heat_Kernel::axis_dim)
    .def_readonly("resolution", &Heat_Kernel::resolution)
    .def_readonly("thetas", &Heat_Kernel::thetas)
    .def_readonly("weights", &Heat_Kernel::weights);

  py::class_<FourierMultiplier, std::shared_ptr<FourierMultiplier>>(m, "FourierMultiplier")
    .def("log_value", &FourierMultiplier::log_value, py::arg("lam"))
    .def("dlog_value", &FourierMultiplier::dlog_value, py::arg("lam"))
    .def("log_bound", &FourierMultiplier::log_bound);

  py::class_<HeatMultiplier, FourierMultiplier, std::shared_ptr<HeatMultiplier>>(m, "HeatMultiplier")
    .def(py::init<double>(), py::arg("t"));

  py::class_<BandpassMultiplier, FourierMultiplier, std::shared_ptr<BandpassMultiplier>>(m, "BandpassMultiplier")
    .def(py::init<double, double>(), py::arg("t"), py::arg("s"));

  py::class_<SobolevMultiplier, FourierMultiplier, std::shared_ptr<SobolevMultiplier>>(m, "SobolevMultiplier")
    .def(py::init<double, double>(), py::arg("t"), py::arg("s"));

  py::class_<MaternMultiplier, FourierMultiplier, std::shared_ptr<MaternMultiplier>>(m, "MaternMultiplier")
    .def(py::init<double, double>(), py::arg("a"), py::arg("p"));

  py::class_<SamplingMethod, std::shared_ptr<SamplingMethod>>(m, "SamplingMethod")
    .def("init", &SamplingMethod::init,
        py::arg("kernel"),
        py::arg("multiplier"),
        py::arg("normalized_lambdas") = true,
        py::arg("seed") = 42,
        py::arg("graph_representation_type") = Graph_Representation_Type::LATTICE)
    .def("build", &SamplingMethod::build, py::call_guard<py::gil_scoped_release>())
    .def_property_readonly("completed_ops", &SamplingMethod::completed_ops)
    .def_property_readonly("total_ops", &SamplingMethod::total_ops)
    .def_property_readonly("weights_completed", &SamplingMethod::weights_completed)
    .def_property_readonly("total_weights", &SamplingMethod::total_weights)
    .def("progress_postfix", &SamplingMethod::progress_postfix);

  py::class_<RandomSampling, SamplingMethod, std::shared_ptr<RandomSampling>>(m, "RandomSamplingKernel")
      .def(py::init<>());

  py::class_<RejectionSampling, SamplingMethod, std::shared_ptr<RejectionSampling>>(m, "RejectionSamplingKernel")
    .def(py::init<>())
    .def_property_readonly("attempts_completed", &RejectionSampling::attempts_completed)
    .def_property_readonly("acceptance_rate", &RejectionSampling::acceptance_rate);

  py::class_<MetropolisHastingsSampling, SamplingMethod, std::shared_ptr<MetropolisHastingsSampling>>(m, "MetropolisHastingsSamplingKernel")
    .def(py::init<double, int, int>(),
        py::arg("sigma"),
        py::arg("burn_in"),
        py::arg("thinning"));

  py::class_<MALASampling, SamplingMethod, std::shared_ptr<MALASampling>>(m, "MALASamplingKernel")
    .def(py::init<double, int, int, bool>(),
        py::arg("sigma"),
        py::arg("burn_in"),
        py::arg("thinning"),
        py::arg("tune_sigma"));

  py::class_<VPD>(m, "VPD")
    .def(py::init<std::shared_ptr<Heat_Kernel>, bool>(), py::arg("kernel"), py::arg("normalize") = false)
    .def("vpd_loss_vector", &VPD::vpd_loss_vector_,
        py::arg("pd1"),
        py::arg("pd2"),
        py::arg("subtract_zero_embedding") = false)
    .def("vpd_loss", &VPD::vpd_loss,
        py::arg("pd1"),
        py::arg("pd2"))
    .def("get_vpd", &VPD::get_vpd,
        py::arg("pd"))
    .def_property_readonly("thetas", &VPD::get_thetas)
    .def_property_readonly("weights", &VPD::get_weights)
    .def_property_readonly("kernel", &VPD::get_kernel);
}

cmake_minimum_required(VERSION 3.18)
project(vpd LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(VPD_WITH_OPENMP "Build with OpenMP" ON)

# Core C++ library (no Python dependency), usable on its own for C++ tests.
add_library(vpd_core STATIC
  cpp/src/heat_kernel.cpp
  cpp/src/fourier_multipliers.cpp
  cpp/src/vpd.cpp
  cpp/src/graph_representations/graph_representation.cpp
  cpp/src/graph_representations/complete_graph.cpp
  cpp/src/graph_representations/lattice_graph.cpp
  cpp/src/sampling/sampling_method.cpp
  cpp/src/sampling/metropolis_hastings_sampling.cpp
  cpp/src/sampling/mala_sampling.cpp
  cpp/src/sampling/random_sampling.cpp
  cpp/src/sampling/rejection_sampling.cpp
)
target_include_directories(vpd_core PUBLIC
  cpp/include
  cpp/src/sampling
  cpp/src/graph_representations
)
set_target_properties(vpd_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(VPD_WITH_OPENMP)
  find_package(OpenMP REQUIRED)
  target_link_libraries(vpd_core PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(vpd_core PUBLIC VPD_WITH_OPENMP)
endif()

# Python extension: only built when driven by scikit-build-core (pip install).
if(SKBUILD)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_cpp cpp/bindings/bindings.cpp)
  target_link_libraries(_cpp PRIVATE vpd_core)
  install(TARGETS _cpp LIBRARY DESTINATION vpd)
endif()

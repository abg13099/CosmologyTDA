from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

import os

USE_OPENMP = True

cwd = os.getcwd()
include_dir = os.path.join(cwd, "src", "include")
sampling_dir = os.path.join(cwd, "src", "sampling")
graph_representations_dir = os.path.join(cwd, "src", "graph_representations")

sources = [
    os.path.join("src", "heat_kernel.cpp"),
    os.path.join("src", "graph_representations", "graph_representation.cpp"),
    os.path.join("src", "graph_representations", "complete_graph.cpp"),
    os.path.join("src", "graph_representations", "lattice_graph.cpp"),
    os.path.join("src", "sampling", "sampling_method.cpp"),
    os.path.join("src", "sampling", "metropolis_hastings_sampling.cpp"),
    os.path.join("src", "sampling", "mala_sampling.cpp"),
    os.path.join("src", "sampling", "random_sampling.cpp"),
    os.path.join("src", "sampling", "rejection_sampling.cpp"),
    os.path.join("src", "vpd.cpp"),
    os.path.join("src", "bindings.cpp"),
]

include_dirs = [include_dir, sampling_dir, graph_representations_dir]

if os.name == "nt":
    cxx_args = ["/O2"]
else:
    cxx_args = ["-O3"]

extra_link_args = []
define_macros = []
if USE_OPENMP:
    if os.name == "nt":
        cxx_args += ["/openmp", "/openmp:experimental"]
    else:
        cxx_args.append("-fopenmp")
        extra_link_args.append("-fopenmp")
    define_macros.append(("VPD_WITH_OPENMP", None))

ext_module = Pybind11Extension(
    name="vpd._cpp",
    sources=sources,
    include_dirs=include_dirs,
    cxx_std=20,
    extra_compile_args=cxx_args,
    extra_link_args=extra_link_args,
    define_macros=define_macros,
)

setup(
    name="vpd",
    version="0.1.0",
    packages=["vpd"],
    package_dir={"vpd": "."},
    ext_modules=[ext_module],
    cmdclass={"build_ext": build_ext},
)

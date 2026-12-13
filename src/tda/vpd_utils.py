from dataclasses import asdict
from functools import partial

import numpy as np

from config import LatticeConfig, VPDConfig
from tda import Diagram
from utils import caching
from utils.progress import build_with_progress


def _params(part) -> str:
    fields = {k: v for k, v in asdict(part).items() if k != "kind"}
    inner = ", ".join(f"{k}={v}" for k, v in fields.items())
    return f"{part.kind}({inner})" if inner else part.kind


def summarize(cfg: VPDConfig) -> str:
    k = cfg.kernel
    return (
        f"n={k.n}, R={k.R}, axis_dim={k.axis_dim}, res={k.resolution}, "
        f"multiplier={_params(cfg.multiplier)}, graph={cfg.graph.kind}, "
        f"sampler={_params(cfg.sampler)}, seed={cfg.seed}"
    )


def sample_kernel(cfg: VPDConfig, *, show_progress: bool = True):
    kernel = cfg.kernel.build()
    sampler = cfg.sampler.build()
    sampler.init(
        kernel,
        cfg.multiplier.build(),
        normalized_lambdas=cfg.graph.normalized_lambdas,
        seed=cfg.seed,
        graph_representation_type=cfg.graph.build(),
        anchor_weight=cfg.graph.anchor_weight,
    )
    if show_progress:
        return build_with_progress(sampler, config_line=f"Building heat kernel: {summarize(cfg)}")
    return sampler.build()


def get_kernel(cfg: VPDConfig, *, use_cache: bool = True, show_progress: bool = True):
    return caching.get_or_compute(
        cfg, partial(sample_kernel, show_progress=show_progress), use_cache=use_cache
    )

def lattice_extent(kernel) -> float:
    ppa = kernel.ppa
    return (ppa - 1 if kernel.n == 2 else ppa) / kernel.resolution

def to_lattice(dgm: Diagram, dim: int, cfg: LatticeConfig, kernel) -> np.ndarray:
    pairs = dgm.finite(dim)
    if cfg.essential == "cap":
        capped = dgm.essential(dim).copy()
        capped[:, 1] = cfg.t_min
        pairs = np.vstack([pairs, capped])

    extent = lattice_extent(kernel)
    lattice_pairs = (cfg.t_max - pairs) / (cfg.t_max - cfg.t_min) * extent

    outside = ((lattice_pairs < 0.0) | (lattice_pairs > extent)).any(axis=1)
    if outside.any():
        if cfg.out_of_range == "raise":
            raise ValueError(f"{outside.sum()} points outside [{cfg.t_min}, {cfg.t_max}]")
        lattice_pairs = np.clip(lattice_pairs, 0.0, extent)

    return lattice_pairs

def diagram_to_vector(
    dgm: Diagram,
    lattice_cfg: LatticeConfig,
    vpd,
    dim: int
) -> np.ndarray:
    return vpd.get_vpd(to_lattice(dgm, dim, lattice_cfg, vpd.kernel).tolist())

def diagram_to_vectors(
    dgm: Diagram,
    lattice_cfg: LatticeConfig,
    vpd_kernel,
    dims: tuple[int, ...] = (0,1),
) -> np.ndarray:
    return np.concatenate([
            np.asarray(diagram_to_vector(dgm, lattice_cfg, vpd_kernel, dim))
            for dim in dims
        ])

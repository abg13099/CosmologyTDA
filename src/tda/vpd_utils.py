from dataclasses import asdict
from functools import partial

from config import VPDConfig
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

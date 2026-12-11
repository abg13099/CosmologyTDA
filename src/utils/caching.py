import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np

from config import DATA_DIR, VPDConfig

CACHE_DIR = DATA_DIR / "cache" / "vpd"

CACHE_VERSION = 1

_EXCLUDED_FIELDS = ("normalize",)


def _key_payload(cfg: VPDConfig) -> dict:
    payload = asdict(cfg)
    for name in _EXCLUDED_FIELDS:
        payload.pop(name, None)
    payload["_cache_version"] = CACHE_VERSION
    return payload


def config_key(cfg: VPDConfig) -> str:
    blob = json.dumps(_key_payload(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cache_path(cfg: VPDConfig, cache_dir: Path | None = None) -> Path:
    name = (
        f"kernel_n{cfg.kernel.n}_R{cfg.kernel.R}"
        f"_{cfg.sampler.kind}_{cfg.multiplier.kind}_{cfg.graph.kind}"
        f"_{config_key(cfg)}.npz"
    )
    return Path(cache_dir or CACHE_DIR) / name


def save_kernel(cfg: VPDConfig, kernel, cache_dir: Path | None = None) -> Path:
    path = cache_path(cfg, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:  
        np.savez(
            f,
            thetas=np.asarray(kernel.thetas, dtype=np.float64),
            weights=np.asarray(kernel.weights, dtype=np.float64),
            config=json.dumps(_key_payload(cfg), sort_keys=True),
        )
    os.replace(tmp, path)  
    return path


def load_kernel(cfg: VPDConfig, cache_dir: Path | None = None):
    path = cache_path(cfg, cache_dir)
    if not path.exists():
        return None
    from vpd import Heat_Kernel

    with np.load(path) as data:
        stored = json.loads(str(data["config"]))
        thetas = data["thetas"].tolist()
        weights = data["weights"].tolist()
    if stored != json.loads(json.dumps(_key_payload(cfg))):
        raise ValueError(f"Kernel cache config mismatch in {path}")
    k = cfg.kernel
    return Heat_Kernel(k.n, k.axis_dim, k.resolution, k.R, thetas, weights)


def get_or_compute(
    cfg: VPDConfig,
    compute: Callable[[VPDConfig], object],
    *,
    use_cache: bool = True,
    cache_dir: Path | None = None,
):
    if use_cache:
        kernel = load_kernel(cfg, cache_dir)
        if kernel is not None:
            return kernel
    kernel = compute(cfg)
    if use_cache:
        save_kernel(cfg, kernel, cache_dir)
    return kernel

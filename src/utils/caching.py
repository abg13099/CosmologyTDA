import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np

from config import DATA_DIR, VPDConfig

CACHE_DIR = DATA_DIR / "cache" / "vpd"

CACHE_VERSION = 2

_EXCLUDED_FIELDS = ("normalize",)


def config_payload(cfg, version: int, exclude: tuple[str, ...] = ()) -> dict:
    payload = {k: v for k, v in asdict(cfg).items() if k not in exclude}
    payload["_cache_version"] = version
    return json.loads(json.dumps(payload, sort_keys=True))


def _key_payload(cfg: VPDConfig) -> dict:
    return config_payload(cfg, CACHE_VERSION, exclude=_EXCLUDED_FIELDS)


def payload_key(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def config_key(cfg: VPDConfig) -> str:
    return payload_key(_key_payload(cfg))


def save_npz(path: Path, arrays: dict[str, np.ndarray], payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, config=json.dumps(payload, sort_keys=True), **arrays)
    os.replace(tmp, path)
    return path


def load_npz(path: Path, payload: dict) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path) as data:
        if json.loads(str(data["config"])) != payload:
            raise ValueError(f"cache config mismatch in {path}")
        return {k: data[k] for k in data.files if k != "config"}


def cached_arrays(
    path: Path,
    payload: dict,
    compute: Callable[[], dict[str, np.ndarray]],
    *,
    use_cache: bool = True,
) -> dict[str, np.ndarray]:
    if use_cache:
        arrays = load_npz(path, payload)
        if arrays is not None:
            return arrays
    arrays = compute()
    if use_cache:
        save_npz(path, arrays, payload)
    return arrays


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

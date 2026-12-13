import numpy as np
from scipy.special import logsumexp

from config import FieldConfig, MixingConfig
from cosmology.preprocessing.spherical import to_field


def map_mix(nbody_map: np.ndarray, hydro_map: np.ndarray, cfg: MixingConfig) -> np.ndarray:
    if nbody_map.shape != hydro_map.shape:
        raise ValueError(f"shape mismatch: {nbody_map.shape} vs {hydro_map.shape}")
    return (1.0 - cfg.alpha) * nbody_map + cfg.alpha * hydro_map

def normalize(x: np.ndarray, cfg: FieldConfig) -> np.ndarray:
    if cfg.space == "linear":
        return x - x.mean()
    if cfg.space == "log":
        return x - (logsumexp(x) - np.log(x.size))
    raise ValueError("space invalid")


def inject_shells(
    nbody_shells: dict[tuple[float, float], np.ndarray],
    hydro_shells: dict[tuple[float, float], np.ndarray],
    mix_cfg: MixingConfig,
    field_cfg: FieldConfig,
) -> dict[tuple[float, float], np.ndarray]:
    if nbody_shells.keys() != hydro_shells.keys():
        raise ValueError("twins have different shell edges")
    return {
        edge: normalize(
            map_mix(to_field(nbody_shells[edge], field_cfg), to_field(hydro_shells[edge], field_cfg), mix_cfg),
            field_cfg,
        )
        for edge in nbody_shells
    }

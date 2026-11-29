from dataclasses import dataclass

import gudhi as gd
import numpy as np

from config import PersistenceConfig 
from tda.triangulation import Triangulation

@dataclass(frozen=True, eq=False)
class Diagram:
    pairs: dict[int, np.ndarray]
    from_mask: dict[int, np.ndarray]          

def compute_persistence(values: np.ndarray, tri: Triangulation, cfg: PersistenceConfig, mask: np.ndarray):
    values = _validate_values(values, tri, cfg, mask)
    sign = -1.0 if cfg.direction == "superlevel" else 1.0
    f = sign * values                                          

    st = gd.SimplexTree()
    st.insert_batch(np.arange(tri.n_vertices)[None, :], f)
    st.insert_batch(tri.edges.T, np.maximum(f[tri.edges[:, 0]], f[tri.edges[:, 1]]))
    st.insert_batch(tri.triangles.T, f[tri.triangles].max(axis=1))
    st.persistence(homology_coeff_field=cfg.coeff_field, persistence_dim_max=True)

    pairs = {k: sign * st.persistence_intervals_in_dimension(k) for k in (0, 1, 2)}
    from_mask = {k: (p[:, 0] == cfg.sentinel) if cfg.mask_mode == "sentinel"
                 else np.zeros(len(p), bool) for k, p in pairs.items()}
    return Diagram(pairs, from_mask)


def _validate_values(values, tri, cfg, mask) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (tri.n_vertices,):
        raise ValueError(f"values shape {v.shape} != ({tri.n_vertices},)")
    if not np.all(np.isfinite(v)):
        raise ValueError("values contain NaN/inf")
    if cfg.mask_mode == "none":
        return v
    if mask is None or mask.shape != v.shape:
        raise ValueError("masking mode needs a boolean mask of the same shape")
    if cfg.sentinel <= v[mask].max():
        raise ValueError("sentinel must exceed every unmasked value")
    return np.where(mask, v, cfg.sentinel)

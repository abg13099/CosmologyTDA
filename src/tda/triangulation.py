from dataclasses import dataclass
from functools import lru_cache

import healpy as hp
import numpy as np
from scipy.spatial import ConvexHull

from config import TriangulationConfig

@dataclass(frozen=True, eq=False)
class Triangulation:
    nside: int
    n_vertices: int
    edges: np.ndarray
    triangles: np.ndarray

@lru_cache(maxsize=None)
def get(cfg: TriangulationConfig) -> Triangulation:
    return build(cfg)

def build(cfg: TriangulationConfig) -> Triangulation:
    n_vertices, triangles = _convex_hull_triangles(cfg.nside)
    edges, counts = _edges_from_triangles(triangles, n_vertices)
    validate(n_vertices, edges, triangles, counts)
    for a in (edges, triangles):
        a.setflags(write=False)
    tri = Triangulation(cfg.nside, n_vertices, edges, triangles)
    return tri

def _convex_hull_triangles(nside: int) -> tuple[int, np.ndarray]:
    npix = hp.nside2npix(nside)
    xyz = np.column_stack(hp.pix2vec(nside, np.arange(npix)))
    hull = ConvexHull(xyz)                      
    return npix, np.sort(hull.simplices, axis=1).astype(np.int64)

def _edges_from_triangles(triangles: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    e = np.concatenate([triangles[:, [0, 1]], triangles[:, [0, 2]], triangles[:, [1, 2]]])
    keys, counts = np.unique(e[:, 0].astype(np.int64) * n_vertices + e[:, 1], return_counts=True)
    i, j = np.divmod(keys, n_vertices)
    return np.column_stack([i, j]).astype(np.int32), counts

def validate(n_vertices, edges, triangles, counts) -> None:
    """Validates that the simplicial complex K is homeomorphic to S2."""
    if len(np.unique(triangles)) != n_vertices:
        raise ValueError("some pixels are not hull vertices")
    if not np.all(np.diff(triangles, axis=1) > 0):
        raise ValueError("degenerate triangle (repeated vertex)")
    if not np.all(counts == 2):
        raise ValueError("edge not in exactly 2 triangles")
    chi = n_vertices - len(edges) + len(triangles)
    if chi != 2:
        raise ValueError(f"Euler characteristic {chi} != 2")

import numpy as np

from config import LatticeConfig, PreprocessConfig, PersistenceConfig, TriangulationConfig
from cosmology.preprocessing import process
from tda import Diagram, compute_persistence, diagram_to_vectors, triangulation, value_range


def field_to_diagram(
    field: np.ndarray,
    preprocess_cfg: PreprocessConfig,
    persistence_cfg: PersistenceConfig, 
) -> Diagram:
    processed_map = process(field, preprocess_cfg)
    tri = triangulation.get(TriangulationConfig(processed_map.nside))
    return compute_persistence(processed_map.values, tri, persistence_cfg, processed_map.mask)

def shells_to_diagrams(
    shells: dict[tuple[float, float], np.ndarray],
    preprocess_cfg: PreprocessConfig,
    persistence_cfg: PersistenceConfig,
) -> dict[tuple[float, float], Diagram]:
    return {edge: field_to_diagram(field, preprocess_cfg, persistence_cfg) for edge, field in shells.items()}

def vectorize(shell_sets: dict[str, dict], preprocess_cfg, persistence_cfg, vpd, dims=(0, 1)):
    diagrams = {name: shells_to_diagrams(s, preprocess_cfg, persistence_cfg) for name, s in shell_sets.items()}
    t_min, t_max = value_range([d for dg in diagrams.values() for d in dg.values()], dims)
    lattice_cfg = LatticeConfig(t_min, t_max)
    vectors = {name: np.concatenate([diagram_to_vectors(dg[e], lattice_cfg, vpd, dims) for e in sorted(dg)])
               for name, dg in diagrams.items()}
    return vectors, lattice_cfg

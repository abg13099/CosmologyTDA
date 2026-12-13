import numpy as np

from config import PreprocessConfig, PersistenceConfig, TriangulationConfig
from cosmology.preprocessing import process
from tda import Diagram, compute_persistence, triangulation


def mass_map_to_diagram(
    mass_map: np.ndarray,
    preprocess_cfg: PreprocessConfig,
    persistence_cfg: PersistenceConfig, 
) -> Diagram:
    processed_map = process(mass_map, preprocess_cfg)
    tri = triangulation.get(TriangulationConfig(processed_map.nside))
    return compute_persistence(processed_map.values, tri, persistence_cfg, processed_map.mask)

def shells_to_diagram(
    shells: dict[tuple[float, float], np.ndarray],
    preprocess_cfg: PreprocessConfig,
    persistence_cfg: PersistenceConfig,
) -> dict[tuple[float, float], Diagram]:
    return {edge: mass_map_to_diagram(mass_map, preprocess_cfg, persistence_cfg) for edge, mass_map in shells.items()}

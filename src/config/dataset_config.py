from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PREPROCESSED_DATA_DIR = DATA_DIR / "preprocessed"
HYDRO_MATTER_TYPES = ("PartType0", "PartType1", "PartType4", "PartType5")  # gas, DM, stars, black holes
DMO_MATTER_TYPES = ("PartType1",)


@dataclass(frozen=True)
class CamelsConfig:
    suite: str = "IllustrisTNG"
    volume: str = "L25n256"
    dataset_type: str = "CV"
    realization: str = "CV_0"
    snapshot_name: str = "snapshot_090.hdf5"
    omega_m: float = 0.3
    sigma_8: float = 0.8

    def _sim_dir(self, root: Path, n_body: bool) -> Path:
        # CAMELS stores each suite's N-body twins in a sibling folder named <suite>_DM.
        suite = f"{self.suite}_DM" if n_body else self.suite
        return root / suite / self.volume / self.dataset_type / self.realization

    @property
    def hydro_snapshot_path(self) -> Path:
        return self._sim_dir(RAW_DATA_DIR, n_body=False) / self.snapshot_name

    @property
    def n_body_snapshot_path(self) -> Path:
        return self._sim_dir(RAW_DATA_DIR, n_body=True) / self.snapshot_name

    def preprocessed_path(self, n_body: bool) -> Path:
        return self._sim_dir(PREPROCESSED_DATA_DIR, n_body) / "healpix_shells.npz"

    def painted_path(self, n_body: bool, key: str) -> Path:
        return self._sim_dir(PREPROCESSED_DATA_DIR, n_body) / f"shells_{key}.npz"

    @property
    def parameter_table_path(self) -> Path:
        return (RAW_DATA_DIR / self.suite / self.volume / self.dataset_type
                / f"CosmoAstroSeed_{self.suite}_{self.volume}_{self.dataset_type}.txt")

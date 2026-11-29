from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PREPROCESSED_DATA_DIR = DATA_DIR / "preprocessed"

@dataclass(frozen=True)
class CamelsConfig:
    suite: str = "IllustrisTNG"
    dataset_type: str = "CV"
    realization: str = "CV_0"
    snapshot_name: str = "snapshot_090.hdf5"
    omega_m: float = 0.3
    sigma_8: float = 0.8

    @property
    def snapshot_path(self) -> Path:
        return (
            RAW_DATA_DIR
            / self.suite
            / self.dataset_type
            / self.realization
            / self.snapshot_name
        )

    @property
    def preprocessed_path(self) -> Path:
        return (
            PREPROCESSED_DATA_DIR
            / self.suite
            / self.dataset_type
            / self.realization
            / "healpix_shells.npz"
        )

@dataclass(frozen=True)
class TriangulationConfig:
    nside: int

@dataclass(frozen=True)
class PersistenceConfig:
    direction: Literal["superlevel", "sublevel"] = "superlevel"
    mask_mode: Literal["none", "sentinel"] = "none"
    sentinel: float = 0.0
    coeff_field: int = 2

@dataclass(frozen=True)
class PreprocessConfig:
    nside: int
    fwhm: float # in arcminutes
    iter: int = 0
    lmax: int | None = None
    order: Literal["smooth_then_degrade", "degrade_then_smooth"] = "smooth_then_degrade"
    pessimistic: bool = False
    mask_level: float = 0.8
    standardize: bool = True



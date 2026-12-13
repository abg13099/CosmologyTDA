from dataclasses import dataclass
from typing import Literal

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

@dataclass(frozen=True)
class FieldConfig:
    space: Literal["log", "linear"] = "linear"
    floor: float = 1e-3

    def __post_init__(self):
        if self.floor <= 0:
            raise ValueError(f"floor must be > 0, got {self.floor}")


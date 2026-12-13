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

@dataclass(frozen=True)
class ShellConfig:
    nside: int = 64
    shell_edges: tuple[tuple[float, float], ...] = ((2.0, 6.0), (6.0, 10.0))
    center: tuple[float, float, float] | None = None

    def __post_init__(self):
        if not self.shell_edges:
            raise ValueError("shell_edges must not be empty")
        for r_min, r_max in self.shell_edges:
            if not 0.0 <= r_min < r_max:
                raise ValueError(f"bad shell ({r_min}, {r_max}): need 0 <= r_min < r_max")
        for (_, outer), (inner, _) in zip(self.shell_edges, self.shell_edges[1:]):
            if outer > inner:
                raise ValueError("shells must be increasing and non-overlapping")

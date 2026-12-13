from dataclasses import dataclass

@dataclass(frozen=True)
class PhysicalDoseConfig:
    parameter: str
    variations: tuple[str, ...] | None = None
    suite: str = "IllustrisTNG"
    volume: str = "L25n256"
    snapshot_name: str = "snapshot_090.hdf5"

@dataclass(frozen=True)
class MixingConfig:
    alpha: float = 1.0

    def __post_init__(self):
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")

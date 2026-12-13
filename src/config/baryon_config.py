from dataclasses import dataclass

@dataclass(frozen=True)
class MixingConfig:
    alpha: float = 1.0

    def __post_init__(self):
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")

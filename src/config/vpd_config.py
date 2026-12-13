from dataclasses import dataclass, field
from typing import Literal, Union


def _coerce_floats(obj, *names):
    """Store numeric fields as floats so t=1 and t=1.0 hash to the same cache key."""
    for name in names:
        object.__setattr__(obj, name, float(getattr(obj, name)))


@dataclass(frozen=True)
class BandpassMultiplierConfig:
    t: float = 1.0
    s: float = 1.0
    kind: Literal["bandpass"] = "bandpass"
    def __post_init__(self):
        _coerce_floats(self, "t", "s")

    def build(self):
        from vpd import BandpassMultiplier
        return BandpassMultiplier(self.t, self.s)


@dataclass(frozen=True)
class HeatMultiplierConfig:
    t: float = 1.0
    kind: Literal["heat"] = "heat"
    def __post_init__(self):
        _coerce_floats(self, "t")

    def build(self):
        from vpd import HeatMultiplier
        return HeatMultiplier(self.t)

@dataclass(frozen=True)
class MaternMultiplierConfig:
    a: float = 1.0
    p: float = 1.0 
    kind: Literal["matern"] = "matern"
    def __post_init__(self):
        _coerce_floats(self, "a", "p")

    def build(self):
        from vpd import MaternMultiplier
        return MaternMultiplier(self.a, self.p)

@dataclass(frozen=True)
class SobolevMultiplierConfig:
    t: float = 1.0
    s: float = 1.0
    kind: Literal["sobolev"] = "sobolev"
    def __post_init__(self):
        _coerce_floats(self, "t", "s")

    def build(self):
        from vpd import SobolevMultiplier
        return SobolevMultiplier(self.t, self.s)

MultiplierConfig = Union[BandpassMultiplierConfig, HeatMultiplierConfig, MaternMultiplierConfig, SobolevMultiplierConfig] 

@dataclass(frozen=True)
class GraphConfig:
    kind: Literal["lattice", "complete"] = "lattice"
    normalized_lambdas: bool = True
    anchor_weight: float = 1.0

    def __post_init__(self):
        _coerce_floats(self, "anchor_weight")
        if not self.anchor_weight >= 0.0:
            raise ValueError(f"anchor_weight must be >= 0, got {self.anchor_weight!r}")

    def build(self):
        from vpd import Graph_Representation
        return {
            "lattice": Graph_Representation.LATTICE,
            "complete": Graph_Representation.COMPLETE,
        }[self.kind]


@dataclass(frozen=True)
class KernelConfig:
    n: Literal[1, 2]
    resolution: int
    axis_dim: int = 10
    R: int = 1000

    def __post_init__(self):
        # The C++ side truncates resolution with static_cast<int>, so require an integer.
        r = self.resolution
        if isinstance(r, bool) or not float(r).is_integer() or r < 1:
            raise ValueError(f"resolution must be a positive integer, got {r!r}")
        object.__setattr__(self, "resolution", int(r))

    def build(self):
        from vpd import Heat_Kernel
        return Heat_Kernel(self.n, self.axis_dim, self.resolution, self.R)


@dataclass(frozen=True)
class RandomSamplerConfig:
    kind: Literal["random"] = "random"
    def build(self):
        from vpd import RandomSamplingKernel
        return RandomSamplingKernel()


@dataclass(frozen=True)
class RejectionSamplerConfig:
    kind: Literal["rejection"] = "rejection"
    def build(self):
        from vpd import RejectionSamplingKernel
        return RejectionSamplingKernel()


@dataclass(frozen=True)
class MetropolisHastingsSamplerConfig:
    sigma: float = 0.5
    burn_in: int = 1000
    thinning: int = 10
    kind: Literal["metropolis_hastings"] = "metropolis_hastings"
    def __post_init__(self):
        _coerce_floats(self, "sigma")

    def build(self):
        from vpd import MetropolisHastingsSamplingKernel
        return MetropolisHastingsSamplingKernel(self.sigma, self.burn_in, self.thinning)


@dataclass(frozen=True)
class MALASamplerConfig:
    sigma: float = 0.01
    burn_in: int = 1000
    thinning: int = 10
    tune_sigma: bool = True
    kind: Literal["mala"] = "mala"
    def __post_init__(self):
        _coerce_floats(self, "sigma")

    def build(self):
        from vpd import MALASamplingKernel
        return MALASamplingKernel(self.sigma, self.burn_in, self.thinning, self.tune_sigma)


SamplerConfig = Union[
    RandomSamplerConfig,
    RejectionSamplerConfig,
    MetropolisHastingsSamplerConfig,
    MALASamplerConfig,
]


@dataclass(frozen=True)
class VPDConfig:
    kernel: KernelConfig
    multiplier: MultiplierConfig = field(default_factory=HeatMultiplierConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    sampler: SamplerConfig = field(default_factory=MetropolisHastingsSamplerConfig)
    normalize: bool = True
    seed: int = 42

    @classmethod
    def dim1(cls, **overrides):
        return cls(kernel=KernelConfig(n=1, resolution=15), **overrides)

    @classmethod
    def dim2(cls, **overrides):
        return cls(kernel=KernelConfig(n=2, resolution=6), **overrides)

@dataclass(frozen=True)
class LatticeConfig:
    t_min: float
    t_max: float
    out_of_range: Literal["raise", "clip"] = "raise"
    essential: Literal["drop", "cap"] = "drop"

    def __post_init__(self):
        if not self.t_max > self.t_min:
            raise ValueError(f"t_max must exceed t_min, got [{self.t_min}, {self.t_max}]")

from dataclasses import dataclass, field
from typing import Literal, Union

from vpd import (
    BandpassMultiplier,
    Graph_Representation,
    Heat_Kernel,
    HeatMultiplier,
    MALASamplingKernel,
    MaternMultiplier,
    MetropolisHastingsSamplingKernel,
    RandomSamplingKernel,
    RejectionSamplingKernel,
    SobolevMultiplier,
)

@dataclass(frozen=True)
class BandpassMultiplierConfig:
    t: float = 1.0
    s: float = 1.0
    kind: Literal["bandpass"] = "bandpass"
    def build(self):
        return BandpassMultiplier(self.t, self.s)


@dataclass(frozen=True)
class HeatMultiplierConfig:
    t: float = 1.0
    kind: Literal["heat"] = "heat"
    def build(self):
        return HeatMultiplier(self.t)

@dataclass(frozen=True)
class MaternMultiplierConfig:
    a: float = 1.0
    p: float = 1.0 
    kind: Literal["matern"] = "matern"
    def build(self):
        return MaternMultiplier(self.a, self.p)

@dataclass(frozen=True)
class SobolevMultiplierConfig:
    t: float = 1.0
    s: float = 1.0
    kind: Literal["sobolev"] = "sobolev"
    def build(self):
        return SobolevMultiplier(self.t, self.s)

MultiplierConfig = Union[BandpassMultiplierConfig, HeatMultiplierConfig, MaternMultiplierConfig, SobolevMultiplierConfig] 

@dataclass(frozen=True)
class GraphConfig:
    kind: Literal["lattice", "complete"] = "lattice"
    normalized_lambdas: bool = True

    def build(self):
        return {
            "lattice": Graph_Representation.LATTICE,
            "complete": Graph_Representation.COMPLETE,
        }[self.kind]


@dataclass(frozen=True)
class KernelConfig:
    n: Literal[1, 2]
    resolution: float
    axis_dim: int = 10
    R: int = 1000

    def build(self):
        return Heat_Kernel(self.n, self.axis_dim, self.resolution, self.R)


@dataclass(frozen=True)
class RandomSamplerConfig:
    kind: Literal["random"] = "random"
    def build(self):
        return RandomSamplingKernel()


@dataclass(frozen=True)
class RejectionSamplerConfig:
    kind: Literal["rejection"] = "rejection"
    def build(self):
        return RejectionSamplingKernel()


@dataclass(frozen=True)
class MetropolisHastingsSamplerConfig:
    sigma: float = 0.5
    burn_in: int = 1000
    thinning: int = 10
    kind: Literal["metropolis_hastings"] = "metropolis_hastings"
    def build(self):
        return MetropolisHastingsSamplingKernel(self.sigma, self.burn_in, self.thinning)


@dataclass(frozen=True)
class MALASamplerConfig:
    sigma: float = 0.01
    burn_in: int = 1000
    thinning: int = 10
    tune_sigma: bool = True
    kind: Literal["mala"] = "mala"
    def build(self):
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
        return cls(kernel=KernelConfig(n=1, resolution=15.0), **overrides)

    @classmethod
    def dim2(cls, **overrides):
        return cls(kernel=KernelConfig(n=2, resolution=6.0), **overrides)

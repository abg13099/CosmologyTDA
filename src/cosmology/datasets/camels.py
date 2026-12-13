from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import warnings

import h5py
import numpy as np

from config import CamelsConfig, HYDRO_MATTER_TYPES, DMO_MATTER_TYPES


@dataclass
class CamelsSnapshot:
    """Particle positions and masses from a single CAMELS snapshot."""

    box_size: float  # Mpc/h
    redshift: float
    omega_m: float
    coordinates: np.ndarray  # (N, 3) in Mpc/h
    masses: np.ndarray  # (N,) in 1e10 Msun/h

@dataclass
class CamelsSnapshotPair:
    gravity_only_snapshot: CamelsSnapshot
    baryonic_snapshot: CamelsSnapshot

TWIN_FIELDS = ("box_size", "redshift", "omega_m")


def snapshot_meta(snapshot: CamelsSnapshot) -> dict[str, float]:
    return {
        "total_mass": float(snapshot.masses.sum(dtype=np.float64)),
        "box_size": snapshot.box_size,
        "redshift": snapshot.redshift,
        "omega_m": snapshot.omega_m,
    }


def check_twins(meta_nbody: dict[str, float], meta_hydro: dict[str, float], mass_rtol: float = 1e-3) -> None:
    for name in TWIN_FIELDS:
        a, b = meta_nbody[name], meta_hydro[name]
        if not np.isclose(a, b):
            raise ValueError(f"{name} differs between twins: {a} vs {b}")

    mass_ratio = meta_hydro["total_mass"] / meta_nbody["total_mass"]
    if abs(mass_ratio - 1) > mass_rtol:
        raise ValueError(f"total mass differs between twins by {mass_ratio - 1:+.2%}; a particle type is probably missing")


def inspect_snapshot(path: Path) -> None:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Snapshot not found at {path}. See docs/CAMELS_DATA_SETUP.md to download one."
        )

    with h5py.File(path, "r") as f:
        header = f["Header"].attrs
        print(f"File: {path.name}")
        print(f"  BoxSize:  {header['BoxSize'] / 1e3:.2f} Mpc/h")
        print(f"  Redshift: {header['Redshift']:.4f}")
        print(f"  Omega0:   {header['Omega0']:.4f}")
        print("  Particle groups:")
        for key in sorted(f.keys()):
            if key.startswith("PartType"):
                n_particles = f[key]["Coordinates"].shape[0]
                print(f"    {key}: {n_particles:,} particles")



def load_snapshot(path: Path, particle_types: str | Sequence[str] = "PartType1") -> CamelsSnapshot:
    """Load coordinates and masses for one or more particle types from a CAMELS snapshot.

    Several types are concatenated into one set of particles. Requested types that are
    absent from the file are skipped with a warning; at least one must be present.

    Common particle types:
      - PartType0: Gas
      - PartType1: Dark Matter (default)
      - PartType4: Stars
      - PartType5: Black holes
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Snapshot not found at {path}. See docs/CAMELS_DATA_SETUP.md to download one."
        )
    if isinstance(particle_types, str):
        particle_types = (particle_types,)

    coordinates_list, masses_list = [], []
    with h5py.File(path, "r") as f:
        header = f["Header"].attrs
        box_size = float(header["BoxSize"] / 1e3)
        redshift = float(header["Redshift"])
        omega_m = float(header["Omega0"])
        available = [k for k in sorted(f.keys()) if k.startswith("PartType")]

        for particle_type in particle_types:
            if particle_type not in f:
                warnings.warn(f"{particle_type} not in {path.name}; skipping. Available: {available}")
                continue

            group = f[particle_type]
            coordinates = group["Coordinates"][:] / 1e3  # kpc/h -> Mpc/h

            if "Masses" in group:
                masses = group["Masses"][:]
            else:
                type_idx = int(particle_type.replace("PartType", ""))
                particle_mass = float(header["MassTable"][type_idx])
                masses = np.full(coordinates.shape[0], particle_mass, dtype=np.float32)

            coordinates_list.append(coordinates)
            masses_list.append(masses)

    if not coordinates_list:
        raise KeyError(f"None of {list(particle_types)} in {path.name}. Available: {available}")

    return CamelsSnapshot(
        box_size=box_size,
        redshift=redshift,
        omega_m=omega_m,
        coordinates=np.concatenate(coordinates_list),
        masses=np.concatenate(masses_list),
    )


def load_snapshot_pair(
    n_body_path: Path,
    hydro_path: Path,
    dmo_types: str | Sequence[str] = DMO_MATTER_TYPES,
    hydro_types: str | Sequence[str] = HYDRO_MATTER_TYPES,
    mass_rtol: float = 1e-3,
) -> CamelsSnapshotPair:
    gravity_only_snapshot = load_snapshot(n_body_path, dmo_types)
    baryonic_snapshot = load_snapshot(hydro_path, hydro_types)

    check_twins(snapshot_meta(gravity_only_snapshot), snapshot_meta(baryonic_snapshot), mass_rtol)
    return CamelsSnapshotPair(gravity_only_snapshot=gravity_only_snapshot, baryonic_snapshot=baryonic_snapshot)


def load_camels_pair(config: CamelsConfig, **kwargs) -> CamelsSnapshotPair:
    return load_snapshot_pair(config.n_body_snapshot_path, config.hydro_snapshot_path, **kwargs)

def load_parameter_table(path: Path) -> dict[str, dict[str, float]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parameter table not found at {path}. See docs/CAMELS_DATA_SETUP.md.")

    with open(path) as f:
        header = f.readline().lstrip("#").split()
        rows = {}
        for line in f:
            if not line.strip():
                continue
            name, *values = line.split()
            if len(values) != len(header) - 1:
                raise ValueError(f"{name}: expected {len(header) - 1} values, got {len(values)}")
            rows[name] = dict(zip(header[1:], map(float, values)))
    return rows

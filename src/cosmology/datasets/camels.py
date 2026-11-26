from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass
class CamelsSnapshot:
    """Particle positions and masses from a single CAMELS snapshot."""

    box_size: float  # Mpc/h
    redshift: float
    omega_m: float
    coordinates: np.ndarray  # (N, 3) in Mpc/h
    masses: np.ndarray  # (N,) in 1e10 Msun/h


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


def load_snapshot(path: Path, particle_type: str = "PartType1") -> CamelsSnapshot:
    """Load coordinates and masses for one particle type from a CAMELS snapshot.

    Common particle types:
      - PartType0: Gas
      - PartType1: Dark Matter (default)
      - PartType4: Stars
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Snapshot not found at {path}. See docs/CAMELS_DATA_SETUP.md to download one."
        )

    with h5py.File(path, "r") as f:
        header = f["Header"].attrs
        box_size = float(header["BoxSize"] / 1e3)
        redshift = float(header["Redshift"])
        omega_m = float(header["Omega0"])

        if particle_type not in f:
            available = [k for k in sorted(f.keys()) if k.startswith("PartType")]
            raise KeyError(f"{particle_type} not in snapshot. Available: {available}")

        group = f[particle_type]
        coordinates = group["Coordinates"][:] / 1e3  # kpc/h -> Mpc/h

        if "Masses" in group:
            masses = group["Masses"][:]
        else:
            type_idx = int(particle_type.replace("PartType", ""))
            particle_mass = float(header["MassTable"][type_idx])
            masses = np.full(coordinates.shape[0], particle_mass, dtype=np.float32)

    return CamelsSnapshot(
        box_size=box_size,
        redshift=redshift,
        omega_m=omega_m,
        coordinates=coordinates,
        masses=masses,
    )

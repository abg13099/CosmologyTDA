import healpix
import numpy as np
from scipy.spatial import cKDTree

from config import CamelsConfig, DMO_MATTER_TYPES, FieldConfig, HYDRO_MATTER_TYPES, ShellConfig
from cosmology.datasets import CamelsSnapshot, load_snapshot, snapshot_meta
from utils.caching import cached_arrays, config_payload, payload_key

PAINT_VERSION = 1

def to_field(
    mass_map: np.ndarray,
    cfg: FieldConfig) -> np.ndarray:
    
    mean_mass = mass_map.mean()
    if mean_mass <= 0:
        raise ValueError("empty shell: mean mass is 0")
    ratio_map = mass_map / mean_mass
    if cfg.space == "linear":
        return ratio_map - 1.0
    if cfg.space == "log":
        return np.log(np.maximum(ratio_map, cfg.floor))
    else:
        raise ValueError("space invalid")

def project_to_healpix(
    snapshot: CamelsSnapshot,
    nside: int = 64,
    r_min: float = 0.0,
    r_max: float | None = None,
    center: np.ndarray | None = None,
    field: FieldConfig | None = FieldConfig(),
) -> np.ndarray:
    """Project particles from a radial shell around an observer onto a HEALPix map."""
    if center is None:
        center = np.full(3, snapshot.box_size / 2.0)
    if r_max is None:
        r_max = snapshot.box_size / 2.0

    rel_pos = snapshot.coordinates - center
    r = np.linalg.norm(rel_pos, axis=1)

    mask = (r >= r_min) & (r < r_max)
    if r_min == 0.0:
        mask &= r > 0.0

    rel_pos = rel_pos[mask]
    masses = snapshot.masses[mask]

    npix = healpix.nside2npix(nside)
    pix = healpix.vec2pix(nside, rel_pos[:, 0], rel_pos[:, 1], rel_pos[:, 2])
    mass_map = np.bincount(pix, weights=masses, minlength=npix).astype(np.float64)

    if field is None:
        return mass_map
    return to_field(mass_map, field)


def smooth_healpix_map(healpix_map: np.ndarray, fwhm_deg: float) -> np.ndarray:
    """Apply Gaussian smoothing on the sphere with a given FWHM in degrees.
    FWHM is the full width at half peak maximum of the Gaussian."""
    if fwhm_deg <= 0:
        return healpix_map.copy()

    npix = healpix_map.shape[0]
    nside = healpix.npix2nside(npix)

    # FWHM = sqrt(8ln2)sigma
    sigma_rad = np.deg2rad(fwhm_deg) / np.sqrt(8.0 * np.log(2.0))
    cutoff_rad = min(3.5 * sigma_rad, np.pi)
    # straight line distance between pixel and cutoff (not angular distance)
    chord_radius = 2.0 * np.sin(cutoff_rad / 2.0)

    # get 3d cartesian coordinates of each pixel
    vx, vy, vz = healpix.pix2vec(nside, np.arange(npix))
    vecs = np.column_stack((vx, vy, vz))
    # magic tree that finds neighbors efficiently
    tree = cKDTree(vecs)

    smoothed = np.empty_like(healpix_map, dtype=np.float64)
    # all pixels within a chord_radius distance of a target pixel
    neighbors_list = tree.query_ball_point(vecs, r=chord_radius)

    gaussian_coeff = 1.0 / (2.0 * sigma_rad * sigma_rad)
    for i, nbrs in enumerate(neighbors_list):
        dots = np.clip(vecs[nbrs] @ vecs[i], -1.0, 1.0)
        angles = np.arccos(dots)
        # guassian kernel exp(-theta^2 / (2sigma^2))
        weights = np.exp(-(angles * angles) * gaussian_coeff)
        smoothed[i] = (weights * healpix_map[nbrs]).sum() / weights.sum()

    return smoothed


def make_shells(
    snapshot: CamelsSnapshot,
    shell_edges: list[tuple[float, float]],
    nside: int = 64,
    fwhm_scales_deg: tuple[float, ...] = (1.0, 2.0),
) -> dict[tuple[float, float], dict[float, np.ndarray]]:
    """Build HEALPix overdensity maps for multiple radial shells and smoothing scales."""
    results: dict[tuple[float, float], dict[float, np.ndarray]] = {}
    for r_min, r_max in shell_edges:
        base_map = project_to_healpix(snapshot, nside=nside, r_min=r_min, r_max=r_max)
        results[(r_min, r_max)] = {
            fwhm: smooth_healpix_map(base_map, fwhm) for fwhm in fwhm_scales_deg
        }
    return results

def _paint(camels_cfg: CamelsConfig, shell_cfg: ShellConfig, n_body: bool) -> dict[str, np.ndarray]:
    snapshot = load_snapshot(
        camels_cfg.n_body_snapshot_path if n_body else camels_cfg.hydro_snapshot_path,
        DMO_MATTER_TYPES if n_body else HYDRO_MATTER_TYPES,
    )
    if shell_cfg.shell_edges[-1][1] > snapshot.box_size / 2:
        raise ValueError(f"outer shell exceeds half the box ({snapshot.box_size / 2} Mpc/h)")

    center = None if shell_cfg.center is None else np.asarray(shell_cfg.center)
    maps = np.stack([
        project_to_healpix(snapshot, shell_cfg.nside, r_min, r_max, center, field=None)
        for r_min, r_max in shell_cfg.shell_edges
    ])
    return {
        "maps": maps,
        "shell_edges": np.asarray(shell_cfg.shell_edges, dtype=np.float64),
        **{k: np.asarray(v) for k, v in snapshot_meta(snapshot).items()},
    }

def painted_shells(camels_cfg, shell_cfg, n_body: bool):
    payload = config_payload(shell_cfg, PAINT_VERSION)
    path = camels_cfg.painted_path(n_body, payload_key(payload))
    arrays = cached_arrays(path, payload, lambda: _paint(camels_cfg, shell_cfg, n_body))
    edges = [tuple(map(float, e)) for e in arrays["shell_edges"]]
    meta = {k: float(v) for k, v in arrays.items() if k not in ("maps", "shell_edges")}
    return dict(zip(edges, arrays["maps"])), meta

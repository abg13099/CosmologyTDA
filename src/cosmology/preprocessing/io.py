from pathlib import Path

import numpy as np


def save_shells(
    path: Path,
    shells: dict[tuple[float, float], dict[float, np.ndarray]],
) -> Path:
    """Save HEALPix shell maps and their metadata to a .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    shell_edges = list(shells.keys())
    fwhm_scales = list(next(iter(shells.values())).keys())

    maps = np.stack(
        [
            np.stack([shells[edge][fwhm] for fwhm in fwhm_scales])
            for edge in shell_edges
        ]
    )

    np.savez(
        path,
        maps=maps,
        shell_edges=np.array(shell_edges, dtype=np.float64),
        fwhm_scales_deg=np.array(fwhm_scales, dtype=np.float64),
    )
    return path


def load_shells(path: Path) -> dict[tuple[float, float], dict[float, np.ndarray]]:
    """Load saved HEALPix shell maps back into a {shell_edge: {fwhm: map}} dict."""
    path = Path(path)
    with np.load(path) as data:
        maps = data["maps"]
        shell_edges = [tuple(map(float, edge)) for edge in data["shell_edges"]]
        fwhm_scales = [float(f) for f in data["fwhm_scales_deg"]]

    return {
        edge: {fwhm: maps[i, j] for j, fwhm in enumerate(fwhm_scales)}
        for i, edge in enumerate(shell_edges)
    }

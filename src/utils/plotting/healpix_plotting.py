from pathlib import Path

import healpix
import matplotlib.pyplot as plt
import numpy as np

from config import FieldConfig

# AI code, if a visualization like this is actually ended up used and not just for us, then we need to rewrite/check this.

def plot_healpix_mollweide(
    healpix_map: np.ndarray,
    title: str = "",
    save_path: Path | None = None,
    log_scale: bool = True,
    field: FieldConfig = FieldConfig(),
) -> None:
    """Plot a HEALPix map on a Mollweide sky projection."""
    nside = healpix.npix2nside(healpix_map.shape[0])

    lon_deg = np.linspace(-180.0, 180.0, 720)
    lat_deg = np.linspace(-90.0, 90.0, 360)
    lon_grid, lat_grid = np.meshgrid(lon_deg, lat_deg)

    pix = healpix.ang2pix(nside, lon_grid, lat_grid, lonlat=True)
    img = healpix_map[pix]

    if field.space == "log":
        if log_scale:
            img = img / np.log(10.0)
            cbar_label = r"$\log_{10}(\rho / \bar\rho)$"
        else:
            cbar_label = r"$\ln(\rho / \bar\rho)$"
    elif log_scale:
        # Shift by +1 so overdensity delta >= -1 maps cleanly to log10(1 + delta)
        img = np.log10(np.maximum(img + 1.0, 1e-4))
        cbar_label = r"$\log_{10}(1 + \delta)$"
    else:
        cbar_label = r"$\delta$"

    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111, projection="mollweide")
    mesh = ax.pcolormesh(
        np.deg2rad(lon_grid),
        np.deg2rad(lat_grid),
        img,
        shading="auto",
        cmap="inferno",
    )
    ax.grid(True, alpha=0.3)
    if title:
        ax.set_title(title, pad=12)
    fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.06, label=cbar_label)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


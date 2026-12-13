from __future__ import annotations

from pathlib import Path
from typing import Sequence

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider

from tda.persistence import Diagram
from utils.plotting.tda_plotting import (
    DEFAULT_STYLE,
    Coords,
    CurvePlot,
    DiagramFrame,
    DiagramPlot,
    Direction,
    PHStyle,
    homology_label,
)


class SweepViewer:
    """Panels, in order, for whichever inputs are given:

        map (maps)  |  diagram over the reference diagram (always)
        curves over the reference curves (curves)  |  differences (differences)

    All limits are fixed across the whole sweep, so only the data moves.
    """

    def __init__(
        self,
        params: Sequence[float],
        diagrams: Sequence[Diagram],
        *,
        direction: Direction,
        param_label: str = "parameter",
        reference_index: int = 0,
        dims: Sequence[int] = (0, 1),
        coords: Coords = "birth_death",
        grid: np.ndarray | None = None,
        curves: dict[int, np.ndarray] | None = None,       # {k: (n_params, n_grid)}
        differences: dict[int, np.ndarray] | None = None,  # {k: (n_params, n_grid)}
        curve_ylabel: str = r"$\beta_k(\nu)$",
        difference_ylabel: str = r"$\Delta\beta_k(\nu)$",
        maps: np.ndarray | None = None,                    # (n_params, npix)
        map_cmap: str = "RdBu_r",
        map_label: str = r"$\nu$",
        title: str = "",
        interactive: bool = True,
        figsize: tuple[float, float] | None = None,
        style: PHStyle = DEFAULT_STYLE,
    ):
        self.params = np.asarray(params, dtype=np.float64)
        self.diagrams, self.dims, self.style = list(diagrams), tuple(dims), style
        self.param_label, self.title_text = param_label, title
        self.curves, self.differences, self.maps = curves, differences, maps
        self.index = reference_index
        self._validate(grid, reference_index)

        panels = ["map"] if maps is not None else []
        panels += ["diagram"]
        panels += ["curves"] if curves is not None else []
        panels += ["differences"] if differences is not None else []
        n_cols = 1 if len(panels) == 1 else 2
        n_rows = -(-len(panels) // n_cols)

        self.fig = plt.figure(figsize=figsize or (5.5 * n_cols, 4.3 * n_rows + (0.5 if interactive else 0)))
        gs = self.fig.add_gridspec(n_rows + int(interactive), n_cols,
                                   height_ratios=[1] * n_rows + ([0.06] if interactive else []),
                                   hspace=0.45, wspace=0.25, left=0.08, right=0.97, top=0.9, bottom=0.07)
        slots = iter([gs[r, c] for r in range(n_rows) for c in range(n_cols)])
        ref_label = self._param_text(reference_index)

        self.map_panel = None
        if maps is not None:
            ax = self.fig.add_subplot(next(slots), projection="mollweide")
            vlim = float(np.percentile(np.abs(maps), 99.5))
            self.map_panel = _MapPanel(ax, maps[0], vlim=vlim, cmap=map_cmap, label=map_label, style=style)

        # Diagram over the reference diagram, one frame for the whole sweep.
        ax = self.fig.add_subplot(next(slots))
        frame = DiagramFrame.fit(self.diagrams, self.dims, direction, coords)
        DiagramPlot(ax, frame, dims=self.dims, role="reference", style=style,
                    draw_frame=False).update(self.diagrams[reference_index])
        self.diagram_panel = DiagramPlot(ax, frame, dims=self.dims, style=style)
        ax.scatter([], [], marker="o", facecolors="none", edgecolors=style.reference_color, label=ref_label)
        ax.legend(frameon=False, fontsize=style.font_size - 1, labelcolor=style.ink,
                  loc="upper left" if direction == "superlevel" else "lower right")

        self.curve_panel = None
        if curves is not None:
            top = max(float(np.max(curves[k])) for k in self.dims) or 1.0
            self.curve_panel = CurvePlot(
                self.fig.add_subplot(next(slots)), grid, dims=self.dims, ylabel=curve_ylabel,
                reference={k: curves[k][reference_index] for k in self.dims}, reference_label=ref_label,
                ylim=(0.0, 1.05 * top), style=style,
            )

        self.difference_panel = None
        if differences is not None:
            top = max(float(np.max(np.abs(differences[k]))) for k in self.dims) or 1.0
            self.difference_panel = CurvePlot(
                self.fig.add_subplot(next(slots)), grid, dims=self.dims, kind="difference",
                ylabel=difference_ylabel, ylim=(-1.1 * top, 1.1 * top), style=style,
            )

        self.suptitle = self.fig.suptitle("", fontsize=style.font_size + 3)
        self.slider = self._add_slider(gs[n_rows, :]) if interactive else None
        self._render(self.index)

    # ── public ────────────────────────────────────────────────────────────

    def show_index(self, i: int) -> None:
        """Show frame i (and move the slider there, if there is one)."""
        i = int(np.clip(i, 0, len(self.params) - 1))
        if self.slider is not None:
            self.slider.set_val(self.params[i])  # fires _on_slider -> _render
        else:
            self._render(i)

    def show_param(self, value: float) -> None:
        """Show the frame whose parameter is closest to `value`."""
        self.show_index(int(np.argmin(np.abs(self.params - value))))

    def save_animation(self, path: Path, fps: int = 4, dpi: int = 110) -> Path:
        """Step through every frame. .gif uses Pillow; .mp4 needs ffmpeg."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        anim = FuncAnimation(self.fig, self.show_index, frames=len(self.params), interval=1000 / fps)
        anim.save(path, writer="pillow" if path.suffix == ".gif" else "ffmpeg", fps=fps, dpi=dpi)
        return path

    # ── internals ─────────────────────────────────────────────────────────

    def _render(self, i: int) -> None:
        self.index = i
        dg = self.diagrams[i]
        if self.map_panel is not None:
            self.map_panel.update(self.maps[i])
        self.diagram_panel.update(dg)
        if self.curve_panel is not None:
            self.curve_panel.update({k: self.curves[k][i] for k in self.dims})
        if self.difference_panel is not None:
            self.difference_panel.update({k: self.differences[k][i] for k in self.dims})
        counts = ", ".join(f"{homology_label(k)}: {len(dg.finite(k))}" for k in self.dims)
        prefix = f"{self.title_text}    " if self.title_text else ""
        self.suptitle.set_text(f"{prefix}{self._param_text(i)}    (finite pairs {counts})")
        self.fig.canvas.draw_idle()

    def _add_slider(self, slot) -> Slider:
        ax = self.fig.add_subplot(slot.subgridspec(1, 2, width_ratios=[0.9, 0.1])[0])
        slider = Slider(ax, self.param_label, self.params[0], self.params[-1], valinit=self.params[self.index],
                        valstep=self.params, valfmt="%.3g", color=self.style.colors[0])
        slider.vline.set_visible(False)  # hide matplotlib's red marker at the initial value
        slider.on_changed(lambda value: self._render(int(np.argmin(np.abs(self.params - value)))))
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        return slider

    def _on_key(self, event) -> None:
        step = {"right": 1, "left": -1}.get(event.key)
        if step is not None:
            self.show_index(self.index + step)

    def _param_text(self, i: int) -> str:
        return f"{self.param_label} = {self.params[i]:.3g}"

    def _validate(self, grid, reference_index: int) -> None:
        n = len(self.params)
        if self.params.ndim != 1 or n == 0:
            raise ValueError("params must be a non-empty 1D sequence")
        if np.any(np.diff(self.params) <= 0):
            raise ValueError("params must be strictly increasing")
        if len(self.diagrams) != n:
            raise ValueError(f"{len(self.diagrams)} diagrams for {n} params")
        if not 0 <= reference_index < n:
            raise ValueError(f"reference_index {reference_index} out of range for {n} params")
        if self.maps is not None and len(self.maps) != n:
            raise ValueError(f"{len(self.maps)} maps for {n} params")
        for name, arrays in (("curves", self.curves), ("differences", self.differences)):
            if arrays is None:
                continue
            if grid is None:
                raise ValueError(f"{name} given without grid")
            for k in self.dims:
                if k not in arrays:
                    raise ValueError(f"{name} missing H_{k}")
                if np.shape(arrays[k]) != (n, len(grid)):
                    raise ValueError(f"{name}[{k}] shape {np.shape(arrays[k])} != ({n}, {len(grid)})")


class _MapPanel:
    """Minimal updatable HEALPix panel for the viewer (Mollweide axes, fixed color range).
    Candidate to move into healpix_plotting.py as a public drawer."""

    def __init__(self, ax, values: np.ndarray, *, vlim: float, cmap: str, label: str,
                 style: PHStyle, n_lon: int = 720):
        nside = hp.npix2nside(len(values))
        lon, lat = np.meshgrid(np.linspace(-180.0, 180.0, n_lon), np.linspace(-90.0, 90.0, n_lon // 2))
        self.pix = hp.ang2pix(nside, lon, lat, lonlat=True)
        self.mesh = ax.pcolormesh(np.deg2rad(lon), np.deg2rad(lat), values[self.pix], shading="auto",
                                  cmap=cmap, vmin=-vlim, vmax=vlim, rasterized=True)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(True, color="white", alpha=0.25, linewidth=0.5)
        cb = ax.figure.colorbar(self.mesh, ax=ax, orientation="horizontal", pad=0.05, fraction=0.05, shrink=0.8)
        cb.set_label(label, color=style.ink)
        cb.ax.tick_params(colors=style.ink, labelsize=style.font_size - 1)
        cb.outline.set_visible(False)

    def update(self, values: np.ndarray) -> None:
        self.mesh.set_array(values[self.pix])

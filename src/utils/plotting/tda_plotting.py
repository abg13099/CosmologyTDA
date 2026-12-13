from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FuncFormatter

from tda.persistence import Diagram, value_range

Direction = Literal["superlevel", "sublevel"]
Coords = Literal["birth_death", "persistence"]
Role = Literal["main", "reference"]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Style
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PHStyle:
    """Visual identity of each homology dimension. H_k keeps its color and marker everywhere."""
    colors: dict[int, str] = field(default_factory=lambda: {0: "#257de0", 1: "#f47230", 2: "#00b894"})
    markers: dict[int, str] = field(default_factory=lambda: {0: "o", 1: "^", 2: "s"})
    reference_color: str = "#9c9c9c"
    frame_color: str = "#bdbdbd"      # diagonal, infinity row, zero lines
    ink: str = "#666666"              # tick labels, axis labels, legend text
    marker_size: float = 18.0
    line_width: float = 2.0
    font_size: float = 9.0
    # Single-hue sequential ramp for curve families, starting dark enough to read on white.
    family_ramp: tuple[str, ...] = ("#84b9f3", "#257de0", "#1757ac", "#0e3d7e")

    def family_cmap(self) -> LinearSegmentedColormap:
        return LinearSegmentedColormap.from_list("ph_family", list(self.family_ramp))


DEFAULT_STYLE = PHStyle()


def homology_label(k: int) -> str:
    return f"$H_{k}$"


def style_axis(ax, style: PHStyle = DEFAULT_STYLE) -> None:
    """Recessive grid and spines."""
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(style.frame_color)
    ax.tick_params(colors=style.ink, labelsize=style.font_size - 1)
    ax.xaxis.label.set_color(style.ink)
    ax.yaxis.label.set_color(style.ink)


def _legend(ax, style: PHStyle, **kwargs) -> None:
    ax.legend(frameon=False, fontsize=style.font_size - 1, labelcolor=style.ink, **kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Frames: just numbers, so several plots can share one
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DiagramFrame:
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    inf_y: float | None          # y of the +-inf row (birth_death coords); None in persistence coords
    direction: Direction
    coords: Coords

    @classmethod
    def fit(
        cls,
        diagrams: Iterable[Diagram],
        dims: Sequence[int],
        direction: Direction,
        coords: Coords = "birth_death",
        pad: float = 0.06,
    ) -> DiagramFrame:
        """One frame covering every diagram given: a whole sweep, an N-body/hydro pair, ..."""
        diagrams = list(diagrams)
        lo, hi = value_range(diagrams, dims)
        span = hi - lo

        if coords == "birth_death":
            # Same range on both axes, with room for the infinity row on the side death runs off to.
            if direction == "superlevel":
                lim = (lo - 2 * pad * span, hi + pad * span)
                inf_y = lim[0] + 0.5 * pad * span
            else:
                lim = (lo - pad * span, hi + 2 * pad * span)
                inf_y = lim[1] - 0.5 * pad * span
            return cls(lim, lim, inf_y, direction, coords)

        if coords == "persistence":
            longest = max((np.abs(np.diff(d.finite(k), axis=1)).max(initial=0.0)
                           for d in diagrams for k in dims), default=0.0) or 1.0
            return cls((0.0, longest * (1 + pad)), (lo - pad * span, hi + pad * span), None, direction, coords)

        raise ValueError(f"unknown coords {coords!r}")


def _to_xy(pairs: np.ndarray, coords: Coords) -> np.ndarray:
    if len(pairs) == 0:
        return np.empty((0, 2))
    if coords == "birth_death":
        return pairs
    return np.column_stack([np.abs(pairs[:, 0] - pairs[:, 1]), pairs[:, 1]])  # (lifetime, death)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Diagram drawer: the single code path for persistence diagrams
# ─────────────────────────────────────────────────────────────────────────────

class DiagramPlot:
    """One scatter per H_k on a fixed frame.

    Built empty from a frame; `update(diagram)` only moves points. Essential classes are
    drawn on the infinity row (birth_death coords) and omitted in persistence coords.
    """

    def __init__(
        self,
        ax,
        frame: DiagramFrame,
        *,
        dims: Sequence[int] = (0, 1),
        role: Role = "main",
        style: PHStyle = DEFAULT_STYLE,
        draw_frame: bool = True,
    ):
        self.ax, self.frame, self.dims, self.role, self.style = ax, frame, tuple(dims), role, style
        self.finite, self.essential = {}, {}

        for k in self.dims:
            kw = dict(marker=style.markers[k], s=style.marker_size, linewidths=0.5)
            if role == "main":
                kw |= dict(c=style.colors[k], edgecolors="white", alpha=0.85, zorder=3, label=homology_label(k))
            else:
                kw |= dict(facecolors="none", edgecolors=style.reference_color, alpha=0.6, zorder=2)
            self.finite[k] = ax.scatter([], [], **kw)
            if frame.coords == "birth_death":
                kw.pop("label", None)
                self.essential[k] = ax.scatter([], [], **kw)

        if draw_frame:
            self._draw_frame()

    def _draw_frame(self) -> None:
        ax, f, s = self.ax, self.frame, self.style
        ax.set_xlim(*f.xlim)
        ax.set_ylim(*f.ylim)
        style_axis(ax, s)
        if f.coords == "birth_death":
            ax.plot(f.xlim, f.xlim, color=s.frame_color, linewidth=1.0, zorder=1)
            ax.axhline(f.inf_y, color=s.frame_color, linewidth=0.8, linestyle=":", zorder=1)
            sign = "-" if f.direction == "superlevel" else "+"
            ax.text(-0.015, f.inf_y, rf"${sign}\infty$", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", color=s.ink, fontsize=s.font_size - 1)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("birth")
        else:
            ax.set_xlabel(r"persistence $|b - d|$")
        ax.set_ylabel("death")

    def update(self, diagram: Diagram) -> None:
        for k in self.dims:
            self.finite[k].set_offsets(_to_xy(diagram.finite(k), self.frame.coords))
            if k in self.essential:
                ess = diagram.essential(k)
                self.essential[k].set_offsets(np.column_stack([ess[:, 0], np.full(len(ess), self.frame.inf_y)]))

    def clear(self) -> None:
        for artist in (*self.finite.values(), *self.essential.values()):
            artist.set_offsets(np.empty((0, 2)))


def _diagram_legend(ax, direction: Direction, style: PHStyle, reference_label: str | None = None) -> None:
    if reference_label:
        ax.scatter([], [], marker="o", facecolors="none", edgecolors=style.reference_color, label=reference_label)
    _legend(ax, style, loc="upper left" if direction == "superlevel" else "lower right")


def plot_diagram(
    diagram: Diagram,
    ax,
    *,
    direction: Direction,
    frame: DiagramFrame | None = None,
    dims: Sequence[int] = (0, 1),
    coords: Coords = "birth_death",
    legend: bool = True,
    style: PHStyle = DEFAULT_STYLE,
) -> DiagramPlot:
    """One-shot diagram. Fits a frame to this diagram unless one is given."""
    frame = frame or DiagramFrame.fit([diagram], dims, direction, coords)
    plot = DiagramPlot(ax, frame, dims=dims, style=style)
    plot.update(diagram)
    if legend:
        _diagram_legend(ax, direction, style)
    return plot


def plot_diagram_comparison(
    diagram: Diagram,
    reference: Diagram,
    ax,
    *,
    direction: Direction,
    dims: Sequence[int] = (0, 1),
    coords: Coords = "birth_death",
    reference_label: str = "reference",
    frame: DiagramFrame | None = None,
    style: PHStyle = DEFAULT_STYLE,
) -> tuple[DiagramPlot, DiagramPlot]:
    """`diagram` in color over `reference` (hollow gray), on one shared frame."""
    frame = frame or DiagramFrame.fit([diagram, reference], dims, direction, coords)
    ref = DiagramPlot(ax, frame, dims=dims, role="reference", style=style, draw_frame=False)
    main = DiagramPlot(ax, frame, dims=dims, style=style)
    ref.update(reference)
    main.update(diagram)
    _diagram_legend(ax, direction, style, reference_label)
    return main, ref


# ─────────────────────────────────────────────────────────────────────────────
# 4. Curve drawer: Betti curves, VPD-on-a-grid, any 1D summary per H_k
# ─────────────────────────────────────────────────────────────────────────────

CurveKind = Literal["absolute", "difference"]


class CurvePlot:
    """One line per H_k over a fixed grid; optional dashed reference drawn once.

    kind="difference" adds a zero line and keeps the y range symmetric. If ylim is not
    given, it is fixed from the first update() and then left alone.
    """

    def __init__(
        self,
        ax,
        grid: np.ndarray,
        *,
        dims: Sequence[int] = (0, 1),
        kind: CurveKind = "absolute",
        reference: dict[int, np.ndarray] | None = None,
        reference_label: str = "reference",
        ylim: tuple[float, float] | None = None,
        xlabel: str = r"threshold $\nu$",
        ylabel: str = r"$\beta_k(\nu)$",
        legend: bool = True,
        style: PHStyle = DEFAULT_STYLE,
    ):
        self.ax, self.grid, self.dims, self.kind, self.style = ax, np.asarray(grid), tuple(dims), kind, style
        self._ylim_fixed = ylim is not None

        if kind == "difference":
            ax.axhline(0.0, color=style.frame_color, linewidth=1.0, zorder=1)
        if reference is not None:
            for k in self.dims:
                ax.plot(self.grid, reference[k], color=style.colors[k], linewidth=style.line_width * 0.6,
                        linestyle="--", alpha=0.55, zorder=2)
        self.lines = {
            k: ax.plot(self.grid, np.full_like(self.grid, np.nan, dtype=float), color=style.colors[k],
                       linewidth=style.line_width, label=homology_label(k), zorder=3)[0]
            for k in self.dims
        }
        if reference is not None:
            ax.plot([], [], color=style.ink, linestyle="--", linewidth=style.line_width * 0.6, label=reference_label)

        style_axis(ax, style)
        ax.set_xlim(self.grid[0], self.grid[-1])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if legend:
            _legend(ax, style, loc="upper right")

    def update(self, values: dict[int, np.ndarray]) -> None:
        for k, line in self.lines.items():
            line.set_ydata(values[k])
        if not self._ylim_fixed:
            self._fix_ylim(values)

    def _fix_ylim(self, values: dict[int, np.ndarray]) -> None:
        top = max(float(np.nanmax(np.abs(values[k]))) for k in self.dims) or 1.0
        self.ax.set_ylim((-1.1 * top, 1.1 * top) if self.kind == "difference" else (0.0, 1.05 * top))
        self._ylim_fixed = True


def plot_curves(
    grid: np.ndarray,
    values: dict[int, np.ndarray],
    ax,
    **kwargs,
) -> CurvePlot:
    """One-shot curves. Same options as CurvePlot."""
    plot = CurvePlot(ax, grid, dims=kwargs.pop("dims", tuple(values)), **kwargs)
    plot.update(values)
    return plot


def plot_curve_family(
    grid: np.ndarray,
    family: np.ndarray,
    params: np.ndarray,
    ax,
    *,
    dim: int,
    param_label: str,
    kind: CurveKind = "absolute",
    xlabel: str = r"threshold $\nu$",
    ylabel: str | None = None,
    colorbar: bool = True,
    style: PHStyle = DEFAULT_STYLE,
):
    """Many curves for one H_k (family[i] at params[i]), shaded light -> dark by parameter."""
    family, params = np.asarray(family), np.asarray(params)
    if family.shape != (len(params), len(grid)):
        raise ValueError(f"family shape {family.shape} != ({len(params)}, {len(grid)})")
    cmap, norm = style.family_cmap(), Normalize(params.min(), params.max())

    if kind == "difference":
        ax.axhline(0.0, color=style.frame_color, linewidth=1.0, zorder=1)
    for p, curve in zip(params, family):
        ax.plot(grid, curve, color=cmap(norm(p)), linewidth=style.line_width * 0.7)

    style_axis(ax, style)
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel or (rf"$\Delta\beta_{dim}(\nu)$" if kind == "difference" else rf"$\beta_{dim}(\nu)$"))
    ax.set_title(homology_label(dim), color=style.ink, fontsize=style.font_size + 1)
    if colorbar:
        cb = ax.figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
        cb.set_label(param_label, color=style.ink)
        cb.ax.tick_params(colors=style.ink, labelsize=style.font_size - 1)
        cb.outline.set_visible(False)
    return ax


# ─────────────────────────────────────────────────────────────────────────────
# 5. Gudhi view: persistence density (static, single diagram)
# ─────────────────────────────────────────────────────────────────────────────

def plot_density(
    diagram: Diagram,
    ax,
    *,
    direction: Direction,
    dim: int,
    nbins: int = 200,
    bw_method=None,
    max_intervals: int = 5000,
    cmap: str = "Blues",
    style: PHStyle = DEFAULT_STYLE,
):
    """Gaussian KDE of one H_k in the (birth, death) plane via gudhi.plot_persistence_density.
    Essential classes are excluded (they have no finite death)."""
    import gudhi

    pairs = _oriented(diagram.finite(dim), direction)
    gudhi.plot_persistence_density(
        pairs, axes=ax, nbins=nbins, bw_method=bw_method, max_intervals=max_intervals,
        cmap=plt.get_cmap(cmap), legend=True, fontsize=style.font_size,
    )
    if direction == "superlevel":
        _show_in_nu(ax, "both")
    _restyle_gudhi(ax, style, xlabel="birth", ylabel="death", title=f"{homology_label(dim)} density")
    return ax


def _oriented(pairs: np.ndarray, direction: Direction) -> np.ndarray:
    """Pairs in Gudhi's sublevel orientation: superlevel of f is sublevel of -f."""
    return -pairs if direction == "superlevel" else pairs


def _show_in_nu(ax, axis: Literal["x", "y", "both"]) -> None:
    """Undo the negation visually after drawing a superlevel diagram with Gudhi: relabel
    ticks as nu = -value and invert the axis so nu still increases left to right / upward."""
    fmt = FuncFormatter(lambda v, _: f"{-v:g}" if v != 0 else "0")
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)
        ax.invert_xaxis()
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)
        ax.invert_yaxis()


def _restyle_gudhi(ax, style: PHStyle, *, xlabel: str, ylabel: str, title: str = "") -> None:
    """Bring Gudhi's defaults (large fonts, its own titles) in line with the rest of the file."""
    style_axis(ax, style)
    ax.set_xlabel(xlabel, fontsize=style.font_size)
    ax.set_ylabel(ylabel, fontsize=style.font_size)
    ax.set_title(title, color=style.ink, fontsize=style.font_size + 1)
    if ax.get_legend() is not None:
        for text in ax.get_legend().get_texts():
            text.set_color(style.ink)
            text.set_fontsize(style.font_size - 1)

"""Pitch plotting helpers (mplsoccer, StatsBomb 120 x 80 frame)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter
from mplsoccer import Pitch


def pitch(ax=None, figsize=(8, 5.5), **kwargs):
    p = Pitch(pitch_type="statsbomb", line_zorder=2, **kwargs)
    if ax is None:
        fig, ax = p.draw(figsize=figsize)
    else:
        p.draw(ax=ax)
    return p, ax


def _count_ticks(vmin: float, vmax: float) -> list[float]:
    """0, 1, 10, 100, ... between vmin and vmax (real counts, for a log colour bar)."""
    ticks, t = [0.0], 1.0
    while t <= vmax:
        ticks.append(t)
        t *= 10
    return [t for t in ticks if t >= vmin]


def grid_heatmap(grid: np.ndarray, ax=None, title: str | None = None, cmap="viridis", annotate=False,
                 fmt="{:.2f}", vmin=None, vmax=None, colorbar=True, scale: str = "linear",
                 cbar_label: str | None = None, cbar_orientation: str = "vertical",
                 edgecolor="#22312b", linewidth: float = 0.5, pitch_kwargs: dict | None = None,
                 nan_hatch: bool = False):
    """Plot a (ny, nx) grid (as returned by ``count_grid``) over the pitch.

    scale="log" is meant for counts: a symmetric log colour scale (linear between 0 and 1) so that
    cells with 0 stay visible, with colour bar ticks in real counts (0, 1, 10, 100, ...). In log
    scale vmin defaults to 0; pass e.g. vmin=100 when every cell has many counts, for more contrast.
    NaN cells (no data) are left white (only the grid shows); nan_hatch=True adds grey hatching.
    Returns the axis; the colour bar (if any) is in ``ax.colorbar``.
    """
    p, ax = pitch(ax=ax, **(pitch_kwargs or {}))
    ny, nx = grid.shape
    stat = p.bin_statistic(np.array([0.0]), np.array([0.0]), statistic="count", bins=(nx, ny))
    stat["statistic"] = grid

    finite = grid[np.isfinite(grid)]
    lo = vmin if vmin is not None else (finite.min() if finite.size else 0.0)
    hi = vmax if vmax is not None else (finite.max() if finite.size else 1.0)
    if scale == "log":
        norm = SymLogNorm(linthresh=1.0, linscale=0.5, vmin=0.0 if vmin is None else vmin, vmax=max(hi, 1.0), base=10)
    elif scale == "linear":
        norm = Normalize(vmin=lo, vmax=hi)
    else:
        raise ValueError(f"scale must be 'linear' or 'log', got {scale!r}")

    pcm = p.heatmap(stat, ax=ax, cmap=cmap, norm=norm, edgecolors=edgecolor, linewidth=linewidth)

    # NaN cells: optional grey hatching (otherwise left white)
    xg, yg = stat["x_grid"], stat["y_grid"]
    for iy, ix in zip(*np.where(~np.isfinite(grid)) if nan_hatch else ()):
        x0, x1 = sorted((xg[iy, ix], xg[iy, ix + 1]))
        y0, y1 = sorted((yg[iy, ix], yg[iy + 1, ix]))
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="white", edgecolor="#b0b0b0",
                               hatch="////", linewidth=0, zorder=pcm.get_zorder() + 0.1))

    if annotate:
        stat["statistic"] = np.vectorize(lambda v: fmt.format(v))(grid)
        p.label_heatmap(stat, ax=ax, color="white", fontsize=6, ha="center", va="center",
                        str_format="{}")
    ax.colorbar = None
    if colorbar:
        kw = dict(shrink=0.7) if cbar_orientation == "vertical" else dict(fraction=0.06, pad=0.03, aspect=30)
        cb = plt.colorbar(pcm, ax=ax, orientation=cbar_orientation, **kw)
        cb.outline.set_linewidth(linewidth)
        if scale == "log":
            cb.locator = FixedLocator(_count_ticks(norm.vmin, norm.vmax))
            cb.formatter = FuncFormatter(lambda v, _: f"{v:,.0f}")
            cb.minorticks_off()
            cb.update_ticks()
        if cbar_label:
            cb.set_label(cbar_label)
        ax.colorbar = cb
    if title:
        ax.set_title(title)
    return ax

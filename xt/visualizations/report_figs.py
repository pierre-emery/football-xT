"""The figures of the report, at ICML size.

Each function takes already computed arrays (from ``xt.features``) and returns the figure, with no
title in the figure (the LaTeX caption plays that role). Save with ``save_report_fig(fig, REPO_ROOT / "report" / "figures" / name)``.
"""
from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np

from ..data.clean import PITCH_X, PITCH_Y
from .pitch import grid_heatmap
from .style import COL_W, PAGE_W, report_style

PITCH_KW = dict(line_color="#9a9a9a", linewidth=0.6, pad_top=0.5, pad_bottom=0.5, pad_left=0.5, pad_right=0.5)
HEAT_KW = dict(edgecolor="white", linewidth=0.5, cbar_orientation="horizontal", pitch_kwargs=PITCH_KW)


def fig_goal_rate_noise(n_shots: np.ndarray, n_goals: np.ndarray, sum_xg: np.ndarray, vmax: float = 0.4):
    """Three panels on the grid: shots per cell (log scale), empirical goal rate, mean StatsBomb xG.

    n_shots, n_goals, sum_xg: (ny, nx) grids from ``count_grid`` (non-penalty shots; goals and
    StatsBomb xG as weights). Cells without a shot stay white in (b) and (c).
    Same look as the notebook figures (dark grid, light pitch lines), colour bars below the panels.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(n_shots > 0, n_goals / n_shots, np.nan)
        mean_xg = np.where(n_shots > 0, sum_xg / n_shots, np.nan)
    kw = dict(edgecolor="#22312b", linewidth=0.5, cbar_orientation="horizontal",
              pitch_kwargs=dict(linewidth=1.0, pad_top=0.5, pad_bottom=0.5, pad_left=0.5, pad_right=0.5))
    with report_style():
        fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 2.0))
        grid_heatmap(n_shots, ax=axes[0], cmap="magma", scale="log", cbar_label="shots per cell (log scale)", **kw)
        grid_heatmap(rate, ax=axes[1], cmap="viridis", vmin=0, vmax=vmax, cbar_label="goals / shots", **kw)
        grid_heatmap(mean_xg, ax=axes[2], cmap="viridis", vmin=0, vmax=vmax, cbar_label="mean StatsBomb xG", **kw)
        for ax, lab in zip(axes, "abc"):
            ax.set_title(f"({lab})", pad=2)
            ax.colorbar.ax.tick_params(length=2, pad=1)
        fig.subplots_adjust(wspace=0.12, left=0.01, right=0.99, top=0.92, bottom=0.02)
    return fig


def _n_cells(grid_label: str) -> int:
    nx, ny = map(int, re.findall(r"\d+", grid_label)[:2])
    return nx * ny


def fig_transition_sparsity(sparsity):
    """Sparsity of the count estimate of T against the number of cells M (one column, 2 panels):
    (a) share of pairs never observed, (b) share of observed pairs seen fewer than 5 times.

    sparsity: DataFrame with one row per (grid, data set) and columns ``grid`` ("16x12"), ``data``
    (legend label), ``observed_pairs`` (share of pairs seen at least once) and ``pairs_seen_<5``
    (share of observed pairs seen fewer than 5 times), as built in 01_eda section 6.
    """
    d = sparsity.assign(M=sparsity["grid"].map(_n_cells))
    ticks = sorted(d["M"].unique())
    with report_style():
        fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.75), sharey=True)
        for (name, s), color, marker in zip(d.groupby("data", sort=False), ["#1b9e77", "#d95f02", "#7570b3"], "o^s"):
            s = s.sort_values("M")
            axes[0].plot(s["M"], 1 - s["observed_pairs"], marker=marker, ms=3, color=color, label=name)
            axes[1].plot(s["M"], s["pairs_seen_<5"], marker=marker, ms=3, color=color)
        for ax, t in zip(axes, ["(a)", "(b)"]):
            ax.set_xscale("log")
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(m) for m in ticks])
            ax.minorticks_off()
            ax.set_title(t, pad=2)
            ax.set_ylim(0, 1)
            ax.set_xlabel("number of cells $M$")
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("share of $(s, s')$ pairs")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.55, 1.13), fontsize=6.5, handlelength=1.5, columnspacing=0.8)
        fig.subplots_adjust(wspace=0.12)
    return fig


def fig_transition_rows(T: np.ndarray, cells=((8, 3), (13, 6)), nx: int = 16, ny: int = 12):
    """Rows of the count estimate of T from two starting cells (one column, 2 panels).

    T: (nx*ny, nx*ny) counts of successful moves (``transition_counts`` or equivalent);
    cells: (ix, iy) of the starting cells, marked with a red dot; panels (a), (b), ... in that order.
    Each row is normalised to sum to 1. The number of moves of each row goes in the LaTeX caption.
    """
    with report_style():
        fig, axes = plt.subplots(1, len(cells), figsize=(COL_W, 1.45))
        for ax, (ix, iy), lab in zip(np.atleast_1d(axes), cells, "abcdef"):
            row = T[iy * nx + ix].reshape(ny, nx)
            n = int(row.sum())
            grid_heatmap(row / n, ax=ax, cmap="Blues", vmin=0, cbar_label=r"$\hat T(s, s')$", **HEAT_KW)
            ax.colorbar.locator = plt.MaxNLocator(3)
            ax.colorbar.update_ticks()
            ax.scatter((ix + 0.5) * PITCH_X / nx, (iy + 0.5) * PITCH_Y / ny, c="red", s=8, lw=0, zorder=5)
            ax.set_title(f"({lab})", pad=2)
        fig.subplots_adjust(wspace=0.12)
    return fig

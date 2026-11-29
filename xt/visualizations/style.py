"""Matplotlib style for the report figures (ICML 2018 two-column template)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

COL_W = 3.25    # one column, inches
PAGE_W = 6.75   # full text width (figure*), inches

REPORT_RC = {
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "font.family": "serif", "mathtext.fontset": "cm",
    "axes.linewidth": 0.5, "lines.linewidth": 1.0, "patch.linewidth": 0.5, "hatch.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "grid.linewidth": 0.5, "axes.grid": False,
    "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,   # embed TrueType fonts (no Type 3) in the PDF
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
}


def report_style():
    """Context manager: ``with report_style(): fig = ...``. Only changes rcParams inside the block."""
    return plt.rc_context(REPORT_RC)


def save_report_fig(fig, path, formats=("pdf", "png")):
    """Save a report figure as path.pdf and path.png. The style must also be active when saving:
    it sets the PDF font type and the tight bounding box."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with report_style():
        for ext in formats:
            fig.savefig(path.with_suffix(f".{ext}"))

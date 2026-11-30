"""Exploratory xT run on World Cup 2022, using StatsBomb xG."""
from pathlib import Path
import sys

# Allow running this file directly from the repository.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from xt.data.clean import load_actions
from xt.features.grid import action_probabilities, move_cells, transition_counts, add_cells
from xt.models import BasicXT
from xt.visualizations.pitch import grid_heatmap


def main():
    # Recent validation data: this is a demonstration, not a final evaluation.
    actions = load_actions([(43, 106)])
    nx, ny = 16, 12
    probabilities = action_probabilities(actions, nx, ny, open_play=True)
    moves = move_cells(actions, nx, ny, open_play=True)

    # Keep failures in the denominator of T.
    counts = transition_counts(moves, nx, ny)
    n_moves = probabilities["n_moves"].flatten()
    transition = np.divide(counts, n_moves[:, None],
                           out=np.zeros_like(counts), where=n_moves[:, None] > 0)

    shots = actions[actions["type"].eq("Shot") & ~actions["set_piece"]
                    & actions["sub_type"].ne("Penalty")].copy()
    shots = add_cells(shots, nx, ny)
    mean_xg = shots.groupby("cell")["shot_xg"].mean()
    # Explicit baseline choice: cells without shots have zero immediate shot value.
    # Future threat can still reach them through T.
    xg = mean_xg.reindex(range(nx * ny), fill_value=0).to_numpy()
    shot_probability = np.nan_to_num(probabilities["s"].flatten(), nan=0.0)

    model = BasicXT(nx=nx, ny=ny).fit(xg, transition, shot_probability)
    output = Path(__file__).resolve().parents[1] / "figures"
    output.mkdir(exist_ok=True)
    pd.DataFrame(model.grid_).to_csv(output / "basic_xt_wc2022.csv", index=False)
    ax = grid_heatmap(model.grid_, title="Basic xT - World Cup 2022 (StatsBomb xG)",
                      cbar_label="xT", vmin=0)
    ax.figure.savefig(output / "basic_xt_wc2022.png", dpi=180, bbox_inches="tight")
    plt.close(ax.figure)

    print(f"Matches: {actions.match_id.nunique()} | moves: {len(moves)} | shots: {len(shots)}")
    print(f"Cells without shots: {(~np.isin(np.arange(nx * ny), mean_xg.index)).sum()}/{nx * ny}")
    print(f"Converged: {model.converged_} | iterations: {model.n_iter_} | last change: {model.error_:.2e}")
    print(f"xT range: {model.xt_.min():.6f} to {model.xt_.max():.6f}")
    print(f"Bellman residual: {np.max(np.abs(model.xt_ - (model.shot_value_ + (1-model.s_) * (model.T_ @ model.xt_)))):.2e}")
    print("Grid (top to bottom, attack left to right):")
    print(np.array2string(model.grid_, precision=4, suppress_small=True))
    print(f"Saved: {output / 'basic_xt_wc2022.png'}")


if __name__ == "__main__":
    main()

"""Basic (count-based, frequentist) xT of Singh (2019).

    xT(z) = s(z) * g(z) + m(z) * sum_z' T[z, z'] * xT(z')

with s the shot probability, g the goal probability given a shot, m = 1 - s and
T[z, z'] = (# successful moves z -> z') / (# moves started in z). Failed moves lead to an
absorbing state (value 0), so rows of T sum to the move success rate.
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd

from ..features.grid import (action_probabilities, add_cells, cell_index, move_cells,
                             transition_counts)


@dataclass
class BasicXT:
    nx: int = 16
    ny: int = 12
    open_play: bool = True
    tol: float = 1e-8
    max_iter: int = 1000

    def fit(self, xg, transition_matrix, shot_probability) -> "BasicXT":
        """Compute xT from quantities already estimated on the same pitch grid.

        xg: P(goal | shot), one value per cell, from any chosen xG model.
            For shot-level predictions, average them by starting cell first.
        shot_probability: P(shot | action), one value per cell.
        transition_matrix: successful moves from i to j / ALL moves from i.
            Its rows sum to at most 1; missing mass represents failed moves.
            Do not normalise over successful moves only.

        Cell grids have shape (ny, nx), or are flat arrays of length nx * ny.
        Flat cell IDs follow row order: cell = iy * nx + ix.
        Missing estimates must be handled before calling fit (no NaN allowed).
        """
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError("nx and ny must be positive.")
        if not np.isfinite(self.tol) or self.tol <= 0 or self.max_iter < 1:
            raise ValueError("tol must be positive and max_iter must be at least 1.")

        n_cells = self.nx * self.ny
        cell_arrays = []
        for name, values in (("xg", xg), ("shot_probability", shot_probability)):
            values = np.asarray(values, dtype=float)
            if values.shape not in ((self.ny, self.nx), (n_cells,)):
                raise ValueError(f"{name} must have shape (ny, nx) or (nx * ny,).")
            if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
                raise ValueError(f"{name} must contain finite probabilities between 0 and 1.")
            # Flatten the grid so each entry corresponds to a matrix row.
            cell_arrays.append(values.flatten())

        transition = np.asarray(transition_matrix, dtype=float)
        if transition.shape != (n_cells, n_cells):
            raise ValueError("transition_matrix must have shape (nx * ny, nx * ny).")
        if not np.all(np.isfinite(transition)) or np.any(transition < 0):
            raise ValueError("transition_matrix must contain finite, non-negative probabilities.")
        if np.any(transition.sum(axis=1) > 1 + 1e-12):
            raise ValueError("Each transition_matrix row must sum to at most 1.")

        self.g_, self.s_ = cell_arrays
        self.T_ = transition.copy()
        self.shot_value_ = self.s_ * self.g_
        self.xt_ = np.zeros(n_cells)
        self.converged_ = False

        # Start with zero future threat, then propagate it through the moves.
        for iteration in range(1, self.max_iter + 1):
            future_value = self.T_ @ self.xt_
            new_xt = self.shot_value_ + (1 - self.s_) * future_value
            self.error_ = float(np.max(np.abs(new_xt - self.xt_)))
            self.xt_ = new_xt
            self.n_iter_ = iteration
            if self.error_ < self.tol:
                self.converged_ = True
                break

        if not self.converged_:
            warnings.warn("xT did not converge: increase max_iter or check the inputs.",
                          RuntimeWarning, stacklevel=2)
        return self

    @property
    def grid_(self) -> np.ndarray:
        """xT values as a (ny, nx) grid, ready for ``grid_heatmap``."""
        return self.xt_.reshape(self.ny, self.nx)

    def value(self, x, y) -> np.ndarray:
        """xT of the cell containing each (x, y) position."""
        ix, iy = cell_index(x, y, self.nx, self.ny)
        return self.xt_[iy * self.nx + ix]

    def score_moves(self, actions: pd.DataFrame) -> pd.DataFrame:
        """xT gained by each successful move: xT(end cell) - xT(start cell). Failed moves get 0."""
        moves = move_cells(actions, self.nx, self.ny, self.open_play)
        ok = moves["success"].eq(True) & (moves["end_cell"] >= 0)
        end_cell = moves["end_cell"].clip(lower=0).to_numpy(int)
        gain = np.where(ok, self.xt_[end_cell] - self.xt_[moves["cell"].to_numpy(int)], 0.0)
        return moves.assign(xt_gain=gain)


def xt_inputs(actions: pd.DataFrame, nx: int = 16, ny: int = 12, open_play: bool = True,
              xg: str | np.ndarray = "empirical") -> dict[str, np.ndarray]:
    """Count-based inputs of ``BasicXT.fit`` estimated from an action table.

    shot_probability: s(z) = shots / (shots + moves) started in z (open-play shots, no penalties).
    transition_matrix: T[z, z'] = successful moves z -> z' / ALL moves started in z (failures stay in
        the denominator, so rows sum to the move success rate).
    xg, the goal probability given a shot, one value per cell:
        * "empirical": goals / shots in the cell (the classic, noisy estimate);
        * a column name of ``actions`` holding a per-shot xG (e.g. "shot_xg"): mean over the cell's shots;
        * an array of shape (ny, nx) or (nx * ny,): used as is (e.g. a model evaluated at the cell centres).
    Cells without any data (no action, or no shot for g) get 0: zero immediate shot value, explicit
    baseline choice (future threat can still flow into them through T).
    Also returns the raw counts (n_moves, n_shots) for inspection.
    """
    n_cells = nx * ny
    probs = action_probabilities(actions, nx, ny, open_play)
    moves = move_cells(actions, nx, ny, open_play)
    n_moves = probs["n_moves"].reshape(-1)
    counts = transition_counts(moves, nx, ny)
    transition = np.divide(counts, n_moves[:, None], out=np.zeros_like(counts), where=n_moves[:, None] > 0)
    shot_probability = np.nan_to_num(probs["s"].reshape(-1), nan=0.0)

    if isinstance(xg, str) and xg == "empirical":
        g = np.nan_to_num(probs["g"].reshape(-1), nan=0.0)
    elif isinstance(xg, str):
        shots = actions[actions["type"].eq("Shot") & actions["sub_type"].ne("Penalty")]
        if open_play:
            shots = shots[~shots["set_piece"]]
        cells = add_cells(shots, nx, ny)
        g = cells.groupby("cell")[xg].mean().reindex(range(n_cells), fill_value=0.0).to_numpy()
    else:
        g = np.asarray(xg, dtype=float).reshape(-1)
        if g.shape != (n_cells,):
            raise ValueError("xg array must have shape (ny, nx) or (nx * ny,).")
    return {"xg": g, "transition_matrix": transition, "shot_probability": shot_probability,
            "n_moves": n_moves, "n_shots": probs["n_shots"].reshape(-1)}

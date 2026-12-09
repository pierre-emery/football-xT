"""M1: kernel-smoothed move transition probabilities."""
from __future__ import annotations

import numpy as np


def _validate_counts(counts, loss_counts, nx: int, ny: int):
    if nx <= 0 or ny <= 0:
        raise ValueError("nx and ny must be positive.")
    n_cells = nx * ny
    counts = np.asarray(counts, dtype=float)
    loss_counts = np.asarray(loss_counts, dtype=float)
    if counts.shape != (n_cells, n_cells):
        raise ValueError("counts must have shape (nx * ny, nx * ny).")
    if loss_counts.shape != (n_cells,):
        raise ValueError("loss_counts must have shape (nx * ny,).")
    if (not np.all(np.isfinite(counts)) or not np.all(np.isfinite(loss_counts))
            or np.any(counts < 0) or np.any(loss_counts < 0)):
        raise ValueError("counts and loss_counts must be finite and non-negative.")
    return counts, loss_counts


def _kernel(nx: int, ny: int, sigma: float) -> np.ndarray:
    n_cells = nx * ny
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("kernel bandwidths must be finite and non-negative.")
    if sigma == 0:
        return np.eye(n_cells)

    y, x = np.indices((ny, nx))
    coordinates = np.column_stack((x.ravel(), y.ravel()))
    distance_squared = np.sum(
        (coordinates[:, None, :] - coordinates[None, :, :]) ** 2, axis=2
    )
    weights = np.exp(-distance_squared / (2 * sigma**2))
    return weights / weights.sum(axis=1, keepdims=True)


class KernelTransition:
    """Estimate move outcomes using spatial smoothing of origins and destinations.

    ``transition_matrix_`` is conditional on a non-shot move, matching the
    transition-matrix convention used by :class:`xt.models.BasicXT`. Failed moves
    are represented by ``loss_probability_`` and are not renormalized away.
    """

    def __init__(self, nx: int = 16, ny: int = 12, sigma_origin: float = 1.0,
                 sigma_destination: float = 1.0):
        self.nx = nx
        self.ny = ny
        self.sigma_origin = sigma_origin
        self.sigma_destination = sigma_destination

    def fit(self, counts, loss_counts) -> "KernelTransition":
        counts, loss_counts = _validate_counts(counts, loss_counts, self.nx, self.ny)
        origin_kernel = _kernel(self.nx, self.ny, self.sigma_origin)
        destination_kernel = _kernel(self.nx, self.ny, self.sigma_destination)

        smoothed_counts = origin_kernel @ counts @ destination_kernel
        smoothed_losses = origin_kernel @ loss_counts
        totals = smoothed_counts.sum(axis=1) + smoothed_losses
        pooled_counts = np.concatenate((counts.sum(axis=0), [loss_counts.sum()]))
        pooled_total = pooled_counts.sum()
        if pooled_total <= 0:
            raise ValueError("at least one move outcome is required to fit the kernel model.")
        pooled_probability = pooled_counts / pooled_total

        self.outcome_probabilities_ = np.zeros((self.nx * self.ny, self.nx * self.ny + 1))
        observed = totals > 0
        self.outcome_probabilities_[observed, :-1] = (
            smoothed_counts[observed] / totals[observed, None]
        )
        self.outcome_probabilities_[observed, -1] = smoothed_losses[observed] / totals[observed]
        self.outcome_probabilities_[~observed] = pooled_probability
        self.transition_matrix_ = self.outcome_probabilities_[:, :-1]
        self.loss_probability_ = self.outcome_probabilities_[:, -1]
        self.smoothed_counts_ = smoothed_counts
        self.smoothed_loss_counts_ = smoothed_losses
        self.pooled_outcome_probability_ = pooled_probability
        self.unobserved_rows_ = np.flatnonzero(~observed)
        self.converged_ = True
        return self

"""M3: directed move-outcome softmax with undirected-grid graphical regularization."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def _validate_counts(counts, loss_counts):
    counts = np.asarray(counts, dtype=float)
    loss_counts = np.asarray(loss_counts, dtype=float)
    if counts.ndim != 2 or counts.shape[0] != counts.shape[1]:
        raise ValueError("counts must be a square origin-by-destination matrix.")
    if loss_counts.shape != (counts.shape[0],):
        raise ValueError("loss_counts must have shape (n_cells,).")
    if (not np.all(np.isfinite(counts)) or not np.all(np.isfinite(loss_counts))
            or np.any(counts < 0) or np.any(loss_counts < 0)):
        raise ValueError("counts and loss_counts must be finite and non-negative.")
    return counts, loss_counts


def _grid_laplacian(nx: int, ny: int) -> np.ndarray:
    n_cells = nx * ny
    adjacency = np.zeros((n_cells, n_cells))
    for iy in range(ny):
        for ix in range(nx):
            cell = iy * nx + ix
            for dx, dy in ((1, 0), (0, 1)):
                jx, jy = ix + dx, iy + dy
                if jx < nx and jy < ny:
                    neighbour = jy * nx + jx
                    adjacency[cell, neighbour] = adjacency[neighbour, cell] = 1.0
    return np.diag(adjacency.sum(axis=1)) - adjacency


class StructuredTransition:
    """Fit a displacement, destination, low-rank, and spatial-loss softmax model.

    The transition likelihood uses directed origin-to-destination outcomes.
    Spatial penalties couple cells through the undirected grid-neighbor graph
    Laplacian. The 193rd outcome is
    move loss; ``transition_matrix_`` contains only the 192 destination
    probabilities, as expected by ``BasicXT``.
    """

    def __init__(self, nx: int = 16, ny: int = 12, rank: int = 1,
                 displacement_penalty: float = 1.0, destination_precision: float = 1.0,
                 loss_precision: float = 1.0, factor_penalty: float = 10.0,
                 mrf_epsilon: float = 0.01, max_iter: int = 1200, tol: float = 1e-7,
                 random_state: int = 6269):
        self.nx = nx
        self.ny = ny
        self.rank = rank
        self.displacement_penalty = displacement_penalty
        self.destination_precision = destination_precision
        self.loss_precision = loss_precision
        self.factor_penalty = factor_penalty
        self.mrf_epsilon = mrf_epsilon
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, counts, loss_counts) -> "StructuredTransition":
        counts, loss_counts = _validate_counts(counts, loss_counts)
        if self.nx <= 0 or self.ny <= 0 or counts.shape != (self.nx * self.ny,) * 2:
            raise ValueError("counts shape must match a positive nx-by-ny grid.")
        if not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError("rank must be a positive integer.")
        penalties = (self.displacement_penalty, self.destination_precision, self.loss_precision,
                     self.factor_penalty, self.mrf_epsilon)
        if not all(np.isfinite(value) and value > 0 for value in penalties):
            raise ValueError("all regularization parameters must be finite and positive.")
        if self.max_iter < 1 or not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("max_iter and tol must be positive.")

        n_cells = self.nx * self.ny
        n_displacements = (2 * self.nx - 1) * (2 * self.ny - 1)
        y, x = np.indices((self.ny, self.nx))
        coordinates = np.column_stack((x.ravel(), y.ravel()))
        delta = coordinates[None, :, :] - coordinates[:, None, :]
        displacement_index = ((delta[:, :, 0] + self.nx - 1) * (2 * self.ny - 1)
                              + delta[:, :, 1] + self.ny - 1)
        laplacian = _grid_laplacian(self.nx, self.ny)
        spatial_precision = laplacian + self.mrf_epsilon * np.eye(n_cells)
        row_totals = counts.sum(axis=1) + loss_counts

        f_end = n_displacements
        b_end = f_end + n_cells
        alpha_end = b_end + n_cells
        u_end = alpha_end + n_cells * self.rank
        n_parameters = u_end + n_cells * self.rank

        def unpack(parameters):
            f = parameters[:f_end]
            b = parameters[f_end:b_end]
            alpha = parameters[b_end:alpha_end]
            u = parameters[alpha_end:u_end].reshape(n_cells, self.rank)
            v = parameters[u_end:].reshape(n_cells, self.rank)
            return f, b, alpha, u, v

        def objective(parameters):
            f, b, alpha, u, v = unpack(parameters)
            logits = f[displacement_index] + b[None, :] + u @ v.T
            probabilities = softmax(np.column_stack((logits, alpha)), axis=1)
            normalizer = logsumexp(np.column_stack((logits, alpha)), axis=1)
            value = (np.dot(row_totals, normalizer) - np.sum(counts * logits)
                     - np.dot(loss_counts, alpha))

            grad_logits = row_totals[:, None] * probabilities[:, :-1] - counts
            grad_alpha = row_totals * probabilities[:, -1] - loss_counts
            grad_f = np.bincount(displacement_index.ravel(), weights=grad_logits.ravel(),
                                 minlength=n_displacements)
            grad_b = grad_logits.sum(axis=0)
            grad_u = grad_logits @ v
            grad_v = grad_logits.T @ u

            value += 0.5 * self.displacement_penalty * np.dot(f, f)
            grad_f += self.displacement_penalty * f
            value += 0.5 * self.destination_precision * b @ spatial_precision @ b
            grad_b += self.destination_precision * spatial_precision @ b
            value += 0.5 * self.loss_precision * alpha @ spatial_precision @ alpha
            grad_alpha += self.loss_precision * spatial_precision @ alpha
            value += 0.5 * self.factor_penalty * (np.sum(u**2) + np.sum(v**2))
            grad_u += self.factor_penalty * u
            grad_v += self.factor_penalty * v

            gradient = np.concatenate((grad_f, grad_b, grad_alpha, grad_u.ravel(), grad_v.ravel()))
            return float(value), gradient

        rng = np.random.default_rng(self.random_state)
        initial = np.zeros(n_parameters)
        initial[b_end:alpha_end] = np.log(
            (loss_counts + 0.5) / (counts.sum(axis=1) + 0.5) * n_cells
        )
        initial[alpha_end:u_end] = rng.normal(0.0, 0.01, n_cells * self.rank)
        initial[u_end:] = rng.normal(0.0, 0.01, n_cells * self.rank)
        result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                          options={"maxiter": self.max_iter, "ftol": self.tol,
                                   "gtol": self.tol, "maxls": 30})
        f, b, alpha, u, v = unpack(result.x)
        logits = f[displacement_index] + b[None, :] + u @ v.T
        self.outcome_probabilities_ = softmax(np.column_stack((logits, alpha)), axis=1)
        self.transition_matrix_ = self.outcome_probabilities_[:, :-1]
        self.loss_probability_ = self.outcome_probabilities_[:, -1]
        self.displacement_effects_ = f
        self.destination_effects_ = b
        self.loss_logits_ = alpha
        self.origin_factors_ = u
        self.destination_factors_ = v
        self.optimization_ = result
        self.converged_ = bool(result.success)
        self.gradient_norm_ = float(np.linalg.norm(result.jac, ord=np.inf))
        self.objective_ = float(result.fun)
        if not self.converged_:
            warnings.warn(f"Structured transition optimization did not converge: {result.message}",
                          RuntimeWarning, stacklevel=2)
        return self

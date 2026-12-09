"""M2: Dirichlet-multinomial shrinkage toward a structured transition prior."""
from __future__ import annotations

import numpy as np


class DirichletTransition:
    """Estimate move outcomes with a row-wise Dirichlet posterior.

    ``prior_mean`` has one category per destination and a final loss category.
    The resulting successful-destination probabilities remain unnormalized when
    failures have positive probability.
    """

    def __init__(self, kappa: float = 100.0, prior_floor: float = 1e-12):
        self.kappa = kappa
        self.prior_floor = prior_floor

    def fit(self, counts, loss_counts, prior_mean) -> "DirichletTransition":
        counts = np.asarray(counts, dtype=float)
        loss_counts = np.asarray(loss_counts, dtype=float)
        prior_mean = np.asarray(prior_mean, dtype=float)
        if counts.ndim != 2 or counts.shape[0] != counts.shape[1]:
            raise ValueError("counts must be a square origin-by-destination matrix.")
        n_cells = counts.shape[0]
        if loss_counts.shape != (n_cells,):
            raise ValueError("loss_counts must have shape (n_cells,).")
        if prior_mean.shape != (n_cells, n_cells + 1):
            raise ValueError("prior_mean must have shape (n_cells, n_cells + 1).")
        if (not np.all(np.isfinite(counts)) or not np.all(np.isfinite(loss_counts))
                or not np.all(np.isfinite(prior_mean)) or np.any(counts < 0)
                or np.any(loss_counts < 0) or np.any(prior_mean < 0)):
            raise ValueError("counts, loss_counts, and prior_mean must be finite and non-negative.")
        if not np.isfinite(self.kappa) or self.kappa <= 0:
            raise ValueError("kappa must be finite and positive.")
        if not np.isfinite(self.prior_floor) or self.prior_floor <= 0:
            raise ValueError("prior_floor must be finite and positive.")
        if not np.allclose(prior_mean.sum(axis=1), 1.0, atol=1e-8):
            raise ValueError("Each prior_mean row must sum to one.")

        prior_mean = np.maximum(prior_mean, self.prior_floor)
        prior_mean /= prior_mean.sum(axis=1, keepdims=True)
        observed = np.column_stack((counts, loss_counts))
        posterior_parameters = observed + self.kappa * prior_mean
        if np.any(posterior_parameters <= 0):
            raise ValueError("kappa and prior_floor are too small for positive Dirichlet parameters.")
        self.posterior_parameters_ = posterior_parameters
        self.outcome_probabilities_ = posterior_parameters / posterior_parameters.sum(axis=1, keepdims=True)
        self.transition_matrix_ = self.outcome_probabilities_[:, :-1]
        self.loss_probability_ = self.outcome_probabilities_[:, -1]
        self.prior_mean_ = prior_mean.copy()
        self.prior_parameters_ = self.kappa * prior_mean
        self.converged_ = True
        return self

    def sample_transition(self, n_samples: int = 500, random_state=None) -> np.ndarray:
        """Draw successful-destination matrices from the fitted row-wise posterior."""
        if not hasattr(self, "posterior_parameters_"):
            raise RuntimeError("fit must be called before sample_transition.")
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")
        rng = np.random.default_rng(random_state)
        samples = np.zeros((n_samples, *self.transition_matrix_.shape))
        for sample in range(n_samples):
            draws = rng.gamma(self.posterior_parameters_, 1.0)
            draws /= draws.sum(axis=1, keepdims=True)
            samples[sample] = draws[:, :-1]
        return samples

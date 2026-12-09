"""M4: context-conditioned, hierarchically shrunk move transitions."""
from __future__ import annotations

import numpy as np


class ContextTransition:
    """Estimate context-specific move outcomes, shrinking toward a pooled prior.

    Counts are indexed by context, origin, then destination. The pooled matrix
    averages context-specific estimates using the training context distribution
    at each origin, and can be passed directly to ``BasicXT``.
    """

    def __init__(self, prior_strength: float = 100.0):
        self.prior_strength = prior_strength

    def fit(self, counts, loss_counts, prior_mean, context_names=None) -> "ContextTransition":
        counts = np.asarray(counts, dtype=float)
        loss_counts = np.asarray(loss_counts, dtype=float)
        prior_mean = np.asarray(prior_mean, dtype=float)
        if counts.ndim != 3 or counts.shape[1] != counts.shape[2]:
            raise ValueError("counts must have shape (n_contexts, n_cells, n_cells).")
        n_contexts, n_cells, _ = counts.shape
        if n_contexts < 1:
            raise ValueError("at least one context is required.")
        if loss_counts.shape != (n_contexts, n_cells):
            raise ValueError("loss_counts must have shape (n_contexts, n_cells).")
        if prior_mean.shape != (n_cells, n_cells + 1):
            raise ValueError("prior_mean must have shape (n_cells, n_cells + 1).")
        if (not np.all(np.isfinite(counts)) or not np.all(np.isfinite(loss_counts))
                or not np.all(np.isfinite(prior_mean)) or np.any(counts < 0)
                or np.any(loss_counts < 0) or np.any(prior_mean < 0)):
            raise ValueError("counts, loss_counts, and prior_mean must be finite and non-negative.")
        if not np.isfinite(self.prior_strength) or self.prior_strength <= 0:
            raise ValueError("prior_strength must be finite and positive.")
        if not np.allclose(prior_mean.sum(axis=1), 1.0, atol=1e-8):
            raise ValueError("Each prior_mean row must sum to one.")
        if context_names is None:
            context_names = tuple(str(i) for i in range(n_contexts))
        if len(context_names) != n_contexts or len(set(context_names)) != n_contexts:
            raise ValueError("context_names must contain one unique name per context.")

        outcome_counts = np.concatenate((counts, loss_counts[:, :, None]), axis=2)
        context_totals = outcome_counts.sum(axis=2)
        posterior_parameters = outcome_counts + self.prior_strength * prior_mean[None, :, :]
        context_probabilities = posterior_parameters / posterior_parameters.sum(axis=2, keepdims=True)

        global_context_weights = context_totals.sum(axis=1)
        if global_context_weights.sum() == 0:
            global_context_weights = np.full(n_contexts, 1 / n_contexts)
        else:
            global_context_weights = global_context_weights / global_context_weights.sum()
        totals_by_origin = context_totals.sum(axis=0)
        self.context_weights_ = np.broadcast_to(
            global_context_weights[:, None], (n_contexts, n_cells)
        ).copy()
        np.divide(context_totals, totals_by_origin[None, :], out=self.context_weights_,
                  where=totals_by_origin[None, :] > 0)
        self.context_outcome_probabilities_ = context_probabilities
        self.context_transition_matrices_ = context_probabilities[:, :, :-1]
        self.context_loss_probabilities_ = context_probabilities[:, :, -1]
        self.outcome_probabilities_ = np.einsum(
            "ci,cij->ij", self.context_weights_, context_probabilities
        )
        self.transition_matrix_ = self.outcome_probabilities_[:, :-1]
        self.loss_probability_ = self.outcome_probabilities_[:, -1]
        self.context_names_ = tuple(context_names)
        self.prior_mean_ = prior_mean.copy()
        self.converged_ = True
        return self

"""Shared train / validation / test split (by match) and probabilistic metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def log_loss(y, p, eps: float = 1e-12) -> float:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    d["bin"] = pd.qcut(d["p"], bins, duplicates="drop")
    return d.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))


def paired_match_bootstrap_log_loss(y, prediction, baseline_prediction, match_ids,
                                    n_resamples: int = 2000, random_state=None) -> dict:
    """Bootstrap paired log-loss differences by match, preserving action clusters."""
    y = np.asarray(y, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    baseline_prediction = np.asarray(baseline_prediction, dtype=float)
    match_ids = np.asarray(match_ids)
    if (y.ndim != 1 or prediction.shape != y.shape or baseline_prediction.shape != y.shape
            or match_ids.shape != y.shape or y.size == 0):
        raise ValueError("y, predictions, and match_ids must be non-empty aligned vectors.")
    if not np.all(np.isfinite(y)) or np.any((y < 0) | (y > 1)):
        raise ValueError("y must contain finite values between zero and one.")
    for name, probabilities in (("prediction", prediction),
                                ("baseline_prediction", baseline_prediction)):
        if (not np.all(np.isfinite(probabilities))
                or np.any((probabilities < 0) | (probabilities > 1))):
            raise ValueError(f"{name} must contain finite probabilities between zero and one.")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")
    match_codes, unique_matches = pd.factorize(match_ids, sort=False)
    if np.any(match_codes < 0):
        raise ValueError("match_ids cannot contain missing values.")
    if len(unique_matches) < 1:
        raise ValueError("at least one match is required.")

    def action_log_loss(probabilities):
        probabilities = np.clip(probabilities, 1e-12, 1 - 1e-12)
        return -(y * np.log(probabilities) + (1 - y) * np.log(1 - probabilities))

    prediction_loss = action_log_loss(prediction)
    baseline_loss = action_log_loss(baseline_prediction)
    n_matches = len(unique_matches)
    action_counts = np.bincount(match_codes, minlength=n_matches)
    prediction_sums = np.bincount(match_codes, weights=prediction_loss, minlength=n_matches)
    baseline_sums = np.bincount(match_codes, weights=baseline_loss, minlength=n_matches)
    observed_delta = float(prediction_loss.mean() - baseline_loss.mean())

    rng = np.random.default_rng(random_state)
    sampled_matches = rng.integers(0, n_matches, size=(n_resamples, n_matches))
    sampled_counts = action_counts[sampled_matches].sum(axis=1)
    deltas = (
        prediction_sums[sampled_matches].sum(axis=1)
        - baseline_sums[sampled_matches].sum(axis=1)
    ) / sampled_counts
    lower, upper = np.quantile(deltas, [0.025, 0.975])
    return {"delta": observed_delta, "ci_low": float(lower), "ci_high": float(upper)}
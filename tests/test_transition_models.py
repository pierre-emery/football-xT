import numpy as np

from xt.models import (
    BasicXT,
    ContextTransition,
    DirichletTransition,
    KernelTransition,
    StructuredTransition,
)


def test_kernel_transition_preserves_empirical_counts_and_loss_mass():
    counts = np.array([[3, 1], [0, 0]], dtype=float)
    losses = np.array([4, 0], dtype=float)

    model = KernelTransition(nx=2, ny=1, sigma_origin=0, sigma_destination=0)
    model.fit(counts, losses)

    np.testing.assert_allclose(model.transition_matrix_[0], [3 / 8, 1 / 8])
    np.testing.assert_allclose(model.outcome_probabilities_[1], [0.375, 0.125, 0.5])
    np.testing.assert_allclose(model.loss_probability_, [0.5, 0.5])
    np.testing.assert_allclose(model.outcome_probabilities_.sum(axis=1), 1)
    np.testing.assert_array_equal(model.unobserved_rows_, [1])


def test_dirichlet_transition_uses_prior_and_returns_posterior_draws():
    counts = np.array([[1, 0], [0, 2]], dtype=float)
    losses = np.array([1, 0], dtype=float)
    prior = np.array([[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]])

    model = DirichletTransition(kappa=2).fit(counts, losses, prior)

    np.testing.assert_allclose(model.outcome_probabilities_[0], [0.35, 0.15, 0.5])
    draws = model.sample_transition(n_samples=3, random_state=1)
    assert draws.shape == (3, 2, 2)
    assert np.all(draws >= 0)
    assert np.all(draws.sum(axis=2) <= 1)


def test_dirichlet_transition_floors_zero_prior_categories():
    counts = np.zeros((2, 2))
    losses = np.zeros(2)
    prior = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    model = DirichletTransition(kappa=2).fit(counts, losses, prior)

    assert np.all(model.prior_mean_ > 0)
    assert np.all(model.prior_parameters_ > 0)
    assert np.all(model.posterior_parameters_ > 0)
    np.testing.assert_allclose(model.prior_mean_.sum(axis=1), 1)
    draws = model.sample_transition(10, random_state=4)
    assert np.all(np.isfinite(draws))
    assert np.all(draws.sum(axis=2) <= 1)


def test_structured_transition_fits_normalized_outcomes():
    counts = np.array([[8, 2, 0, 0], [1, 6, 0, 0], [0, 0, 4, 3], [0, 0, 2, 5]],
                      dtype=float)
    losses = np.array([2, 3, 3, 1], dtype=float)

    model = StructuredTransition(nx=2, ny=2, rank=1, max_iter=300).fit(counts, losses)

    assert model.outcome_probabilities_.shape == (4, 5)
    np.testing.assert_allclose(model.outcome_probabilities_.sum(axis=1), 1)
    assert np.all(model.transition_matrix_.sum(axis=1) <= 1)
    assert np.isfinite(model.objective_)
    assert np.isfinite(model.gradient_norm_)
    xt = BasicXT(nx=2, ny=2).fit(np.full(4, 0.1), model.transition_matrix_, np.full(4, 0.2))
    assert xt.converged_


def test_context_transition_shrinks_then_averages_by_training_context():
    counts = np.zeros((2, 2, 2))
    counts[0, 0, 1] = 9
    counts[1, 0, 0] = 1
    losses = np.zeros((2, 2))
    prior = np.array([[0.25, 0.25, 0.5], [0.2, 0.2, 0.6]])

    model = ContextTransition(prior_strength=1).fit(counts, losses, prior, ["pass", "carry"])

    np.testing.assert_allclose(model.context_weights_[:, 0], [0.9, 0.1])
    np.testing.assert_allclose(model.outcome_probabilities_.sum(axis=1), 1)
    assert np.all(model.transition_matrix_.sum(axis=1) <= 1)


def test_ambiguous_action_is_a_goal_label_boundary():
    import pandas as pd

    from xt.evaluation import goal_before_loss

    actions = pd.DataFrame([
        {"match_id": 1, "possession": 1, "index": 1, "type": "Pass",
         "success": True, "is_goal": False, "set_piece": False, "ambiguous_outcome": False},
        {"match_id": 1, "possession": 1, "index": 2, "type": "Pass",
         "success": True, "is_goal": False, "set_piece": False, "ambiguous_outcome": True},
        {"match_id": 1, "possession": 1, "index": 3, "type": "Carry",
         "success": True, "is_goal": False, "set_piece": False, "ambiguous_outcome": False},
        {"match_id": 1, "possession": 1, "index": 4, "type": "Shot",
         "success": True, "is_goal": True, "set_piece": False, "ambiguous_outcome": False},
    ])

    np.testing.assert_array_equal(goal_before_loss(actions).to_numpy(), [0, 0, 1, 1])


def test_paired_log_loss_bootstrap_is_match_clustered_and_reproducible():
    from xt.evaluation import paired_match_bootstrap_log_loss

    result = paired_match_bootstrap_log_loss(
        y=[0, 1, 1, 0],
        prediction=[0.1, 0.8, 0.7, 0.2],
        baseline_prediction=[0.2, 0.7, 0.6, 0.3],
        match_ids=[10, 10, 20, 20],
        n_resamples=100,
        random_state=7,
    )
    repeated = paired_match_bootstrap_log_loss(
        y=[0, 1, 1, 0],
        prediction=[0.1, 0.8, 0.7, 0.2],
        baseline_prediction=[0.2, 0.7, 0.6, 0.3],
        match_ids=[10, 10, 20, 20],
        n_resamples=100,
        random_state=7,
    )

    assert result["delta"] < 0
    assert result["ci_low"] <= result["delta"] <= result["ci_high"]
    assert result == repeated

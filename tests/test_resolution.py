import numpy as np
import pandas as pd

from xt.evaluation.resolution import (compare_grid, fit_grid, match_subsets, player_ranks,
                                      spatial_errors)


def test_match_subsets_are_nested_and_independent_of_action_order():
    ids = np.repeat(np.arange(20), np.arange(1, 21))
    samples = dict(match_subsets(ids, 6269))
    reverse = dict(match_subsets(ids[::-1], 6269))
    previous = set()
    for percent, sample in samples.items():
        np.testing.assert_array_equal(sample, reverse[percent])
        assert previous < set(sample)
        assert len(set(sample)) == percent // 5
        previous = set(sample)
    assert previous == set(ids)


def test_spatial_errors_do_not_cancel_opposite_changes():
    errors = spatial_errors(np.array([0.3, 0.1, 0]), np.array([0, 0.5, 0]))
    np.testing.assert_allclose([errors["mae"], errors["rmse"], errors["maximum"]],
                               [0.7 / 3, np.sqrt(0.25 / 3), 0.4])


def test_context_ablation_collapses_when_all_moves_have_one_context():
    train = pd.DataFrame({
        "type": ["Pass", "Pass", "Shot"], "sub_type": ["", "", "Open Play"],
        "x": [10, 10, 100], "y": 20, "end_x": [100, 100, 120], "end_y": 20,
        "success": [True, False, True], "is_goal": [False, False, True],
        "ambiguous_outcome": False, "set_piece": False, "under_pressure": True,
    })
    values, _, _ = fit_grid(train, 2, 1, ablation=True)
    for name in ("Type", "Pressure", "M4"):
        np.testing.assert_allclose(values[name], values["Pooled"])


def test_grid_retains_failed_moves_and_counts_unseen_pairs():
    train = pd.DataFrame({
        "type": ["Pass", "Pass", "Shot"], "sub_type": ["", "", "Open Play"],
        "x": [10, 10, 100], "y": [20] * 3, "end_x": [100, 100, 120], "end_y": [20] * 3,
        "success": [True, False, True], "is_goal": [False, False, True],
        "ambiguous_outcome": False, "set_piece": False,
    })
    values, support, zeros = fit_grid(train, 2, 1)
    np.testing.assert_array_equal(support, [2, 0])
    assert zeros == 0.75
    np.testing.assert_allclose(values["Empirical"], [0.5, 1])


def test_low_support_uses_training_cells_and_scores_paired_actions():
    ev = pd.DataFrame({
        "match_id": [1, 1, 2, 2], "split": "val", "target": [1, 0, 1, 0],
        "x": [10, 10, 10, 100], "y": 20, "end_x": 100, "end_y": 20,
    })
    values = {"Empirical": np.array([0.5, 0.5]), "M1": np.array([0.75, 0.25])}
    scores, _ = compare_grid(ev, 2, 1, values, np.array([1, 100]))
    result = scores.query("model == 'M1'").set_index("region")
    assert result.loc["low", "n"] == 3
    assert result.loc["all", "skill"] == 0.25
    assert result.loc["all", "delta"] < 0
    assert np.isnan(result.loc["other", "ap"])


def test_player_totals_keep_negative_gains_and_exclude_failed_passes():
    actions = pd.DataFrame({
        "type": "Pass", "player": ["A", "A", "B"], "success": [True, False, True],
        "x": [10, 10, 100], "y": 20, "end_x": [100, 100, 10], "end_y": 20,
        "set_piece": False, "ambiguous_outcome": False,
    }, index=[4, 7, 12])
    ranks = player_ranks(actions, 2, 1, {"Empirical": np.array([0.25, 0.75])})
    assert ranks.loc["A", "Empirical"] == 0.5
    assert ranks.loc["B", "Empirical"] == -0.5
    assert ranks.loc["B", "rank_Empirical"] == 2

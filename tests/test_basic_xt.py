import numpy as np
import pytest

from xt.models import BasicXT


def test_failed_moves_reduce_future_threat():
    # Cell 0: move to cell 1 half the time, otherwise lose the ball.
    # Cell 1: always shoot, with a 50% chance of scoring.
    model = BasicXT(nx=2, ny=1).fit(
        xg=[0, 0.5],
        transition_matrix=[[0, 0.5], [0, 0]],
        shot_probability=[0, 1],
    )
    np.testing.assert_allclose(model.grid_, [[0.25, 0.5]])
    assert model.converged_


def test_repeated_moves_and_custom_xg():
    # V = 0.2 * xG + 0.8 * 0.5 * V, so V = xG / 3.
    model = BasicXT(nx=1, ny=1)
    for xg in (0.3, 0.6):
        model.fit(xg=[[xg]], transition_matrix=[[0.5]], shot_probability=[[0.2]])
        np.testing.assert_allclose(model.grid_, [[xg / 3]], atol=1e-8)


@pytest.mark.parametrize("transition", [[[1.1]], [[-0.1]], [[np.nan]]])
def test_invalid_transition_is_rejected(transition):
    with pytest.raises(ValueError):
        BasicXT(nx=1, ny=1).fit([0.5], transition, [0.2])


def test_non_convergence_is_visible():
    with pytest.warns(RuntimeWarning, match="did not converge"):
        model = BasicXT(nx=1, ny=1, max_iter=1).fit([0.5], [[0.5]], [0.2])
    assert not model.converged_


def test_missing_xg_is_rejected():
    with pytest.raises(ValueError, match="xg"):
        BasicXT(nx=1, ny=1).fit([np.nan], [[0]], [1])

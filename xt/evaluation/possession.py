"""Possession-level outcome labels for action evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def goal_before_loss(actions: pd.DataFrame) -> pd.Series:
    """Label each action by whether its possession later scores before a loss.

    Ambiguous outcomes and unsuccessful moves stop backward label propagation.
    Rows are returned in the input order.
    """
    required = {
        "match_id", "possession", "index", "type", "success", "is_goal",
        "set_piece", "ambiguous_outcome",
    }
    missing = required.difference(actions.columns)
    if missing:
        raise ValueError(f"actions are missing required columns: {sorted(missing)}")
    if actions.empty:
        return pd.Series(index=actions.index, dtype=int, name="goal_before_loss")

    ordered = actions.assign(_row_position=np.arange(len(actions))).sort_values(
        ["match_id", "index"], kind="stable"
    )
    positions = ordered["_row_position"].to_numpy()
    is_shot = ordered["type"].eq("Shot").to_numpy()
    goal_here = (
        is_shot
        & ordered["is_goal"].fillna(False).to_numpy(dtype=bool)
        & ~ordered["set_piece"].fillna(False).to_numpy(dtype=bool)
    )
    ambiguous = ordered["ambiguous_outcome"].fillna(False).to_numpy(dtype=bool)
    successful = ordered["success"].eq(True).to_numpy(dtype=bool, na_value=False)
    stop_here = ambiguous | (~is_shot & ~successful) | (is_shot & ~goal_here)
    keys = list(zip(ordered["match_id"], ordered["possession"]))

    sorted_labels = np.zeros(len(ordered), dtype=int)
    current, previous = 0, None
    for row in range(len(ordered) - 1, -1, -1):
        key = tuple(None if pd.isna(value) else value for value in keys[row])
        if key != previous:
            current, previous = 0, key
        if goal_here[row]:
            current = 1
        elif stop_here[row]:
            current = 0
        sorted_labels[row] = current

    labels = np.empty(len(actions), dtype=int)
    labels[positions] = sorted_labels
    return pd.Series(labels, index=actions.index, name="goal_before_loss")

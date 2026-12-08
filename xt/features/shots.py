"""Shot-level features of our xG model (``02_xg``, GLM v2): everything known BEFORE the shot.

Post-shot flags (deflected, redirect, saved_to_post...) are deliberately not used: they would leak the
outcome. Shots are open-play shots (``sub_type == "Open Play"``), the same definition as in xT.

    from xt.features import open_play_shots, shot_features, FEATURES
    shots = open_play_shots(actions)
    X = shot_features(shots, actions, train_mask=shots.match_id.isin(train_ids))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.clean import PITCH_X, PITCH_Y

GOAL_POSTS_Y = (36.0, 44.0)

GEOMETRY = ["distance", "angle"]
FREEZE_FRAME = ["ff_n_opp_triangle", "ff_gk_in_triangle", "ff_gk_dist_goal", "ff_n_opp_close",
                "ff_visible_frac", "ff_gk_missing"]
TECHNIQUES = {"Volley": "tech_volley", "Half Volley": "tech_half_volley", "Lob": "tech_lob",
              "Overhead Kick": "tech_overhead", "Backheel": "tech_backheel", "Diving Header": "tech_diving_header"}
SHOT = ["head", "other_body_part", *TECHNIQUES.values(), "first_time", "under_pressure", "one_on_one",
        "open_goal", "follows_dribble", "aerial_won", "from_counter"]
KEY_PASS = ["no_assist", "assist_set_piece", "assist_cross", "assist_through_ball"]
FEATURES = GEOMETRY + FREEZE_FRAME + SHOT + KEY_PASS


def open_play_shots(actions: pd.DataFrame) -> pd.DataFrame:
    """Open-play shots (no direct free kicks, direct corners or penalties), with a 0/1 ``goal`` column."""
    shots = actions[actions["type"].eq("Shot") & actions["sub_type"].eq("Open Play")].copy()
    shots["goal"] = shots["is_goal"].astype(int)
    return shots


def shot_geometry(x, y) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the goal centre and goal-mouth angle (degrees) for StatsBomb positions."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = PITCH_X - x, PITCH_Y / 2 - y
    lo, hi = GOAL_POSTS_Y
    # With dx >= 0 each arctan2 lies in [-90°, 90°], so the difference never wraps around.
    angle = np.degrees(np.abs(np.arctan2(hi - y, dx) - np.arctan2(lo - y, dx)))
    return np.hypot(dx, dy), angle


def shot_features(shots: pd.DataFrame, actions: pd.DataFrame, train_mask=None) -> pd.DataFrame:
    """The GLM v2 features (``FEATURES``) of each shot, as floats, same index as ``shots``.

    actions: the action table the shots come from (needed to look up the key pass by event_id).
    train_mask: boolean array aligned with ``shots``; missing freeze-frame values are filled with the
        median over these shots only (no leak from validation data). None = all shots.
    """
    out = pd.DataFrame(index=shots.index)
    out["distance"], out["angle"] = shot_geometry(shots["x"], shots["y"])

    # Freeze frame: keep "no goalkeeper" as an indicator, then impute with train medians.
    raw_ff = [c for c in FREEZE_FRAME if c != "ff_gk_missing"]
    ff = shots[raw_ff].astype(float)
    out["ff_gk_missing"] = ff["ff_gk_dist_goal"].isna().astype(float)
    train_mask = np.ones(len(shots), bool) if train_mask is None else np.asarray(train_mask, bool)
    out[raw_ff] = ff.fillna(ff[train_mask].median())

    # The shot itself: body part (reference: foot), technique (reference: "Normal"), context.
    out["head"] = shots["body_part"].eq("Head").astype(float)
    out["other_body_part"] = shots["body_part"].eq("Other").astype(float)
    for name, col in TECHNIQUES.items():
        out[col] = shots["shot_technique"].eq(name).astype(float)
    out["first_time"] = shots["shot_first_time"].astype(float)
    out["under_pressure"] = shots["under_pressure"].astype(float)
    out["one_on_one"] = shots["shot_one_on_one"].astype(float)
    out["open_goal"] = shots["shot_open_goal"].astype(float)
    out["follows_dribble"] = shots["shot_follows_dribble"].astype(float)
    out["aerial_won"] = shots["shot_aerial_won"].astype(float)
    out["from_counter"] = shots["play_pattern"].eq("From Counter").astype(float)

    # Key pass type (reference: an ordinary open-play pass), looked up by event_id.
    passes = actions.loc[actions["type"].eq("Pass"), ["event_id", "pass_cross", "pass_through_ball", "set_piece"]]
    kp = shots[["shot_key_pass_id"]].merge(passes, left_on="shot_key_pass_id", right_on="event_id", how="left")
    kp.index = shots.index
    set_piece = kp["set_piece"].fillna(False).astype(bool)
    out["no_assist"] = shots["shot_key_pass_id"].isna().astype(float)
    out["assist_set_piece"] = set_piece.astype(float)
    out["assist_cross"] = (kp["pass_cross"].fillna(False).astype(bool) & ~set_piece).astype(float)
    out["assist_through_ball"] = kp["pass_through_ball"].fillna(False).astype(float)
    return out[FEATURES]

"""Validation-only resolution study accompanying notebook 05."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ..data.clean import PROCESSED_DIR
from ..features import add_cells, move_cells, transition_counts
from ..models import (BasicXT, ContextTransition, DirichletTransition, KernelTransition,
                      StructuredTransition, xt_inputs)
from .metrics import brier, calibration_table, log_loss, paired_match_bootstrap_log_loss
from .possession import goal_before_loss
from .split import EDA_SPLITS, load_split


def validation_data():
    """Read only the required columns and development matches from the local cache."""
    split = load_split()
    split = split.loc[split["split"].isin(EDA_SPLITS)].set_index("match_id", verify_integrity=True)
    columns = ["match_id", "index", "possession", "team", "possession_team", "player",
               "type", "sub_type", "x", "y", "end_x", "end_y", "success", "is_goal",
               "ambiguous_outcome", "set_piece", "under_pressure"]
    frames = []
    for c, s in [(2, 27), (11, 27), (12, 27), (7, 27), (43, 106)]:
        frame = pd.read_parquet(PROCESSED_DIR / f"actions_{c}_{s}.parquet", columns=columns,
                                filters=[("match_id", "in", split.index.tolist())])
        frame["split"] = frame["match_id"].map(split["split"])
        frames.append(frame)
    actions = pd.concat(frames, ignore_index=True)
    if set(actions.match_id) != set(split.index) or actions.duplicated(["match_id", "index"]).any():
        raise ValueError("Missing matches or duplicate events. Check the cache and split from 00/01.")
    train = actions.loc[actions.split.eq("train"), [
        "match_id", "type", "sub_type", "x", "y", "end_x", "end_y", "success", "is_goal",
        "ambiguous_outcome", "set_piece", "under_pressure",
    ]]
    seq = actions.loc[~actions.split.eq("train") & actions.team.eq(actions.possession_team)
                      & actions.type.isin(["Pass", "Carry", "Dribble", "Shot"])].copy()
    seq["target"] = goal_before_loss(seq)
    ev = seq.loc[~seq.ambiguous_outcome & ~seq.set_piece & seq.sub_type.ne("Penalty")]
    return train, ev


def _context_matrix(moves, prior, nx, ny, columns):
    """Use the same M3 prior and shrinkage for every grouping of the moves."""
    groups = moves.groupby(columns, observed=True) if columns else [(None, moves)]
    context_counts, context_losses = [], []
    for _, group in groups:
        successful = transition_counts(group, nx, ny)
        totals = np.bincount(group.cell, minlength=nx * ny)
        context_counts.append(successful)
        context_losses.append(totals - successful.sum(axis=1))
    return ContextTransition(200).fit(context_counts, context_losses, prior).transition_matrix_


def fit_grid(train, nx, ny, *, ablation=False, structured=False):
    """Fit one resolution at a time; keep only the xT vectors, not the dense matrices."""
    inputs = xt_inputs(train, nx, ny)
    support = inputs["n_moves"]
    empirical = inputs.pop("transition_matrix")
    empty_fraction = 1 - np.count_nonzero(empirical) / empirical.size
    values = {}

    def solve(name, matrix):
        model = BasicXT(nx, ny).fit(inputs["xg"], matrix, inputs["shot_probability"])
        if not model.converged_:
            raise RuntimeError(f"{name}: xT did not converge on {nx} x {ny}.")
        values[name] = model.xt_

    solve("Empirical", empirical)
    del empirical
    moves = move_cells(train, nx, ny)
    if moves.success.isna().any():
        raise ValueError("Unknown move outcome after excluding ambiguous moves.")
    counts = transition_counts(moves, nx, ny)
    losses = support - counts.sum(axis=1)
    sigma = 0.5 * np.sqrt(nx * ny / 192)
    prior = KernelTransition(nx, ny, sigma, 0).fit(counts, losses).outcome_probabilities_
    solve("M1", prior[:, :-1])
    solve("M2", DirichletTransition(1000).fit(counts, losses, prior).transition_matrix_)
    del prior
    if structured or ablation or (nx, ny) in {(32, 24), (40, 30), (48, 36)}:
        moves["under_pressure"] = train.loc[moves.index, "under_pressure"].fillna(False)
        m3 = StructuredTransition(nx, ny, rank=2, displacement_penalty=10).fit(counts, losses)
        if not m3.converged_:
            raise RuntimeError(f"M3 did not converge on {nx} x {ny}: {m3.optimization_.message}")
        if structured or ablation:
            solve("M3", m3.transition_matrix_)
        if ablation:
            for name, columns in [("Pooled", []), ("Type", ["type"]), ("Pressure", ["under_pressure"])]:
                solve(name, _context_matrix(moves, m3.outcome_probabilities_, nx, ny, columns))
        solve("M4", _context_matrix(moves, m3.outcome_probabilities_, nx, ny, ["type", "under_pressure"]))
    return values, support, empty_fraction


def match_subsets(match_ids, seed):
    """Nested samples of whole matches, independent of the original row order."""
    order = np.random.default_rng(seed).permutation(np.unique(match_ids))
    for percent in (10, 25, 50, 75, 100):
        yield percent, order[:round(len(order) * percent / 100)]


def spatial_errors(values, reference):
    """Unweighted discrepancies between aligned surfaces, in probability units."""
    if values.shape != reference.shape or not values.size:
        raise ValueError("Expected non-empty xT maps of the same shape.")
    difference = values - reference
    return dict(mae=np.abs(difference).mean(), rmse=np.sqrt(np.mean(difference**2)),
                maximum=np.abs(difference).max())


def learning_study(train, ev, nx, ny, *, ablation_only=False):
    """Refit on nested match subsets; compare each map with its own full-data fit."""
    if set(train.match_id) & set(ev.match_id) or set(ev.split) != {"val", "recent_val"}:
        raise ValueError("Expected disjoint training and validation matches only.")
    validation = {}
    for split, frame in ev.groupby("split"):
        validation[split] = (add_cells(frame, nx, ny).cell.to_numpy(int),
                             frame.target.to_numpy(int), frame.match_id.to_numpy())
    full, _, _ = fit_grid(train, nx, ny, ablation=True)
    learning, contrasts = [], []
    for split, (cells, y, matches) in validation.items():
        m4 = np.clip(full["M4"][cells], 1e-6, 1 - 1e-6)
        for name in ("Empirical", "M3", "Pooled", "Type", "Pressure", "M4"):
            p = np.clip(full[name][cells], 1e-6, 1 - 1e-6)
            delta = paired_match_bootstrap_log_loss(y, m4, p, matches, random_state=6269)
            contrasts.append(dict(nx=nx, ny=ny, split=split, model=name, loss=log_loss(y, p), **delta))

    if ablation_only:
        return pd.DataFrame(), pd.DataFrame(contrasts)

    for seed in (6269, 6270, 6271):
        for percent, ids in match_subsets(train.match_id, seed):
            if percent == 100 and seed != 6269:
                continue
            values = full
            if percent < 100:
                subset = train.loc[train.match_id.isin(ids)]
                values, _, _ = fit_grid(subset, nx, ny, structured=True)
            for name in ("Empirical", "M1", "M2", "M3", "M4"):
                errors = spatial_errors(values[name], full[name])
                losses = {split: log_loss(y, values[name][cells], eps=1e-6)
                          for split, (cells, y, _) in validation.items()}
                learning.append(dict(nx=nx, ny=ny, percent=percent, matches=len(ids),
                                     seed=seed, model=name, **losses, **errors))
    return pd.DataFrame(learning), pd.DataFrame(contrasts)


def compare_grid(ev, nx, ny, values, support):
    """Paired scores by split and training support, plus overall calibration."""
    rows, curves = [], []
    for split, frame in ev.groupby("split"):
        cells = add_cells(frame, nx, ny).cell.to_numpy(int)
        y = frame.target.to_numpy(int)
        matches = frame.match_id.to_numpy()
        reference = np.clip(values["Empirical"][cells], 1e-6, 1 - 1e-6)
        low = support[cells] <= np.quantile(support, 0.25)
        masks = {"all": np.ones(len(y), bool), "low": low, "other": ~low}
        for name, xt in values.items():
            p = np.clip(xt[cells], 1e-6, 1 - 1e-6)
            curve = calibration_table(y, p).reset_index(drop=True)
            curves.append(curve.assign(nx=nx, ny=ny, split=split, model=name))
            for region, mask in masks.items():
                if not mask.any():
                    raise ValueError(f"No {region} actions on {split} at {nx} x {ny}.")
                target, pred, base = y[mask], p[mask], reference[mask]
                delta = paired_match_bootstrap_log_loss(target, pred, base, matches[mask],
                                                        random_state=6269)
                score = brier(target, pred)
                rows.append(dict(nx=nx, ny=ny, split=split, model=name, region=region,
                                 n=len(target), prevalence=target.mean(), log_loss=log_loss(target, pred),
                                 brier=score, skill=1 - score / brier(target, base),
                                 ap=average_precision_score(target, pred) if target.any() else np.nan,
                                 **delta))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def player_ranks(frame, nx, ny, values):
    """Rank the same players by cumulative xT gained on completed moves."""
    moves = move_cells(frame, nx, ny)
    moves = moves.loc[moves.success.eq(True) & moves.end_cell.ge(0)].copy()
    moves["player"] = frame.loc[moves.index, "player"]
    for name, xt in values.items():
        moves[name] = xt[moves.end_cell] - xt[moves.cell]
    grouped = moves.groupby("player")
    totals = grouped[list(values)].sum()
    return totals.join(grouped.size().rename("moves")).join(
        totals.rank(ascending=False, method="min").add_prefix("rank_")
    )

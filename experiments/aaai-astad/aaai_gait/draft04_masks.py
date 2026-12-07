"""Paired masking controls for the missing-leg study.

All functions consume windows in the declared BlazePose allowlist order. A mask
changes what the predictor receives. Coordinates always keep their original side.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .masking import MaskBank, core_masks, draw_masks, make_mask_bank, rng_stream
from .model import JOINT_INDICES
from .retained_prediction import (
    READOUT_TOKENS, RetainedBundle, RidgeStats, TrainingPlan, assemble_selected_bundle,
    eligibility, fit_correction_grid, fit_local_baseline, inner_candidate_report,
    make_training_plan, patches, select_correction_recipe,
)

POLICIES = ("U", "J", "A", "X", "M", "R")
PRIMARY_BANKS = ("grouped", "exchanged", "scattered")


def exchange_distal(mask):
    """Swap the ankle columns and the forefoot columns of a *finished* mask."""
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape[-1] != 128:
        raise ValueError("Expected Boolean masks with 128 tokens on the last axis")
    permutation = np.arange(16)
    for left, right in [(27, 28), (31, 32)]:
        a, b = JOINT_INDICES.index(left), JOINT_INDICES.index(right)
        permutation[[a, b]] = permutation[[b, a]]
    grid = mask.reshape(*mask.shape[:-1], 8, 16)
    return grid[..., permutation].reshape(mask.shape)


def evaluation_banks():
    """Value-independent, fixed targets for every fitted alternative."""
    grouped = make_mask_bank("E_leg", seed=117)
    return {
        "grouped": grouped,
        "exchanged": MaskBank(exchange_distal(grouped.hidden), exchange_distal(grouped.targets),
                              "X_leg", 117, "exchange_completed_E_leg_and_target_v1"),
        "scattered": make_mask_bank("U", seed=17),
    }


def joint_gap_masks():
    """Secondary clean surroundings: each readout joint hidden for two patches."""
    masks = np.zeros((32, 8, 16), dtype=bool)
    for joint in range(25, 33):
        for start in range(0, 8, 2):
            masks[4 * (joint - 25) + start // 2, start:start + 2, JOINT_INDICES.index(joint)] = True
    return masks.reshape(32, 128)


def displacement_ranks(windows):
    """Mean Euclidean displacement over the three within-token time increments.

    Coordinates are pelvis-relative and torso-scaled on the 15 Hz clock. Any
    missing XY sample invalidates a patch. Midranks are mapped to [0,1]; ties
    share the average rank. Missing tokens and singleton valid sets get 0.5.
    """
    values = np.asarray(windows, dtype=float)
    if values.ndim != 4 or values.shape[1:] != (32, 16, 2) or np.isinf(values).any():
        raise ValueError("Expected XY windows in allowlist order, with NaN for missing")
    grid = values.reshape(-1, 8, 4, 16, 2)
    lengths = np.linalg.norm(np.diff(grid, axis=2), axis=-1).mean(axis=2).reshape(-1, 128)
    result = np.full(lengths.shape, .5)
    for row, observation in zip(result, lengths):
        valid = np.isfinite(observation)
        if valid.sum() > 1:
            row[valid] = (rankdata(observation[valid], method="average") - 1) / (valid.sum() - 1)
    return result


def motion_masks(windows, seed):
    """Draw 64 distinct tokens. A token's sampling weight is exp(percentile)."""
    rng = rng_stream(seed, "draft04_motion_masks")
    weights = np.exp(displacement_ranks(windows))
    hidden = np.zeros(weights.shape, dtype=bool)
    for mask, row in zip(hidden, weights):
        mask[rng.choice(128, 64, replace=False, p=row / row.sum())] = True
    return hidden


def donor_indices(source_ids):
    """Permute presentations bijectively, moving every mask to a different source."""
    ids = np.asarray(source_ids).astype(str)
    _, counts = np.unique(ids, return_counts=True)
    if len(counts) < 2 or counts.max() * 2 > len(ids):
        raise ValueError("Need at least two sufficiently balanced fitting sources for reassignment")
    ordered = np.argsort(ids, kind="stable")
    donor = np.empty(len(ids), dtype=int)
    donor[ordered] = np.roll(ordered, int(counts.max()))
    if np.any(ids == ids[donor]) or len(np.unique(donor)) != len(ids):
        raise AssertionError("Mask donor must be a bijection across different fitting sources")
    return donor


def _extended_plan(x, ids, labels, policy, draws, seed):
    # A uses the same historical source order and window draws for every control.
    original = make_training_plan(x, source_ids=ids, labels=labels, policy="A", draws=draws, seed=seed)
    chosen = original.presentation_windows
    if policy == "X":
        hidden = exchange_distal(original.hidden)
    else:
        hidden = motion_masks(x[chosen], seed)
        if policy == "R":
            hidden = hidden[donor_indices(ids[chosen])]
    p = original.p
    valid = np.isfinite(p[chosen]).all(-1)
    visible = (valid & ~hidden).reshape(-1, 8, 16)
    counts = np.stack([visible[:, :, 6 + side::2].sum((1, 2)) for side in (0, 1)], axis=1)
    times = np.stack([visible[:, :, 6 + side::2].any(axis=2).sum(axis=1) for side in (0, 1)], axis=1)
    sides = READOUT_TOKENS % 2
    requested = hidden[:, READOUT_TOKENS]
    use = requested & eligibility(dict(target_valid=valid[:, READOUT_TOKENS],
                                       own_count=counts[:, sides], other_count=counts[:, 1 - sides],
                                       own_times=times[:, sides], other_times=times[:, 1 - sides]))
    presentation, target_slot = np.nonzero(use)
    targets = READOUT_TOKENS[target_slot]
    table = pd.DataFrame(dict(source_id=ids[chosen[presentation]], slot=targets % 16))
    if set(table.source_id) != set(ids):
        raise ValueError("A fitting source has no eligible target")
    per_joint = table.groupby(["source_id", "slot"]).slot.transform("size")
    n_joints = table.groupby("source_id").slot.transform("nunique")
    weights = len(table) / (len(np.unique(ids)) * n_joints * per_joint)
    exposure = table.groupby(["source_id", "slot"]).size().rename("rows").reset_index()
    exposure["joint"] = [JOINT_INDICES[i] for i in exposure.pop("slot")]
    metadata = dict(original.metadata, policy=policy, eligible_target_rows=len(targets),
                    requested_target_rows=int(requested.sum()), source_joint_counts=exposure.to_dict("records"),
                    presentation_windows_sha256=hashlib.sha256(chosen.tobytes()).hexdigest(),
                    hidden_sha256=hashlib.sha256(hidden.tobytes()).hexdigest())
    return TrainingPlan(p, chosen, hidden, presentation, targets, weights.to_numpy(), metadata)


def correction_grid(base, x, *, source_ids, labels, policy, draws=512, seed=42, alphas=(.1, 1., 10.)):
    if policy not in POLICIES:
        raise ValueError("Unknown training mask")
    if policy in ("U", "J", "A"):
        return fit_correction_grid(base, x, source_ids=source_ids, labels=labels, policy=policy,
                                   draws=draws, seed=seed, alphas=alphas)
    ids = np.asarray(source_ids).astype(str)
    if set(ids) != set(base.metadata["normal_sources"]):
        raise ValueError("Baseline and corrections must share the exact fitting source set")
    plan = _extended_plan(np.asarray(x), ids, labels, policy, draws, seed)
    own_stats, both_stats = RidgeStats(154), RidgeStats(154)
    for features, weights in plan.batches():
        residual = features.target - base.predict(features.own)
        own_stats.add(features.residual("own"), residual, weights)
        both_stats.add(features.residual("both"), residual, weights)
    grids = {}
    for alpha in alphas:
        own, both = own_stats.fit(alpha), both_stats.fit(alpha)
        zero = own_stats.risk()
        metadata = dict(plan.metadata, regularization=alpha, own_feature_rank=own.feature_rank,
                        both_feature_rank=both.feature_rank)
        grids[float(alpha)] = RetainedBundle(base, own, both, policy, float(own_stats.risk(own) <= zero + 1e-12),
                                              float(both_stats.risk(both) <= zero + 1e-12), metadata)
    return grids


def fit_outer_models(x, metadata, roles, fold, seed=42, draws=512, policies=POLICIES):
    """Fit normal-only ridge corrections and select them on grouped inner folds."""
    if len(x) != len(metadata) or roles.source_id.duplicated().any():
        raise ValueError("Coordinates, window metadata and source roles must align")
    role_col, inner_col = f"role_fold_{fold}", f"inner_fold_{fold}"
    if roles.groupby("cluster_id")[role_col].nunique().max() != 1:
        raise ValueError("Cluster split across outer roles")
    fit = roles[roles[role_col].eq("train")]
    if set(fit[inner_col]) != {0, 1, 2} or fit.groupby("cluster_id")[inner_col].nunique().max() != 1:
        raise ValueError("Three disjoint grouped inner splits are required")
    source_ids, labels = np.asarray(metadata.source_id).astype(str), np.asarray(metadata.label).astype(str)
    if not set(fit.source_id).issubset(source_ids):
        raise ValueError("Missing windows for one or more declared fitting sources")

    def grid(ids, stage_seed):
        use = np.isin(source_ids, ids)
        args = dict(source_ids=source_ids[use], labels=labels[use], draws=draws, seed=stage_seed)
        local = fit_local_baseline(x[use], **args)
        return local, {p: correction_grid(local, x[use], policy=p, **args) for p in policies}

    reports = []
    for inner in range(3):
        base, grids = grid(fit.loc[fit[inner_col].ne(inner), "source_id"], seed + 100 * fold + inner)
        use = np.isin(source_ids, fit.loc[fit[inner_col].eq(inner), "source_id"])
        reports.append(inner_candidate_report(base, grids, x[use], source_ids=source_ids[use],
                                              labels=labels[use], bank=make_mask_bank(), inner_fold=inner))
    report = pd.concat(reports, ignore_index=True)
    recipes = {p: select_correction_recipe(report, p) for p in policies}
    _, grids = grid(fit.source_id, seed + 100 * fold + 99)
    models = {p: assemble_selected_bundle(grids[p], recipes[p]) for p in policies}
    return models, report


def mask_audit(draws=16384, seed=20261119):
    original = draw_masks("A", draws, rng=rng_stream(seed, "draft04_mask_audit"))
    exchanged = exchange_distal(original)
    core = core_masks("A")
    grid, swap = (mask.reshape(-1, 8, 16) for mask in (original, exchanged))
    # Per time and anatomical joint type, count either side of each bilateral pair.
    per_type = lambda a: a.reshape(-1, 8, 8, 2).sum(axis=-1)
    return dict(draws=draws, seed=seed, analytic_probability=1 / 16 + 15 / 16 * 56 / 120,
                fixed_budget=bool(np.all(exchanged.sum(axis=1) == 64)),
                equal_time_and_joint_type_counts=bool(np.array_equal(per_type(grid), per_type(swap))),
                changed_cores=int((core != exchange_distal(core)).any(axis=1).sum()),
                total_cores=len(core), changed_masks=int((original != exchanged).any(axis=1).sum()),
                empirical_marginal_range=[float(original.mean(axis=0).min()), float(original.mean(axis=0).max())],
                exchanged_marginal_range=[float(exchanged.mean(axis=0).min()), float(exchanged.mean(axis=0).max())],
                banks={key: value.metadata for key, value in evaluation_banks().items()})

"""Paired, normal-trained forecast of projected leg motion from causal features."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import LABELS, sha256_file
from .v2_models import C, H, TARGET_JOINTS, _fit_ridge, _prefix, hierarchical_weights, target_values
from .v2_runner import window_errors

MODES = ("posture", "unsigned", "directional")
HORIZONS = (4, 8)
ALPHA = 10.0
SEED = 27043


def motion_state(prefix, visible, times):
    """Compute estimates for eight leg landmarks from sixteen prefix samples only."""
    x, _, t, _, seen = _prefix(prefix, visible, times)
    seen = seen[:, :, TARGET_JOINTS]
    x = np.where(seen[..., None], x[:, :, TARGET_JOINTS], 0.0)
    known = seen.any(axis=1)
    latest = C - 1 - seen[:, ::-1].argmax(axis=1)
    rows = np.arange(len(x))[:, None]
    anchors = x[rows, latest, np.arange(len(TARGET_JOINTS))]
    age = np.where(known, t[:, -1:] - t[rows, latest], 0.0)
    recent = seen[:, -6:]
    count = recent.sum(axis=1)
    recent_t = (t[:, -6:] - t[:, -1:])[:, :, None]
    average_t = (recent * recent_t).sum(axis=1) / np.maximum(1, count)
    centered = np.where(recent, recent_t - average_t[:, None], 0.0)
    sum_squares = (centered ** 2).sum(axis=1)
    numerator = (centered[..., None] * x[:, -6:]).sum(axis=1)
    slope = np.divide(numerator, sum_squares[..., None], out=np.zeros_like(numerator),
                      where=(count[..., None] >= 2) & (sum_squares[..., None] > 0))
    posture = np.column_stack((anchors.reshape(len(x), -1), known, age, count / 6))
    return posture, slope.reshape(len(x), -1), anchors, known


def feature_sets(posture, slope):
    unsigned = np.column_stack((posture, np.abs(slope)))
    return {
        "posture": posture,
        "unsigned": unsigned,
        "directional": np.column_stack((unsigned, slope)),
        "reversed": np.column_stack((unsigned, -slope)),
    }


def group_scores(windows):
    keys = ["label", "group_id", "fold", "horizon", "model"]
    sequences = windows.groupby([*keys, "sequence_id"], as_index=False).error.mean()
    return sequences.groupby(keys, as_index=False).error.mean()


def compare(scores, reps=10_000):
    """Pair on recording and resample the same groups in both models."""
    summary = []
    rng = np.random.default_rng(SEED)
    for (label, horizon), frame in scores.groupby(["label", "horizon"], sort=True):
        pairs = frame.pivot(index="group_id", columns="model", values="error").sort_index()
        if pairs.isna().any().any():
            raise ValueError("All arms must retain the same recording groups")
        draws = rng.integers(len(pairs), size=(reps, len(pairs)))
        for reference in ("persistence", "posture", "unsigned", "reversed"):
            gain = (pairs[reference] - pairs.directional).to_numpy()
            low, high = np.quantile(gain[draws].mean(axis=1), [.025, .975])
            summary.append({
                "label": label, "horizon": horizon, "reference": reference,
                "recordings": len(gain), "directional_wins": int((gain > 0).sum()),
                "reference_mse": pairs[reference].mean(), "directional_mse": pairs.directional.mean(),
                "gain": gain.mean(), "lower95": low, "upper95": high,
            })
    return pd.DataFrame(summary)


def run(x, valid, times, meta):
    """Return paired group errors, uncertainty and an explicit fitting ledger."""
    if len(x) != len(meta) or times.shape != (len(x), C + H) or x.shape[1:] != (C+H, 16, 2):
        raise ValueError("Metadata must align with 24 measured samples per window")
    if meta.window_id.duplicated().any() or meta.groupby("group_id").fold.nunique().max() != 1:
        raise ValueError("Repeated window or recording crossing fold boundaries")
    if meta.groupby("source_id").group_id.nunique().max() != 1:
        raise ValueError("An upload crosses recording groups")
    if meta.groupby("sequence_id").source_id.nunique().max() != 1:
        raise ValueError("A sequence crosses uploads")
    if set(meta.fold) != set(range(5)):
        raise ValueError("Expected five declared group folds")
    normal_groups = set(meta.loc[meta.label.eq("normal"), "group_id"]) - set(
        meta.loc[meta.label.ne("normal"), "group_id"])
    use = meta.label.isin(LABELS).to_numpy()
    x, valid, times, meta = x[use], valid[use], times[use], meta[use].reset_index(drop=True)
    posture, slopes, anchors, known = motion_state(x[:, :C], valid[:, :C], times[:, :C])
    features = feature_sets(posture, slopes)
    residual, mask = target_values(x[:, C:], valid[:, C:], anchors, known)
    ledger, errors = [], []
    for fold in sorted(meta.fold.unique()):
        train = meta.group_id.isin(normal_groups) & meta.fold.ne(fold)
        test = meta.fold.eq(fold)
        tr, te = np.flatnonzero(train), np.flatnonzero(test)
        train_groups = sorted(meta.loc[train, "group_id"].unique())
        test_groups = sorted(meta.loc[test, "group_id"].unique())
        if set(train_groups) & set(test_groups) or len(train_groups) < 2:
            raise ValueError("Invalid normal-only group partition")
        if set(meta.loc[train, "label"]) != {"normal"}:
            raise ValueError("Abnormal observations reached normal training")
        ledger.append(dict(fold=int(fold), train_groups=train_groups, test_groups=test_groups,
                           training_windows=len(tr), evaluation_windows=len(te)))
        weights = hierarchical_weights(meta.iloc[tr])
        predictions = {"persistence": np.broadcast_to(anchors[te, None], (len(te), H, 8, 2))}
        for model in MODES:
            fitted = _fit_ridge(features[model][tr], residual[tr], mask[tr], weights, ALPHA)
            evaluate = (model, "reversed") if model == "directional" else (model,)
            for treatment in evaluate:
                z = (features[treatment][te] - fitted["mean"]) / fitted["scale"]
                change = (z @ fitted["coef"] + fitted["intercept"]).reshape(-1, H, 8, 2)
                predictions[treatment] = anchors[te, None] + change
        keys = ["group_id", "source_id", "sequence_id", "window_id", "label", "fold"]
        for treatment, prediction in predictions.items():
            for horizon in HORIZONS:
                error = window_errors(x[te], valid[te], prediction, horizon=horizon)
                errors.append(meta.iloc[te][keys].assign(model=treatment, horizon=horizon, error=error))
    windows = pd.concat(errors, ignore_index=True)
    scores = group_scores(windows)
    return scores, compare(scores), ledger


def execute(project, coverage=None):
    project = Path(project).resolve()
    coverage = Path(coverage or project / "artifacts/draft04_coverage")
    output = project / "artifacts/draft04_forecast"
    identity = json.loads((coverage / "cohort_identity.json").read_text())
    if identity["identity"] != "draft04-boxed-native-10hz-disjoint-v1":
        raise ValueError("Unexpected cohort identity")
    for name in ("windows.npz", "windows.csv"):
        if sha256_file(coverage / name) != identity["outputs"][name]:
            raise ValueError(f"Changed cohort input: {name}")
    meta = pd.read_csv(coverage / "windows.csv", keep_default_na=False)
    with np.load(coverage / "windows.npz", allow_pickle=False) as data:
        x, valid, times = data["x"], data["valid"], data["times"]
    with threadpool_limits(limits=1):
        scores, contrasts, ledger = run(x, valid, times, meta)
    scores.to_csv(output / "recording_errors.csv", index=False)
    contrasts.to_csv(output / "paired_contrasts.csv", index=False)
    (output / "fit_membership.json").write_text(json.dumps(ledger, indent=2) + "\n")
    paths = [
        coverage / "windows.csv", coverage / "windows.npz", coverage / "cohort_identity.json",
        output / "protocol.md",
        Path(__file__), project / "worldmodels/v2_models.py", project / "worldmodels/v2_runner.py",
        output / "recording_errors.csv", output / "paired_contrasts.csv", output / "fit_membership.json",
    ]
    import importlib.metadata
    import platform
    record = {
        "identity": "medwm-motion-direction-v1", "ridge_alpha": ALPHA,
        "training_fits": len(ledger) * len(MODES), "group_bootstrap_seed": SEED,
        "group_bootstrap_repetitions": 10000, "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in
                     ("numpy", "pandas", "scikit-learn", "torch", "threadpoolctl")},
        "sha256": {str(p.relative_to(project)): sha256_file(p) for p in paths},
    }
    (output / "result_manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    return contrasts

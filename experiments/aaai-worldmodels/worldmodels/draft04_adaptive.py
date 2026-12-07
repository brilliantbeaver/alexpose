"""Use a retrospective within-prefix forecast to weight the next posture transition."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import LABELS, sha256_file
from .v2_models import TARGET_JOINTS, _fit_ridge, hierarchical_weights

ARMS = ("persistence", "posture", "half", "constant", "adaptive")
FIELDS = (*ARMS, "weight", "at_zero", "at_one", "fallback")


def state(block, visible):
    """Extract an eight-sample latest-posture representation without a future."""
    if block.shape[1:] != (8, 8, 2) or visible.shape != block.shape[:-1]:
        raise ValueError("Expected eight samples and eight distal leg landmarks")
    known = visible.any(axis=1)
    idx = 7 - visible[:, ::-1].argmax(axis=1)
    last = block[np.arange(len(block))[:, None], idx, np.arange(8)]
    anchor = np.where(known[..., None], last, 0.0)
    return np.column_stack((anchor.reshape(len(block), -1), known)), anchor, known


def coefficients(delta, observed_change, mask):
    """Per-window inner products in the same equal-leg metric used for scoring."""
    pairs = []
    for leg in (slice(0, 4), slice(4, 8)):
        keep = mask[:, :, leg, None]
        proposed = np.where(keep, delta[:, :, leg], 0.)
        observed = np.where(keep, observed_change[:, :, leg], 0.)
        n = 2 * np.maximum(1, mask[:, :, leg].sum(axis=(1, 2)))
        pairs.append(np.stack(((proposed * observed).sum(axis=(1, 2, 3)) / n,
                               (proposed ** 2).sum(axis=(1, 2, 3)) / n,
                               (observed ** 2).sum(axis=(1, 2, 3)) / n)))
    return np.mean(pairs, axis=0)


def mixing_weight(model_delta, observed_change, support):
    a, b, _ = coefficients(model_delta, observed_change, support)
    enough = (support[:, :, :4].sum((1, 2)) >= 8) & (support[:, :, 4:].sum((1, 2)) >= 8)
    use = enough & (b > 1e-12)
    weight = np.divide(a, b, out=np.full(len(a), .5), where=use)
    return np.clip(weight, 0., 1.), ~use


def group_means(frame):
    seq = frame.groupby(["group_id", "source_id", "sequence_id"])[list(FIELDS)].mean()
    return seq.groupby(["group_id", "source_id"]).mean().groupby("group_id").mean()


def predict(fitted, features):
    z = (features - fitted["mean"]) / fitted["scale"]
    return (z @ fitted["coef"] + fitted["intercept"]).reshape(-1, 8, 8, 2)


def run(x, visible, metadata):
    if metadata.window_id.duplicated().any() or metadata.groupby("group_id").fold.nunique().max() != 1:
        raise ValueError("Invalid window or group-fold assignment")
    if set(metadata.fold) != set(range(5)):
        raise ValueError("Expected five group folds")
    xy = x[:, :, TARGET_JOINTS]
    valid = visible[:, :, TARGET_JOINTS]
    past, mid, future = xy[:, :8], xy[:, 8:16], xy[:, 16:]
    fp, ap, kp = state(past, valid[:, :8])
    fm, am, km = state(mid, valid[:, 8:16])
    hist_support = valid[:, 8:16] & kp[:, None]
    target_support = valid[:, 16:] & km[:, None]
    eligible = (target_support[:, :, :4].any((1, 2)) & target_support[:, :, 4:].any((1, 2)))
    mask = np.repeat(target_support[..., None], 2, axis=-1)
    target = np.where(mask, future - am[:, None], 0.)
    past_change = mid - ap[:, None]
    rows, fits = [], []
    normal_groups = set(metadata.loc[metadata.label.eq("normal"), "group_id"])
    if normal_groups & set(metadata.loc[metadata.label.ne("normal"), "group_id"]):
        raise ValueError("Mixed normal and abnormal group requires training review")

    def fit(index):
        tr = metadata.iloc[index]
        if set(tr.label) != {"normal"}:
            raise ValueError("Non-normal observation in the posture transition fit")
        weights = hierarchical_weights(tr)
        return _fit_ridge(fm[index], target[index], mask[index], weights, 10.)

    for fold in sorted(metadata.fold.unique()):
        tr = np.flatnonzero(eligible & metadata.label.eq("normal") & metadata.fold.ne(fold))
        te = np.flatnonzero(eligible & metadata.fold.eq(fold))
        outer = sorted(metadata.iloc[tr].group_id.unique())
        tested = sorted(metadata.iloc[te].group_id.unique())
        if set(outer) & set(tested):
            raise ValueError("Training and testing share a group")
        heldout = np.full((len(tr), 2), np.nan)
        inner_members = []
        for i in range(3):
            val_groups = outer[i::3]
            iv = metadata.iloc[tr].group_id.isin(val_groups).to_numpy()
            fitted = fit(tr[~iv])
            p = predict(fitted, fm[tr[iv]])
            heldout[iv] = coefficients(p, target[tr[iv]], target_support[tr[iv]])[:2].T
            inner_members.append(val_groups)
        if not np.isfinite(heldout).all():
            raise ValueError("Inner out-of-group predictions are incomplete")
        numer, denom = np.average(heldout, axis=0, weights=hierarchical_weights(metadata.iloc[tr]))
        constant = float(np.clip(numer / denom, 0, 1)) if denom > 1e-12 else .5
        fitted = fit(tr)
        adaptive, fallback = mixing_weight(predict(fitted, fp[te]), past_change[te], hist_support[te])
        future_delta = predict(fitted, fm[te])
        a, b, c = coefficients(future_delta, target[te], target_support[te])
        out = metadata.iloc[te][["window_id","sequence_id","source_id","group_id","label","fold"]].copy()
        for arm, w in zip(ARMS, (0, 1, .5, constant, adaptive), strict=True):
            out[arm] = c - 2*w*a + w*w*b
        out = out.assign(weight=adaptive, at_zero=adaptive == 0, at_one=adaptive == 1, fallback=fallback)
        rows.append(out)
        fits.append(dict(fold=int(fold), training_groups=outer, test_groups=tested,
                         inner_validation_groups=inner_members, inner_constant=constant))
    return pd.concat(rows, ignore_index=True), fits


def summarize(rows):
    focal = rows.label.isin(LABELS)
    panels = [("all", rows), ("normal", rows[rows.label.eq("normal")]),
              ("four focal conditions", rows[focal & rows.label.ne("normal")]),
              ("seven other contexts", rows[~focal]),
              ("six other contexts excluding exercise", rows[~focal & rows.label.ne("exercise")])]
    panels += [(f"label: {label}", obs) for label, obs in rows.groupby("label")]
    summaries, records = [], []
    for panel, obs in panels:
        groups = group_means(obs)
        records.append(groups.assign(panel=panel).reset_index())
        draws = np.random.default_rng(271129).integers(len(groups), size=(10_000, len(groups)))
        for ref in ARMS[:-1]:
            gain = (groups[ref] - groups.adaptive).to_numpy()
            interval = np.quantile(gain[draws].mean(axis=1), [.025, .975]) if len(groups) >= 5 else (np.nan, np.nan)
            summaries.append(dict(panel=panel, reference=ref, windows=len(obs), groups=len(groups),
                reference_mse=groups[ref].mean(), adaptive_mse=groups.adaptive.mean(),
                gain=gain.mean(), lower95=interval[0], upper95=interval[1], wins=int((gain > 0).sum()),
                mean_weight=groups.weight.mean(), fraction_zero=groups.at_zero.mean(),
                fraction_one=groups.at_one.mean(), fraction_fallback=groups.fallback.mean()))
    return pd.DataFrame(summaries), pd.concat(records, ignore_index=True)


def execute(project):
    project = Path(project)
    inputs = project / "artifacts/draft04_coverage"
    output = project / "artifacts/draft04_adaptive"
    receipt = json.loads((inputs / "cohort_identity.json").read_text())
    for name in ("windows.npz", "windows.csv"):
        if sha256_file(inputs / name) != receipt["outputs"][name]:
            raise ValueError(f"Changed input {name}")
    meta = pd.read_csv(inputs / "windows.csv", keep_default_na=False)
    with np.load(inputs / "windows.npz", allow_pickle=False) as data, threadpool_limits(limits=1):
        rows, fits = run(data["x"], data["valid"], meta)
    summary, records = summarize(rows)
    tables = {"adaptive_windows.csv":rows, "adaptive_groups.csv":records, "adaptive_results.csv":summary}
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    paths = [output / name for name in tables] + [output / "protocol.md", Path(__file__),
        inputs / "cohort_identity.json", project / "worldmodels/v2_models.py"]
    manifest = dict(identity="medwm-prefix-mixture-v1", cohort=receipt["identity"],
        removed_windows=sorted(set(meta.window_id) - set(rows.window_id)), fits=fits,
        hashes={str(p.relative_to(project)):sha256_file(p) for p in paths})
    (output / "adaptive_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return summary

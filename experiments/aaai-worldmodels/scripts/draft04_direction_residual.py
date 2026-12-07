"""Measure incremental motion direction after normal-training-only residualization."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from worldmodels.data import LABELS, sha256_file
from worldmodels.draft04_direction import ALPHA, HORIZONS, compare, feature_sets, group_scores, motion_state
from worldmodels.v2_models import _fit_ridge, _scale_fit, hierarchical_weights, target_values
from worldmodels.v2_runner import window_errors


def project_slopes(unsigned, signed, train, weights):
    mean, scale = _scale_fit(unsigned[train], weights)
    design = np.column_stack((np.ones(len(unsigned)), (unsigned - mean) / scale))
    w = np.sqrt(weights)[:, None]
    beta, _, rank, _ = np.linalg.lstsq(design[train]*w, signed[train]*w, rcond=1e-10)
    expectation = design @ beta
    cross = (design[train].T @ ((signed[train] - expectation[train])*weights[:, None])) / weights.sum()
    return expectation, int(rank), float(np.abs(cross).max())


def execute():
    coverage = PROJECT / "artifacts/draft04_coverage"
    primary = PROJECT / "artifacts/draft04_forecast"
    output = PROJECT / "artifacts/draft04_direction_residual"
    upstream = json.loads((primary / "result_manifest.json").read_text())
    for path, expected in upstream["sha256"].items():
        if sha256_file(PROJECT / path) != expected:
            raise ValueError(f"Primary inputs changed: {path}")
    all_meta = pd.read_csv(coverage / "windows.csv", keep_default_na=False)
    use = all_meta.label.isin(LABELS)
    meta = all_meta[use].reset_index(drop=True)
    with np.load(coverage / "windows.npz", allow_pickle=False) as z:
        x, v, t = (z[k][use] for k in ("x", "valid", "times"))
    pose, slope, anchor, known = motion_state(x[:, :16], v[:, :16], t[:, :16])
    unsigned = feature_sets(pose, slope)["unsigned"]
    target, mask = target_values(x[:, 16:], v[:, 16:], anchor, known)
    ledger, errors = [], []
    with threadpool_limits(limits=1):
        for fold in json.loads((primary / "fit_membership.json").read_text()):
            tr = np.flatnonzero(meta.group_id.isin(fold["train_groups"]))
            te = np.flatnonzero(meta.group_id.isin(fold["test_groups"]))
            if (set(meta.iloc[tr].label) != {"normal"} or np.intersect1d(tr, te).size
                    or not meta.iloc[te].fold.eq(fold["fold"]).all()):
                raise ValueError("Training or test membership differs from the primary comparison")
            wt = hierarchical_weights(meta.iloc[tr])
            expectation, rank, orth = project_slopes(unsigned, slope, tr, wt)
            if orth > 1e-7:
                raise ValueError("Training residual is not orthogonal to included predictors")
            ordinary = np.column_stack((unsigned, slope - expectation))
            reversed_features = np.column_stack((unsigned, -slope - expectation))
            for arm, f in (("unsigned", unsigned), ("directional", ordinary)):
                fit = _fit_ridge(f[tr], target[tr], mask[tr], wt, ALPHA)
                variants = [(arm, f)]
                if arm == "directional":
                    variants.append(("reversed", reversed_features))
                for name, values in variants:
                    z = (values[te] - fit["mean"]) / fit["scale"]
                    pred = (z @ fit["coef"] + fit["intercept"]).reshape(-1,8,8,2) + anchor[te,None]
                    for horizon in HORIZONS:
                        error = window_errors(x[te], v[te], pred, horizon=horizon)
                        errors.append(meta.iloc[te].assign(model=name,horizon=horizon,error=error))
            ledger.append(dict(fold=fold["fold"],projection_rank=rank,maximum_absolute_weighted_cross_moment=orth))
    grouped = group_scores(pd.concat(errors, ignore_index=True))
    original = pd.read_csv(primary / "recording_errors.csv")
    keys = ["label","group_id","fold","horizon","model"]
    def unsigned_only(table):
        return table[table.model.eq("unsigned")].set_index(keys).error.sort_index()
    pd.testing.assert_series_equal(unsigned_only(grouped), unsigned_only(original))
    # The unchanged references restore the primary comparison's draw order.
    grouped_all = pd.concat([grouped, original[original.model.isin(["persistence","posture"])]], ignore_index=True)
    contrasts = compare(grouped_all)
    contrasts = contrasts[contrasts.reference.isin(["unsigned", "reversed"])]
    grouped.to_csv(output / "recording_errors.csv", index=False)
    contrasts.to_csv(output / "paired_contrasts.csv", index=False)
    paths = [Path(__file__), PROJECT/"worldmodels/draft04_direction.py", PROJECT/"worldmodels/v2_models.py",
             PROJECT/"worldmodels/v2_runner.py", primary/"result_manifest.json", output/"protocol.md",
             output/"recording_errors.csv", output/"paired_contrasts.csv",
             PROJECT/"tests/test_draft04_direction_residual.py"]
    receipt = dict(identity="medwm-direction-residual-v1", training_ledger=ledger,
                   primary_unsigned_errors_reproduced=True,
                   sha256={str(p.relative_to(PROJECT)):sha256_file(p) for p in paths})
    (output/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return contrasts


if __name__=="__main__":
    result = execute()
    print(result[result.horizon.eq(8)].to_string(index=False))

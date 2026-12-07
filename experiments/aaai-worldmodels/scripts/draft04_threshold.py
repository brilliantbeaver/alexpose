"""Measure transport of fixed lower-tail movement cutoffs from GAVD to KOA-PD-NM."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "docs/draft03"
OUT = PROJECT / "docs/draft04"
MEASURES = {"prefix_motion": "prefix_motion", "persistence": "persistence_mse"}


def grouped_reference_sensitivity():
    """Repeat the frozen rule with one mean per known recording group."""
    catalog = pd.read_csv(PROJECT / "artifacts/draft04_coverage/sequences.csv")
    relation = catalog[["source_id", "group_id"]].drop_duplicates()
    older = pd.read_csv(SOURCE / "source_anomaly_scores.csv").query("label == 'normal'")
    normals = older.merge(relation, on="source_id", how="left", validate="one_to_one")
    if normals.group_id.isna().any():
        raise ValueError("Missing recording relations")
    centers = normals.groupby("group_id")[list(MEASURES)].mean()
    external = pd.read_csv(SOURCE / "participant_scores.csv")
    rows = []
    for internal, field in MEASURES.items():
        cutoff = centers[internal].nsmallest(3).max()
        for label, group in external.groupby("label"):
            rows.append(dict(feature=field, calibration_groups=len(centers), cutoff=cutoff,
                             label=label, flagged=int((group[field] < cutoff).sum()), total=len(group)))
    return pd.DataFrame(rows)


def run():
    source_file = SOURCE / "source_anomaly_scores.csv"
    external_file = SOURCE / "participant_scores.csv"
    manifest = json.loads((SOURCE / "publication_manifest.json").read_text())["artifacts"]
    for path in (source_file, external_file):
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[path.name]:
            raise ValueError(f"Changed archived measurements: {path.name}")
    normals = pd.read_csv(source_file).query("label == 'normal'")
    external = pd.read_csv(external_file)
    assert len(normals) == normals.component_id.nunique() == 29
    assert len(external) == external.component_id.nunique() == 90
    assert np.isfinite(normals[list(MEASURES)]).all().all()
    assert np.isfinite(external[list(MEASURES.values())]).all().all()
    counts = []
    for internal, feature in MEASURES.items():
        cutoff = sorted(normals[internal])[2]
        for label, group in external.groupby("label", sort=True):
            n = len(group)
            k = int((group[feature] < cutoff).sum())
            ci = binomtest(k, n).proportion_ci()
            counts.append(dict(feature=feature, cutoff=cutoff, label=label, flagged=k,
                               total=n, rate=k/n, lower=ci.low, upper=ci.high))

    # Reuse the same resampled participants for both rules. A participant can
    # contribute to multiple pairs, so individual pairs are never resampled.
    controls = external.query("label == 'normal'")
    cases = external.query("label != 'normal'").sort_values("label")
    strata = [np.flatnonzero(cases.label.to_numpy() == label) for label in cases.label.unique()]
    matrices = []
    for feature in MEASURES.values():
        diff = controls[feature].to_numpy()[None, :] - cases[feature].to_numpy()[:, None]
        matrices.append((diff > 0) + 0.5 * (diff == 0))
    rng = np.random.default_rng(20261121)
    draws = []
    for _ in range(5000):
        case_idx = np.concatenate([rng.choice(rows, size=len(rows)) for rows in strata])
        normal_idx = rng.integers(0, len(controls), size=len(controls))
        draws.append(np.mean((matrices[0]-matrices[1])[np.ix_(case_idx, normal_idx)]))
    result = dict(auc_prefix=float(matrices[0].mean()), auc_future=float(matrices[1].mean()),
                  difference=float((matrices[0]-matrices[1]).mean()),
                  interval=np.quantile(draws,[0.025,0.975]).tolist(),
                  input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [source_file, external_file]})
    return pd.DataFrame(counts), result


if __name__ == "__main__":
    grouped_reference_sensitivity().to_csv(OUT/"threshold_group_sensitivity.csv", index=False)
    rates, ranks = run()
    rates.to_csv(OUT/"threshold_rates.csv", index=False)
    (OUT/"threshold_ranking.json").write_text(json.dumps(ranks, indent=2)+"\n")
    print(rates.to_string(index=False))
    print(ranks)

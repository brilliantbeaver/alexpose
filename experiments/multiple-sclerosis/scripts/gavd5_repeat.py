"""Post-primary sensitivity to the shuffled assignment of source videos to five folds."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import gavd5_models as study

SEEDS = (43, 44)
DEST = study.BASE / "robustness"


def source_folds(seed):
    # Use every media-eligible source, including sources whose sequences later fail pose QC.
    sources = pd.read_csv(study.BASE / "folds.csv").sort_values("source_id").reset_index(drop=True)
    primary = sources.fold.copy()
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (_, test) in enumerate(splitter.split(sources.source_id, sources.label), start=1):
        sources.loc[test, "fold"] = fold
    if seed == 42 and not sources.fold.equals(primary):
        raise ValueError("This partition algorithm differs from the primary experiment.")
    return sources.assign(split_seed=seed)


def summary(seed, pred):
    scores = {m: study.score(pred[pred.model.eq(m)])["source_macro_recall"] for m in ["rf", "adapted"]}
    return dict(split_seed=seed, analysis="primary" if seed == 42 else "post_primary_sensitivity",
                n_sequences=pred.seq.nunique(), n_sources=pred.source_id.nunique(),
                rf=scores["rf"], adapted=scores["adapted"], adapted_minus_rf=scores["adapted"] - scores["rf"])


def verify():
    study.verify()
    report = json.loads((DEST / "run.json").read_text())
    if report["code_sha256"] != study.sha(Path(__file__)) or report["primary_code_sha256"] != study.code_hashes():
        raise ValueError("The recorded fitting or sensitivity code has changed.")
    if report["primary_prediction_sha256"] != study.sha(study.OUT / "predictions.csv"):
        raise ValueError("The primary predictions have changed.")
    for name, digest in report["result_sha256"].items():
        if study.sha(DEST / name) != digest:
            raise ValueError(f"Changed sensitivity result: {name}")
    memberships = pd.read_csv(DEST / "folds.csv")
    predictions = pd.read_csv(DEST / "predictions.csv")
    if set(predictions.split_seed) != set(SEEDS):
        raise ValueError("Missing sensitivity runs.")
    eligible = study.eligible_rows().drop(columns="fold")
    checks = [summary(42, pd.read_csv(study.OUT / "predictions.csv"))]
    for seed in SEEDS:
        expected = source_folds(seed)
        saved = memberships[memberships.split_seed.eq(seed)].reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, saved)
        scored = eligible.merge(expected, on=["source_id", "label"], validate="many_to_one")
        test = predictions[predictions.split_seed.eq(seed)]
        if set(test.model) != set(study.METHODS):
            raise ValueError("Missing methods in a sensitivity run.")
        for _, part in test.groupby("model"):
            audit = scored.merge(part, on=list(scored.columns), how="outer", indicator=True, validate="one_to_one")
            if not audit._merge.eq("both").all() or not audit.predicted.isin(study.LABELS).all():
                raise ValueError("Incorrect sensitivity held-out assignments or missing sequences.")
        checks.append(summary(seed, test))
    pd.testing.assert_frame_equal(pd.DataFrame(checks), pd.read_csv(DEST / "summary.csv"))
    return pd.DataFrame(checks)


def fit(scratch):
    study.verify()
    source_folds(42)
    rows = study.eligible_rows()
    tensors, features = [], []
    for seq in rows.seq:
        x, angles, _ = study.read_sequence(study.BASE / f"poses/{seq}.npz")
        tensors.append(x)
        features.append(angles)
    x = torch.from_numpy(np.stack(tensors))
    angles = pd.DataFrame(features).to_numpy()
    memberships, oof = [], []
    summaries = [summary(42, pd.read_csv(study.OUT / "predictions.csv"))]
    for seed in SEEDS:
        folds = source_folds(seed)
        memberships.append(folds)
        repeat = rows.assign(fold=rows.source_id.map(folds.set_index("source_id").fold))
        tables = defaultdict(list)
        for fold in range(1, 6):
            # Fresh fit with identical per-fold seeds and budgets. Only source allocation changes.
            study.fit_fold(repeat, x, angles, fold, tables, scratch)
        pred = pd.DataFrame(tables["predictions"]).assign(split_seed=seed)
        oof.append(pred)
        summaries.append(summary(seed, pred))
        print(f"Completed five new fits with split seed {seed}", flush=True)
    tables = {"folds.csv": pd.concat(memberships), "predictions.csv": pd.concat(oof),
              "summary.csv": pd.DataFrame(summaries)}
    hashes = {}
    for name, data in tables.items():
        data.to_csv(scratch / name, index=False)
        hashes[name] = study.sha(scratch / name)
    report = dict(analysis="post-primary split sensitivity", split_seeds=list(SEEDS),
                  primary_split_seed=42, primary_prediction_sha256=study.sha(study.OUT / "predictions.csv"),
                  code_sha256=study.sha(Path(__file__)), primary_code_sha256=study.code_hashes(),
                  result_sha256=hashes)
    (scratch / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in [*tables, "run.json"]:
        (scratch / name).replace(DEST / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify both repeat splits, OOF coverage and endpoints.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if not args.verify:
            DEST.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=DEST) as scratch:
                fit(Path(scratch))
        print(verify().to_string(index=False))

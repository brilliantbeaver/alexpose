"""Publish small, inspectable prediction results from a completed frozen fit."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from aaai_gait.draft04_detector_windows import materialize
from aaai_gait.draft04_masks import evaluation_banks
from aaai_gait.retained_prediction import iter_feature_batches
from aaai_gait.data import file_sha256

BASE = Path(__file__).resolve().parents[1]
EVIDENCE = BASE / "docs/draft04/evidence/prediction"


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, default=EVIDENCE)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    run = args.run
    record = json.loads((run / "result.json").read_text())
    for filename, expected in record["output_hashes"].items():
        if file_sha256(run / filename) != expected:
            raise ValueError(f"Changed result file: {filename}")
    training_support = []
    selection = []
    for checkpoint in sorted(run.glob("*.joblib")):
        _, seed, _, fold = checkpoint.stem.split("_")
        for policy, model in joblib.load(checkpoint).items():
            counts = pd.DataFrame(model.metadata["source_joint_counts"])
            counts["side"] = counts.joint.map(lambda joint: "left" if joint % 2 else "right")
            for side, count in counts.groupby("side").rows.sum().items():
                training_support.append(dict(seed=int(seed), outer_fold=int(fold), policy=policy, side=side,
                                             eligible_training_targets=count))
            recipe = model.metadata["selected_recipe"]
            selection.append(dict(seed=int(seed), outer_fold=int(fold), policy=policy,
                                  fitting_sources=len(model.base.metadata["normal_sources"]),
                                  chosen_own_alpha=recipe["own_alpha"], chosen_both_alpha=recipe["both_alpha"],
                                  own_multiplier=recipe["own_multiplier"], both_multiplier=recipe["both_multiplier"],
                                  own_rank=model.own.feature_rank, both_rank=model.both.feature_rank,
                                  passed_support_gate=recipe["relational_supported"]))
    published = []
    for filename, out_name in [
        ("normal_source_losses.csv", "new_normal_source_losses.csv"),
        ("normal_roles.csv", "new_normal_roles.csv"),
        ("distinct_target_coverage.csv", "new_target_coverage.csv"),
        ("paired_effects.csv", "new_paired_effects.csv"),
    ]:
        if (run / filename).is_file():
            (out / out_name).write_bytes((run / filename).read_bytes())
            published.append(out_name)
    for filename, rows in (("new_training_targets.csv", training_support), ("new_model_selection.csv", selection)):
        pd.DataFrame(rows).to_csv(out / filename, index=False)
        published.append(filename)
    cmd = record["command"]
    accepted = Path(cmd[cmd.index("--accepted")+1])
    roles = pd.read_csv(cmd[cmd.index("--roles")+1])
    if file_sha256(accepted) != record["accepted_sha256"]:
        raise ValueError("Worked-example cohort input changed since fitting")
    windows, metadata = materialize(accepted)
    bank = evaluation_banks()["grouped"]
    seed = record["training_seeds"][0]
    for fold in range(4):
        models = joblib.load(run / f"seed_{seed}_fold_{fold}.joblib")
        test = set(roles.loc[roles[f"role_fold_{fold}"].eq("test"), "source_id"])
        found = False
        for idx, row in metadata.iterrows():
            if row.source_id not in test or row.label != "normal":
                continue
            x = windows[idx].coordinates()[None]
            for keys, features in iter_feature_batches(x, bank, rule="paired_legs"):
                which = np.flatnonzero(keys.joint.eq(27).to_numpy())
                if not len(which):
                    continue
                k = which[0]
                predictions = models["A"].predict(features.subset(which[:1]))
                predictions["exchanged"] = models["X"].predict(features.subset(which[:1]))["both"]
                predictions["observed"] = features.target[k]
                example = pd.DataFrame(dict(sample=np.arange(4), source_id=row.source_id, sequence_id=row.sequence_id,
                                            start_seconds=row.start_seconds, patch=keys.patch_index.iloc[k], joint=27,
                                            side="left", scope="new held-out grouped-bank example", policy="A and X",
                                            outer_fold=fold, mask_id=keys.mask_id.iloc[k]))
                for name, values in predictions.items():
                    example[[name+"_x",name+"_y"]] = values.reshape(4,2)
                example.to_csv(out / "new_worked_prediction.csv", index=False)
                published.append("new_worked_prediction.csv")
                found = True
                break
            if found:
                break
        if found:
            break
    (out / "new_run.json").write_text(json.dumps(dict(record, published={n: file_sha256(out / n) for n in published}), indent=2) + "\n")


if __name__ == "__main__":
    main()

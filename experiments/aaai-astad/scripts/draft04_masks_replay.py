"""Recover the original completion estimates and freeze value-independent controls."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from aaai_gait.draft04_masks import mask_audit
from audit_normal_completion import summarize

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "docs/draft04/evidence/prediction"
OLD = BASE / "docs/draft03/advisory/completion_audit_v1"
RUN = "d66e1b126c9d9a9adf1b"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    arg = argparse.ArgumentParser(__doc__)
    arg.add_argument("--archive", type=Path, default=BASE / "artifacts/iteration02" / RUN)
    args = arg.parse_args()
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    file = args.archive / "source_scores.csv"
    identities = json.loads((BASE / "docs/draft03/study_evidence.json").read_text())
    evidence = identities["input_hashes"] if "input_hashes" in identities else next(
        value for value in identities.values() if isinstance(value, dict) and f"artifacts/iteration02/{RUN}/source_scores.csv" in value
    )
    expected = evidence[f"artifacts/iteration02/{RUN}/source_scores.csv"]
    if sha(file) != expected:
        raise ValueError("Source rows differ from the published frozen identity")
    scores = pd.read_csv(file)
    rows = scores.loc[scores.binary_label.eq(0)].copy()
    for branch in ("base", "own", "both"):
        rows[f"loss_{branch}"] = (rows[f"left_loss_{branch}"] + rows[f"right_loss_{branch}"]) / 2
    rows = rows[["source_id", "cluster_id", "outer_fold", "policy", "bank", "loss_base", "loss_own", "loss_both"]]
    if len(rows) != 28 * 6 or rows.duplicated(["source_id", "policy", "bank"]).any() or rows.isna().any().any():
        raise ValueError("Incomplete normal-source loss table")
    rows.to_csv(OUT / "archived_normal_losses.csv", index=False)
    summary = []
    inputs = {"iteration02/" + RUN + "/source_scores.csv": expected}
    manifest = json.loads((OLD / "audit_manifest.json").read_text())
    for bank in ("U", "E_leg"):
        audit_file = OLD / f"gavd_{bank}_normal_source_losses.csv"
        inputs[str(audit_file.relative_to(BASE))] = sha(audit_file)
        if sha(audit_file) != manifest["outputs"][audit_file.name]:
            raise ValueError("Changed input in historical completion audit")
        bank_rows = rows.loc[rows.bank.eq(bank)]
        u = bank_rows.loc[bank_rows.policy.eq("U")].sort_values("source_id").set_index("source_id")
        a = bank_rows.loc[bank_rows.policy.eq("A")].sort_values("source_id").set_index("source_id")
        direct = pd.read_csv(audit_file).sort_values("source_id").set_index("source_id")
        assert u.index.equals(a.index) and u.index.equals(direct.index)
        np.testing.assert_allclose(u.loss_both, direct.loss_U_both, atol=1e-14)
        np.testing.assert_allclose(a.loss_both, direct.loss_A_both, atol=1e-14)
        for comparator, candidate, table, label in [
            ("loss_own", "loss_both", u, "opposite_leg_given_random_training"),
            ("loss_U_both", "loss_A_both", direct, "anatomical_given_both_legs"),
        ]:
            result, _, _ = summarize(table.reset_index(), "GAVD", bank, "recording", comparator, candidate)
            summary.extend([dict(r, contrast=label) for r in result])
    ext = OLD / "external_normal_participant_losses.csv"
    inputs[str(ext.relative_to(BASE))] = sha(ext)
    if sha(ext) != manifest["outputs"][ext.name]:
        raise ValueError("Changed external participant losses")
    result, _, _ = summarize(pd.read_csv(ext), "Laboratory", "U", "participant", "loss_own", "loss_both")
    summary.extend([dict(r, contrast="opposite_leg") for r in result])
    pd.DataFrame(summary).to_csv(OUT / "archived_paired_replay.csv", index=False)
    examples = args.archive / "target_predictions.csv"
    example_sha = json.loads((args.archive / "artifact_hashes.json").read_text())[examples.name]
    if sha(examples) != example_sha:
        raise ValueError("The archived example predictions have changed")
    inputs["iteration02/" + RUN + "/target_predictions.csv"] = example_sha
    raw = pd.read_csv(examples)
    # Use a held-out ankle, chosen in archival row order without reading losses.
    pool = raw.query("policy == 'A' and bank == 'E_leg' and label == 'normal' and joint == 27")
    heldout_ids = rows[["outer_fold", "source_id"]].drop_duplicates()
    example = pool.merge(heldout_ids, on=["outer_fold", "source_id"], validate="many_to_one").iloc[0]
    worked = pd.DataFrame(dict(sample=range(4), scope="original held-out grouped-bank example",
                               source_id=example.source_id, sequence_id=example.sequence_id,
                               joint=example.joint, side="left", patch=example.patch_index, policy=example.policy,
                               outer_fold=example.outer_fold, mask_id=example.mask_id))
    for prefix, label in (("Y", "observed"), ("base", "base"), ("own", "own"), ("both", "both")):
        for axis, name in enumerate(("x", "y")):
            worked[f"{label}_{name}"] = [example[f"{prefix}_{2 * i + axis}"] for i in range(4)]
        if label != "observed":
            measured = worked[["observed_x", "observed_y"]].to_numpy()
            prediction = worked[[label + "_x", label + "_y"]].to_numpy()
            np.testing.assert_allclose(np.mean((prediction - measured) ** 2), example["loss_" + label])
    worked.to_csv(OUT / "worked_prediction.csv", index=False)
    audit = mask_audit()
    (OUT / "mask_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    record = dict(scope="Replay of archived source and participant losses, plus prospective mask construction",
                  gavd_run=RUN, external_run="external_fb9d0d23b56ce29fd846",
                  inputs=inputs, bootstrap_seed=42, bootstrap_draws=1000,
                  command="python scripts/draft04_masks_replay.py --archive /path/to/" + RUN,
                  wall_seconds=time.perf_counter() - start,
                  outputs={name: sha(OUT / name) for name in
                           ("archived_normal_losses.csv", "archived_paired_replay.csv", "mask_audit.json", "worked_prediction.csv")},
                  producer_sha256=sha(Path(__file__)), masking_sha256=sha(BASE / "aaai_gait/draft04_masks.py"))
    (OUT / "replay_record.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()

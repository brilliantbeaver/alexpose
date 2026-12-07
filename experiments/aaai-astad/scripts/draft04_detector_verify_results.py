"""Recheck public and local fingerprints of the complete all-folder detector."""
import json
from pathlib import Path

from aaai_gait.data import file_sha256
from aaai_gait.draft04_detector_windows import EXPERIMENT
from draft04_detector_full_contract import MODEL_ROOT, RECEIPT, check


def read(path):
    return json.loads(path.read_text())


def main():
    public = EXPERIMENT / "docs/draft04/evidence/detection/full"
    design = public / "clock_disjoint_design"
    freeze = public / "freeze.json"
    identity = read(freeze)["identity"]
    local = EXPERIMENT / "artifacts/draft04/detection" / identity
    verified = {}
    comparisons = 0

    def match(path, expected):
        nonlocal comparisons
        actual = file_sha256(path)
        if actual != expected:
            raise ValueError(f"Fingerprint mismatch for {path.relative_to(EXPERIMENT)}")
        comparisons += 1
        verified[str(path.relative_to(EXPERIMENT))] = actual

    check(MODEL_ROOT)
    match(local / "freeze.json", file_sha256(freeze))
    design_receipt = read(design / "design.json")
    match(design / "window_schedule.csv.gz", design_receipt["keep_list_sha256"])
    match(RECEIPT, design_receipt["design"]["normal_model_contract_sha256"])
    if any(read(design / "freeze_order.json")["full_score_receipts_present_at_strict_freeze_check"].values()):
        raise ValueError("Expected each score receipt to follow the strict freeze")
    for seed in (42, 1042):
        result = public / f"seed_{seed}"
        raw = local / f"seed_{seed}"
        publication = read(result / "publication.json")
        match(freeze, publication["freeze_sha256"])
        match(raw / "run.json", publication["detector_run"])
        run = read(raw / "run.json")
        for directory, pairs in ((raw, run["outputs"]), (MODEL_ROOT, run["model_sha256"]),
                                 (result, publication["public_sha256"])):
            for name, sha in pairs.items():
                match(directory / name, sha)
        for name, sha in publication["writer_sha256"].items():
            match(EXPERIMENT / "scripts" / name, sha)
        strict = result / "clock_disjoint"
        sr = read(strict / "summary.json")
        match(design / "design.json", sr["strict_freeze_sha256"])
        match(raw / "scenario_scores.csv", sr["parent_scenario_sha256"])
        match(strict / "recording_scores.csv", sr["strict_recording_sha256"])
        match(strict / "canonical_upload_scores.csv", sr["canonical_recording_sha256"])
        for fold, sha in sr["movement_fit_checks"].items():
            match(raw / f"movement_fit_{fold}.json", sha)
        for section, prefix in ((result, "finite_sequence_support"), (strict, "strict_support")):
            ledger = local / f"{prefix}_{seed}"
            s = read(section / "sequence_contribution.json")
            match(ledger / "sequence_receipt.json", s["sequence_receipt_sha256"])
            match(ledger / "sequence_rows.csv", s["all_scheduled_rows_sha256"])
            match(section / "sequence_contribution.csv", s["complete_csv_sha256"])
            match(section / "sequence_contribution_rows.csv.gz", s["rows_sha256"])
            match(section / "recording_scores.csv", s["ranking_sha256"])
            for name, sha in read(ledger / "sequence_receipt.json")["output_sha256"].items():
                match(ledger / name, sha)
        pool = result / "sequence_pooling"
        r = read(pool / "summary.json")
        match(raw / "scenario_scores.csv", r["source_scenarios_sha256"])
        match(pool / "recording_scores.csv", r["output_recordings_sha256"])
        match(EXPERIMENT / "scripts/draft04_detector_pool.py", r["implementation_sha256"])
        overlap = read(result / "focal_folder_comparison.json")
        match(result / "recording_scores.csv", overlap["catalog_scores_sha256"])
        match(public.parent / "full_focal" / f"seed_{seed}/recording_scores.csv", overlap["focal_scores_sha256"])
    record = dict(identity=identity, prediction_model=MODEL_ROOT.name, seeds=[42,1042],
                  comparisons=comparisons, distinct_verified_files=len(verified), verified_sha256=verified)
    (public / "verification.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"Verified {comparisons} fingerprints for {len(verified)} distinct files.")


if __name__ == "__main__":
    main()

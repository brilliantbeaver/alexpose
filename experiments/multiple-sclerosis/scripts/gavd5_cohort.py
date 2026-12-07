"""Build the five-label GAVD media cohort and freeze one test fold per source.

Run with the experiment interpreter. Paths in the tables are repository-relative.
Use --retry-missing with the root environment for an explicit network refresh.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ambient.utils.youtube_cache import extract_video_id
from scripts.prepare_gavd_sequence_media import acquire, inventory, now, save_json, sha256

ANNOTATIONS = ROOT / "data/gavd"
MEDIA = ROOT / "data/videos-gavd"
CLIPS = ROOT / "data/videos-ms/gavd-sequences"
OUT = Path(__file__).resolve().parents[1] / "artifacts/gavd5"
REQUESTED = {"normal": 291, "parkinsons": 47, "stroke": 76, "cerebral palsy": 60, "myopathic": 183}
SEED = 42


def indexed(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {key}")
    return result


def load_json(path):
    return json.loads(path.read_text())


def assign_folds(table):
    """Stratify one sorted row per eligible source; propagate the fold to its sequences."""
    eligible = table.loc[table.eligible]
    sources = eligible[["source_id", "label"]].drop_duplicates().sort_values("source_id").reset_index(drop=True)
    if sources.source_id.duplicated().any() or sources.label.value_counts().min() < 5:
        raise ValueError("Each source must have one label, with at least five sources per label")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, held_out) in enumerate(cv.split(sources.source_id, sources.label), start=1):
        sources.loc[held_out, "fold"] = fold
    sources["fold"] = sources.fold.astype(int)
    return sources


def clip_evidence():
    """Use the per-frame verification when present or its hash-bound compact receipt."""
    manifest_path = CLIPS / "manifest.json"
    verification_path = CLIPS / "verification.json"
    receipt_path = OUT / "media_verification_receipt.json"
    sequences = indexed(load_json(manifest_path)["sequences"], "sequence_id")
    digest = sha256(manifest_path)
    if verification_path.is_file():
        checks = indexed(load_json(verification_path)["sequences"], "sequence_id")
        if sequences.keys() != checks.keys():
            raise ValueError("The clip verification inventory differs from the preparation inventory")
        for seq, record in sequences.items():
            check = checks[seq]
            expected = "verified" if record["status"] == "completed" else "missing_output"
            if (check["status"] != expected or record["video_id"] != check["video_id"]
                or record["annotation_sha256"] != check["csv_sha256"]
                or record["start_frame"] != check["start_frame"] or record["end_frame"] != check["end_frame"]):
                raise ValueError(f"Clip preparation and frame verification disagree for {seq}")
        receipt = dict(clip_manifest_sha256=digest, frame_report_sha256=sha256(verification_path),
                       verified_sequences=sum(r["status"] == "verified" for r in checks.values()),
                       verified_frames=sum(r.get("decoded_frames", 0) for r in checks.values()),
                       interpretation="Every completed clip in this exact manifest passed the prior independent frame check.")
        save_json(receipt_path, receipt)
    receipt = load_json(receipt_path)
    if receipt["clip_manifest_sha256"] != digest:
        raise ValueError("The clip manifest changed. Re-run scripts/verify_gavd_sequence_media.py.")
    return sequences, receipt


def collect(retry_missing=False):
    sequences, source_inventory = inventory(ANNOTATIONS, CLIPS)
    current_sources = indexed(source_inventory, "video_id")
    current_sequences = indexed(sequences, "sequence_id")
    baseline = load_json(MEDIA / "manifest.json")
    stored_sources = indexed(baseline["sources"], "video_id")
    verified, receipt = clip_evidence()
    if current_sources.keys() != stored_sources.keys() or verified.keys() != current_sequences.keys():
        raise ValueError("The media evidence and the current CSV inventory cover different identities")
    excluded = set(baseline["ml_exclusion_sequence_ids"])
    if not excluded.issubset(current_sequences.keys()):
        raise ValueError("Missing sequence in the reviewed exclusion list")

    retry_path = OUT / "media_retries.json"
    retries = {}
    if retry_path.exists():
        retries = indexed(load_json(retry_path), "source_id")
    for source_id, src in current_sources.items():
        if extract_video_id(src["url"]) != source_id:
            raise ValueError(f"URL and video ID disagree for {source_id}")
        recorded = stored_sources[source_id]
        if retry_missing and recorded["status"] != "available":
            result = acquire(src, MEDIA)
            retries[source_id] = dict(source_id=source_id, label=src["gait_pat"],
                                      checked_at_utc=now(), result=result)
            save_json(retry_path, list(retries.values()))
        if recorded["status"] != "available" and source_id in retries:
            recorded.update(retries[source_id]["result"])
        if recorded["status"] == "available":
            if sha256(ROOT / recorded["path"]) != recorded["sha256"]:
                raise ValueError(f"Source hash changed for {source_id}. Re-probe and review the media.")
        else:
            if list((MEDIA / src["gait_pat"]).glob(f"{source_id}.*")):
                raise ValueError(f"New media present for {source_id}. Re-run with --retry-missing to probe it.")

    rows = []
    for seq, s in current_sequences.items():
        source_id = s["video_id"]
        src = stored_sources[source_id]
        evidence = verified[seq]
        if (s["annotation_sha256"], source_id, s["start_frame"], s["end_frame"]) != (
            evidence["annotation_sha256"], evidence["video_id"], evidence["start_frame"], evidence["end_frame"]
        ):
            raise ValueError(f"Frame verification evidence differs from current annotations for {seq}")
        probe = src.get("probe", {})
        reason = "eligible"
        if src["status"] != "available":
            reason = "source_unavailable"
        elif s["end_frame"] > probe["decoded_frames"]:
            reason = "source_too_short"
        elif seq in excluded:
            reason = "reviewed_video_reference_mismatch"
        info = s["annotation_video_info"]
        with (ROOT / s["annotation_csv"]).open(newline="") as handle:
            views = sorted({r["cam_view"] for r in csv.DictReader(handle)})
        rows.append(dict(seq=seq, source_id=source_id, label=s["gait_pat"], url=src["url"],
                         csv_path=s["annotation_csv"], csv_sha256=s["annotation_sha256"],
                         first_frame=s["start_frame"], last_frame=s["end_frame"], n_frames=s["expected_frames"],
                         cam_views="|".join(views), annotation_width=info["width"], annotation_height=info["height"],
                         video_path=src.get("path", ""), video_sha256=src.get("sha256", ""),
                         decoded_width=probe.get("width"), decoded_height=probe.get("height"),
                         decoded_fps=float(Fraction(probe["avg_frame_rate"])) if probe else None,
                         source_decoded_frames=probe.get("decoded_frames"),
                         previous_clip_verification="verified" if evidence["status"] == "completed" else "missing_output", eligible=reason == "eligible", reason=reason))
    return pd.DataFrame(rows).sort_values(["source_id", "first_frame", "seq"]), receipt


def build(retry_missing=False):
    OUT.mkdir(parents=True, exist_ok=True)
    table, receipt = collect(retry_missing)
    if set(table.label) != set(REQUESTED):
        raise ValueError("Unexpected cohort labels")
    folds = assign_folds(table)
    table = table.merge(folds[["source_id", "fold"]], on="source_id", how="left", validate="many_to_one")
    table.loc[~table.eligible, "fold"] = pd.NA
    table["fold"] = table.fold.astype("Int64")
    hashes = table.loc[table.video_sha256 != "", ["source_id", "video_sha256"]].drop_duplicates()
    if hashes.video_sha256.duplicated().any():
        raise ValueError("Identical video bytes occur under more than one source ID. Reconcile the groups.")
    table.to_csv(OUT / "cohort.csv", index=False)
    folds.to_csv(OUT / "folds.csv", index=False)
    overlapping = []
    sources_with_overlap = set()
    for source, group in table.groupby("source_id"):
        for a, b in combinations(group.itertuples(), 2):
            shared = min(a.last_frame, b.last_frame) - max(a.first_frame, b.first_frame) + 1
            if shared > 0:
                overlapping.append(dict(source_id=source, seq_a=a.seq, seq_b=b.seq, shared_frames=shared))
                sources_with_overlap.add(source)
    save_json(OUT / "cohort_overlaps.json", overlapping)
    summary = []
    for label, requested in REQUESTED.items():
        rows = table[table.label == label]
        ok = rows[rows.eligible]
        summary.append(dict(label=label, requested=requested, annotation_sequences=len(rows),
                            annotation_sources=rows.source_id.nunique(), annotation_frames=int(rows.n_frames.sum()),
                            verified_clips=int((rows.previous_clip_verification == "verified").sum()),
                            media_eligible=len(ok), eligible_sources=ok.source_id.nunique(),
                            eligible_frames=int(ok.n_frames.sum())))
    pd.DataFrame(summary).to_csv(OUT / "cohort_counts.csv", index=False)
    report = dict(source_commit=load_json(ANNOTATIONS / "source/manifest.json")["commit"],
                  annotation_manifest_sha256=sha256(ANNOTATIONS / "source/manifest.json"),
                  media_manifest_sha256=sha256(MEDIA / "manifest.json"),
                  clip_verification_sha256=receipt["frame_report_sha256"],
                  cohort_sha256=sha256(OUT / "cohort.csv"), folds_sha256=sha256(OUT / "folds.csv"),
                  grouping="one sorted row per eligible YouTube source ID",
                  splitter="StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
                  overlapping_sequence_pairs=len(overlapping), sources_with_overlap=len(sources_with_overlap),
                  reasons=dict(Counter(table.reason)), counts=summary)
    save_json(OUT / "cohort_summary.json", report)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-missing", action="store_true")
    args = parser.parse_args()
    build(args.retry_missing)
    print((OUT / "cohort_counts.csv").read_text(), end="")

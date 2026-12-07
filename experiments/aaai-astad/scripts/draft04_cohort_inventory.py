"""Audit the local encodings and reconstruct the annotation-to-selection ledger."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.draft04_cohort import CACHE, ROOT, FOCAL, resolve_source
from aaai_gait.study_data import build_study_manifest
from aaai_gait.iteration_data import audit_media

REG_SHA = "b6796eb942e55cddaeb6c181e7be15266f2facc2559489dddf986546d40a57f9"
WIN_SHA = "1acb3a13f843d01d147852efd1a7286ef6c70253afbdc9d17e14d7370e440ec0"


def make_inventory(historical, output, plan_directory):
    output.mkdir(parents=True, exist_ok=True)
    plan_directory.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    for name, expected in (
        ("source_registry.csv", REG_SHA),
        ("window_metadata.csv", WIN_SHA),
    ):
        if file_sha256(historical / name) != expected:
            raise ValueError(f"Historical archive hash mismatch: {name}")
    registry = pd.read_csv(historical / "source_registry.csv", keep_default_na=False)
    history = pd.read_csv(historical / "window_metadata.csv", keep_default_na=False)
    prior_sources = registry.loc[registry.prior_use.eq("previous_study"), "source_id"]
    ann = build_study_manifest(ROOT, prior_sources=prior_sources.tolist())
    ann["prior_use"] = ann.source_id.map(
        registry.set_index("source_id").prior_use
    ).fillna("outside_304_upload_registry")
    manifest = json.loads((ROOT / "data/videos-gavd/manifest.json").read_text())
    historical_sources = {r["video_id"]: r for r in manifest["sources"]}
    old_media = json.loads(
        (ROOT / "data/videos-ms/gavd-sequences/manifest.json").read_text()
    )
    old_seq = {r["sequence_id"]: r for r in old_media["sequences"]}
    lookup = registry.set_index("source_id").video_sha256.to_dict()

    def inspect(source):
        entry = historical_sources.get(source, {})
        path = resolve_source(source, entry)
        rec = dict(
            source_id=source,
            manifest_status=entry.get("status", "outside_focal_manifest"),
            manifest_sha256=entry.get("sha256", ""),
            prediction_sha256=lookup.get(source, ""),
            manifest_path=entry.get("path", ""),
            video_path="",
            video_sha256="",
            bytes=0,
            width=0,
            height=0,
            fps=np.nan,
            frame_count=0,
        )
        if path:
            cap = cv2.VideoCapture(str(path))
            try:
                rec.update(
                    video_path=str(path.relative_to(ROOT)),
                    video_sha256=file_sha256(path),
                    bytes=path.stat().st_size,
                    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    fps=cap.get(cv2.CAP_PROP_FPS),
                    frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                )
            finally:
                cap.release()
        return rec

    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = pd.DataFrame(list(pool.map(inspect, sorted(ann.source_id.unique()))))
    sources["matches_focal_manifest"] = sources.manifest_sha256.ne(
        ""
    ) & sources.video_sha256.eq(sources.manifest_sha256)
    sources["matches_prediction_encoding"] = sources.prediction_sha256.ne(
        ""
    ) & sources.video_sha256.eq(sources.prediction_sha256)
    sources.to_csv(output / "media_sources.csv", index=False)
    seq = ann.merge(sources, on="source_id", validate="many_to_one")
    seq["historical_pose_windows"] = (
        seq.sequence_id.map(history.sequence_id.value_counts()).fillna(0).astype(int)
    )
    seq["historical_clip_status"] = seq.sequence_id.map(
        lambda s: old_seq.get(s, {}).get("status", "outside_focal_manifest")
    )
    seq["quarantined"] = seq.sequence_id.isin(manifest["ml_exclusion_sequence_ids"])
    seq["range_inside_reported_frames"] = seq.first_frame.ge(1) & seq.last_frame.le(
        seq.frame_count
    )
    eligible = seq[
        seq.matches_prediction_encoding
        & seq.range_inside_reported_frames
        & ~seq.quarantined
        & seq.historical_pose_windows.gt(0)
    ].copy()
    # Fix the reduced sequence sample before any new pose fit or test scores.
    eligible["seconds"] = eligible.n_frames / eligible.fps
    sample = eligible.sort_values(
        ["source_id", "seconds", "sequence_id"]
    ).drop_duplicates("source_id")
    sample["priority"] = np.select(
        [sample.label.eq("normal"), sample.label.isin(FOCAL)], [0, 1], default=2
    )
    sample = sample.sort_values(["priority", "source_id"])
    sample.to_csv(plan_directory / "extraction_plan.csv", index=False)
    seq["sample_selected"] = seq.sequence_id.isin(sample.sequence_id)
    seq["csv_path"] = seq.csv_path.map(lambda x: str(Path(x).relative_to(ROOT)))
    seq = seq.drop(columns=["exclusion_reason", "media_status", "pose_status"])
    seq.to_csv(output / "sequences.csv", index=False)
    cols = [
        "sequence_id",
        "source_id",
        "label",
        "n_frames",
        "historical_pose_windows",
        "sample_selected",
    ]
    seq[cols].query("sample_selected").to_csv(
        output / "reconstruction_sample.csv", index=False
    )
    rows = []
    for label, g in seq.groupby("label"):
        rows.append(
            dict(
                folder=label,
                sources=g.source_id.nunique(),
                sequences=len(g),
                annotation_rows=int(g.n_frames.sum()),
                media_sources=g[g.video_path.ne("")].source_id.nunique(),
                complete_ranges=int(g.range_inside_reported_frames.sum()),
                quarantined=int(g.quarantined.sum()),
                historical_eligible_sources=g[
                    g.historical_pose_windows.gt(0)
                ].source_id.nunique(),
                historical_eligible_sequences=int(
                    g.historical_pose_windows.gt(0).sum()
                ),
                sample_sources=g[g.sample_selected].source_id.nunique(),
            )
        )
    pd.DataFrame(rows).to_csv(output / "folders.csv", index=False)
    print(
        "Inventory time",
        monotonic() - started,
        "seconds. Sources",
        len(sources),
        "sample",
        len(sample),
        "frames",
        sample.n_frames.sum(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "historical", type=Path, help="Verified iteration02 export d66e1b126c9d9a9adf1b"
    )
    p.add_argument(
        "--output",
        type=Path,
        default=CACHE / "reinventory",
        help="Directory for a current snapshot. The published as-found inventory is preserved.",
    )
    args = p.parse_args()
    make_inventory(args.historical, args.output, args.output)

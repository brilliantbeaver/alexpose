"""Append newly retrieved videos and the recovered, manifest-identical normal encoding."""

import json
from pathlib import Path
import cv2
import pandas as pd
from aaai_gait.draft04_cohort import ROOT, OUT, CACHE, resolve_source
from aaai_gait.data import file_sha256
from draft04_cohort_full import interval


def main():
    recovered = pd.read_csv(OUT / "retrieval_attempts.csv", keep_default_na=False)
    ids = set(recovered[recovered.status.eq("retrieved")].source_id) | {"EHx08gSNfxQ"}
    manifest = {
        r["video_id"]: r
        for r in json.loads((ROOT / "data/videos-gavd/manifest.json").read_text())[
            "sources"
        ]
    }
    rows = pd.read_csv(OUT / "sequences.csv", keep_default_na=False)
    rows = rows[rows.source_id.isin(ids)].copy()
    for source in ids:
        path = resolve_source(source, manifest.get(source))
        if path is None:
            raise IOError(f"Cannot decode recovered {source}")
        cap = cv2.VideoCapture(str(path))
        values = [
            str(path.relative_to(ROOT)),
            file_sha256(path),
            path.stat().st_size,
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            cap.get(cv2.CAP_PROP_FPS),
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        ]
        cap.release()
        keys = [
            "video_path",
            "video_sha256",
            "bytes",
            "width",
            "height",
            "fps",
            "frame_count",
        ]
        for key, value in zip(keys, values):
            rows.loc[rows.source_id.eq(source), key] = value
    rows["range_inside_reported_frames"] = rows.first_frame.ge(1) & rows.last_frame.le(
        rows.frame_count
    )
    rows["matches_focal_manifest"] = rows.manifest_sha256.ne("") & rows.video_sha256.eq(
        rows.manifest_sha256
    )
    rows[["decoded_start_seconds", "decoded_end_seconds", "pre_pose_status"]] = list(
        map(interval, rows.to_dict("records"))
    )
    rows.to_csv(OUT / "full_retrieved_schedule.csv", index=False)
    plan = (
        rows[rows.pre_pose_status.eq("candidate")]
        .sort_values(["binary_label", "source_id", "first_frame"])
        .copy()
    )
    plan.csv_path = plan.csv_path.map(lambda s: str(ROOT / s))
    plan.to_csv(CACHE / "full_retrieved.csv", index=False)
    print(plan.groupby("label").n_frames.agg(["count", "sum"]))


if __name__ == "__main__":
    main()

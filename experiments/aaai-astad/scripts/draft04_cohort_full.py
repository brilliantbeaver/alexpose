"""Freeze the complete sequence schedule from accessible encodings before pose fitting."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse

import cv2
import pandas as pd

from aaai_gait.draft04_cohort import ROOT, OUT, CACHE, FOCAL


def interval(row):
    if row["quarantined"]:
        return (None, None, "quarantined_reference")
    if not row["video_path"]:
        return (None, None, "no_decodable_source")
    if float(row["fps"]) < 15:
        return (None, None, "native_fps_below_15")
    cap = cv2.VideoCapture(str(ROOT / row["video_path"]))
    try:
        values = []
        # Decode both inclusive bounds. Coverage can differ from the container's advertised frame count.
        for one_based in (row["first_frame"], row["last_frame"]):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(one_based) - 1)
            ok, _ = cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != int(one_based):
                return (None, None, "range_not_decoded")
            values.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        if values[1] - values[0] + 1e-7 < 31 / 15:
            return (*values, "too_short_on_decoded_clock")
        return (*values, "candidate")
    finally:
        cap.release()


def plan():
    seq = pd.read_csv(OUT / "sequences.csv", keep_default_na=False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        vals = list(pool.map(interval, seq.to_dict("records")))
    seq[["decoded_start_seconds", "decoded_end_seconds", "pre_pose_status"]] = vals
    seq.to_csv(OUT / "full_schedule.csv", index=False)
    candidates = seq[seq.pre_pose_status.eq("candidate")].copy()
    candidates["csv_path"] = candidates.csv_path.map(lambda s: str(ROOT / s))
    candidates["priority"] = candidates.label.map(
        lambda s: 0 if s == "normal" else 1 if s in FOCAL else 2
    )
    candidates = candidates.sort_values(
        ["priority", "source_id", "first_frame", "sequence_id"]
    )
    candidates.to_csv(CACHE / "full_plan.csv", index=False)
    partial = candidates[
        ~candidates.sequence_id.isin(
            pd.read_csv(CACHE / "extraction_plan.csv").sequence_id
        )
    ]
    partial.to_csv(CACHE / "full_remaining.csv", index=False)
    print(
        candidates.groupby("priority").agg(
            sequences=("sequence_id", "size"), frames=("n_frames", "sum")
        ),
        flush=True,
    )


if __name__ == "__main__":
    plan()

"""Re-extract source-keyed BlazePose observations and save decoded clocks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import pandas as pd

from aaai_gait.data import file_sha256, load_pose
from aaai_gait.draft04_cohort import CACHE, EXP, ROOT
from draft04_cohort_frozen_extract import run_one as extract_observations
from draft04_cohort_previews import move_verified


@lru_cache(maxsize=None)
def checksum(path, size, modified_ns):
    """Reuse an input digest for this process while the underlying file is unchanged."""
    return file_sha256(path)


def current_sha(path):
    stat = path.stat()
    return checksum(path, stat.st_size, stat.st_mtime_ns)


def source_matches(row):
    for path, expected in (
        (ROOT / row["csv_path"], row["csv_sha256"]),
        (ROOT / row["video_path"], row["video_sha256"]),
    ):
        if current_sha(path) != expected:
            raise ValueError(
                f"Source changed after the schedule was frozen: {row['sequence_id']}"
            )


def complete(row):
    marker = CACHE / "records" / (row["sequence_id"] + ".json")
    if not marker.exists():
        return False
    source_matches(row)
    rec = json.loads(marker.read_text())
    for name in (
        "source_id",
        "sequence_id",
        "csv_sha256",
        "video_sha256",
        "video_path",
    ):
        if str(row[name]) != str(rec[name]):
            raise ValueError(f"Frozen input differs for {row['sequence_id']}: {name}")
    for name in ("pose", "clock"):
        path = EXP / rec[name + "_path"]
        if not path.is_file() or current_sha(path) != rec[name + "_sha256"]:
            raise ValueError(
                f"Saved {name} differs from the completion record for {row['sequence_id']}"
            )
    meta = json.loads(str(load_pose(EXP / rec["pose_path"])["provenance"]))
    model = ROOT / "data/models/pose_landmarker_full.task"
    if (
        meta["model_sha256"] != current_sha(model)
        or meta["video_sha256"] != row["video_sha256"]
    ):
        raise ValueError(
            f"Saved pose was fitted with different input: {row['sequence_id']}"
        )
    return True


def run_one(row):
    """Validate the planned bytes, invoke the actual study producer, and retain its preview."""
    source_matches(row)
    result = extract_observations(row)
    sequence = row["sequence_id"]
    source = CACHE / "strips" / (sequence + ".jpg")
    target = (
        ROOT
        / "data/videos-gavd"
        / row["source_id"]
        / "previews"
        / f"draft04_{sequence}_skeleton.jpg"
    )
    move_verified(source, target)
    if not complete(row):
        raise RuntimeError(
            f"Extraction did not produce a verifiable record for {sequence}"
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    df = pd.read_csv(args.csv, keep_default_na=False)
    if df.sequence_id.duplicated().any():
        raise ValueError("Each sequence must occur once in an extraction queue.")
    pending = [r for r in df.to_dict("records") if not complete(r)]
    print(
        f"Verified {len(df) - len(pending)} completed intervals. Extracting {len(pending)} fresh intervals.",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(run_one, pending, chunksize=1)):
            print(
                index + 1,
                len(pending),
                row["source_id"],
                row["sequence_id"],
                row["raw_detected_frames"],
                flush=True,
            )

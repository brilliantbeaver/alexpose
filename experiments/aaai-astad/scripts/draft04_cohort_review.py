"""Prepare numbered visual sheets; integrate independent availability, manual and pose checks."""

import argparse
import ast
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from aaai_gait.draft04_cohort import ROOT, EXP, CACHE, OUT, FOCAL
from aaai_gait.data import JOINTS, load_pose


def make_strip(item):
    ann = pd.read_csv(item.csv_path).sort_values("frame_num")
    cap = cv2.VideoCapture(str(ROOT / item.video_path))
    tiles = []
    try:
        for i in np.linspace(0, len(ann) - 1, 5).round().astype(int):
            r = ann.iloc[i]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame_num) - 1)
            ok, frame = cap.read()
            if not ok:
                tiles.append(Image.new("RGB", (128, 80)))
                continue
            h, w = frame.shape[:2]
            b, info = ast.literal_eval(r.bbox), ast.literal_eval(r.vid_info)
            box = (
                int(b["left"] * w / info["width"]),
                int(b["top"] * h / info["height"]),
                int((b["width"] + b["left"]) * w / info["width"]),
                int((b["height"] + b["top"]) * h / info["height"]),
            )
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ImageDraw.Draw(img).rectangle(box, outline="yellow", width=max(2, w // 220))
            img.thumbnail((128, 80))
            tile = Image.new("RGB", (128, 80))
            tile.paste(img, ((128 - img.width) // 2, (80 - img.height) // 2))
            tiles.append(tile)
    finally:
        cap.release()
    strip = Image.new("RGB", (640, 80))
    for i, tile in enumerate(tiles):
        strip.paste(tile, (128 * i, 0))
    return strip


def sheets():
    path = CACHE / "extraction_plan.csv"
    if not path.exists():
        path = CACHE / "replay_short.csv"
    df = pd.read_csv(path, keep_default_na=False)
    df["review_id"] = np.arange(1, len(df) + 1)
    df[["review_id", "source_id", "sequence_id", "label", "camera_views"]].to_csv(
        OUT / "review_key.csv", index=False
    )
    folder = ROOT / "data/videos-gavd/previews/draft04/review"
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k in range(0, len(df), 14):
            sub = df.iloc[k : k + 14]
            page = Image.new("RGB", (2 * 642, 7 * 96), color="white")
            for n, (r, strip) in enumerate(
                zip(
                    sub.itertuples(),
                    pool.map(make_strip, sub.itertuples()),
                    strict=True,
                )
            ):
                x = (n // 7) * 642
                y = (n % 7) * 96
                ImageDraw.Draw(page).text(
                    (x + 2, y),
                    f"{r.review_id:03}  {r.source_id}  {r.camera_views}",
                    fill="black",
                )
                page.paste(strip, (x, y + 15))
            page.save(folder / f"{k+1:03}.jpg", quality=94)


def join(stage):
    key = pd.read_csv(OUT / "review_key.csv", keep_default_na=False)
    notes = pd.read_csv(OUT / "alignment_review.csv", keep_default_na=False)
    rows = pd.DataFrame(
        [json.loads(p.read_text()) for p in (CACHE / "records").glob("*.json")]
    )
    review = key.merge(notes, on="review_id", validate="one_to_one", how="left")
    if stage == "normal":
        review = review.query("label == 'normal'").copy()
    if stage == "focal":
        review = review[review.label.isin(FOCAL)].copy()
    ready = review.merge(
        rows,
        on=["sequence_id", "source_id", "label", "camera_views"],
        how="left",
        validate="one_to_one",
    )
    if ready["alignment"].isna().any() or ready.pose_path.isna().any():
        raise RuntimeError(
            f"Incomplete decision coverage for {stage}: poses {ready.pose_path.notna().sum()}, decisions {ready.alignment.notna().sum()}, required {len(ready)}"
        )
    ready["included"] = (
        ready.alignment.eq("aligned")
        & ready.monotonic_complete_clock
        & ready.raw_detected_frames.gt(0)
    )

    # Count detections before image-bound / visibility treatment. Preserve raw values.
    def quality(row):
        p = load_pose(EXP / row.pose_path)
        xy = p["raw_xy"][:, JOINTS]
        cf = p["confidence"][:, JOINTS]
        confident = (cf >= 0.5) & np.isfinite(xy).all(-1)
        outside = (
            (xy[..., 0] < 0)
            | (xy[..., 0] >= row.width)
            | (xy[..., 1] < 0)
            | (xy[..., 1] >= row.height)
        )
        return int(confident.sum()), int((confident & outside).sum())

    ready[["confident_joint_frames", "outside_confident_joint_frames"]] = [
        quality(r) for r in ready.itertuples()
    ]
    prefix = {"normal": "normal_", "focal": "focal_", "all": ""}[stage]
    ready.to_csv(OUT / f"{prefix}review_decisions.csv", index=False)
    ready[ready.included].to_csv(OUT / f"accepted_{prefix}sequences.csv", index=False)
    print(stage, "reviewed", len(ready), "accepted", ready.included.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["sheets", "normal", "focal", "all"])
    a = p.parse_args()
    if a.action == "sheets":
        sheets()
    else:
        join(a.action)

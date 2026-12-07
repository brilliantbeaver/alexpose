"""Render and apply the full sequence review separately from the reduced panel."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image, ImageDraw
from aaai_gait.draft04_cohort import ROOT, EXP, CACHE, OUT, FOCAL
from draft04_cohort_review import make_strip


def extra_plan():
    primary = CACHE / "full_remaining.csv"
    if not primary.exists():
        primary = CACHE / "replay_additional.csv"
    plan = pd.read_csv(primary, keep_default_na=False)
    recovered = CACHE / "full_retrieved.csv"
    if not recovered.exists():
        recovered = CACHE / "replay_recovered.csv"
    if recovered.is_file():
        plan = pd.concat(
            [plan, pd.read_csv(recovered, keep_default_na=False)], ignore_index=True
        )
    plan["review_id"] = range(1001, 1001 + len(plan))
    return plan


def render():
    plan = extra_plan()
    plan[["review_id", "source_id", "sequence_id", "label", "camera_views"]].to_csv(
        OUT / "full_additional_review_key.csv", index=False
    )
    directory = ROOT / "data/videos-gavd/previews/draft04/full_review"
    directory.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(0, len(plan), 20):
            sub = plan.iloc[start : start + 20]
            output = (
                directory
                / f"{int(sub.iloc[0].review_id)}-{int(sub.iloc[-1].review_id)}.jpg"
            )
            if output.exists():
                continue
            page = Image.new("RGB", (1284, 960), "white")
            for index, (r, strip) in enumerate(
                zip(
                    sub.itertuples(),
                    pool.map(make_strip, sub.itertuples()),
                    strict=True,
                )
            ):
                x = 642 * (index // 10)
                y = 96 * (index % 10)
                ImageDraw.Draw(page).text(
                    (x, y),
                    f"{r.review_id}  {r.source_id}  {r.label}  {r.camera_views}",
                    fill="black",
                )
                page.paste(strip, (x, y + 15))
            page.save(output, quality=91)


def decisions(stage):
    reduced = pd.read_csv(OUT / "review_key.csv", keep_default_na=False).merge(
        pd.read_csv(OUT / "alignment_review.csv", keep_default_na=False),
        on="review_id",
        validate="one_to_one",
    )
    full = pd.read_csv(OUT / "full_additional_review_key.csv", keep_default_na=False)
    review = pd.read_csv(OUT / "full_additional_alignment.csv", keep_default_na=False)
    full = full[
        ["review_id", "source_id", "sequence_id", "label", "camera_views"]
    ].merge(review, on="review_id", how="left", validate="one_to_one")
    full = pd.concat([reduced, full], ignore_index=True)
    schedule = pd.read_csv(OUT / "full_schedule.csv", keep_default_na=False)
    if (OUT / "full_retrieved_schedule.csv").is_file():
        update = pd.read_csv(OUT / "full_retrieved_schedule.csv", keep_default_na=False)
        schedule = pd.concat(
            [schedule[~schedule.sequence_id.isin(update.sequence_id)], update]
        )
    candidates = schedule[schedule.pre_pose_status.eq("candidate")].sequence_id
    full = full[full.sequence_id.isin(candidates)].copy()
    if stage == "normal":
        full = full[full.label.eq("normal")]
    if stage == "focal":
        full = full[full.label.isin(FOCAL)]
    if full.alignment.isna().any():
        raise RuntimeError(
            f"{full.alignment.isna().sum()} intervals lack visual decisions"
        )
    rows = pd.DataFrame(
        [json.loads(p.read_text()) for p in (CACHE / "records").glob("*.json")]
    )
    rows = full.merge(
        rows,
        on=["sequence_id", "source_id", "label", "camera_views"],
        how="left",
        validate="one_to_one",
    )
    if rows.pose_path.isna().any():
        raise RuntimeError(f"{rows.pose_path.isna().sum()} intervals lack fresh poses")
    rows["included"] = (
        rows.alignment.eq("aligned")
        & rows.monotonic_complete_clock
        & rows.raw_detected_frames.gt(0)
    )
    stem = {"normal": "normal_", "focal": "focal_", "all": ""}[stage]
    rows.to_csv(OUT / f"full_{stem}review_decisions.csv", index=False)
    rows[rows.included].to_csv(OUT / f"full_accepted_{stem}sequences.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sheets", "normal", "focal", "all"])
    stage = parser.parse_args().stage
    if stage == "sheets":
        render()
    else:
        decisions(stage)

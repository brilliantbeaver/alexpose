"""Retry missing originals only after testing flat, keyed and recorded manifest locations."""

import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import cv2
from aaai_gait.draft04_cohort import ROOT, OUT, CACHE, resolve_source
from aaai_gait.data import file_sha256
from ambient.utils.youtube_cache import download_youtube_urls


def run(video_only=False):
    output = (
        CACHE / "retry_receipts" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        r["video_id"]: r
        for r in json.loads((ROOT / "data/videos-gavd/manifest.json").read_text())[
            "sources"
        ]
    }
    results = []
    priors = pd.read_csv(OUT / "media_sources.csv", keep_default_na=False)
    pending = priors[priors.video_path.eq("")]
    if video_only:
        pending = pending[pending.source_id.isin(["EHx08gSNfxQ", "kfy7eAnlFHI"])]
    for row in pending.itertuples():
        source = row.source_id
        if resolve_source(source, manifest.get(source)):
            continue
        directory = ROOT / "data/videos-gavd" / source
        # If a prior file is a subtitle-only container, preserve it under its original path.
        # Staging avoids the downloader's presence-only skip check and prevents overwrites.
        staging = directory / (
            ".draft04-video-only" if video_only else ".draft04-acquisition"
        )
        url = f"https://www.youtube.com/watch?v={source}"
        result = download_youtube_urls(
            [url],
            output_dir=staging,
            max_concurrent_fragments=1,
            max_retries=1,
            format_selector=(
                "bestvideo[vcodec!=none][height<=720][fps<=30]/bestvideo[vcodec!=none][height<=720]/bestvideo"
                if video_only
                else "best[ext=mp4][height<=720]/best[height<=720]"
            ),
        )
        accepted = None
        for p in staging.glob(f"{source}.*"):
            if p.suffix not in (".mp4", ".webm", ".mkv", ".mov"):
                continue
            cap = cv2.VideoCapture(str(p))
            ok, _ = cap.read()
            cap.release()
            if ok:
                (directory / "previews").mkdir(exist_ok=True)
                target = directory / p.name
                if target.exists():
                    evidence = directory / ".invalid" / file_sha256(target)
                    evidence.mkdir(parents=True, exist_ok=True)
                    target.rename(evidence / target.name)
                p.rename(target)
                accepted = target
                break
        detail = result["details"].get(url, {})
        results.append(
            dict(
                source_id=source,
                status="retrieved" if accepted else "unavailable",
                error=detail.get("error", "")
                or (
                    ""
                    if accepted
                    else "No downloaded stream passed first-frame decode."
                ),
                path=str(accepted.relative_to(ROOT)) if accepted else "",
            )
        )
        pd.DataFrame(results).to_csv(
            output
            / ("video_only_attempts.csv" if video_only else "retrieval_attempts.csv"),
            index=False,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--video-only", action="store_true")
    run(parser.parse_args().video_only)

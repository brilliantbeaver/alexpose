"""Store source previews with the original media. Keep only file identities in the evidence."""

import argparse
import json
from pathlib import Path
import pandas as pd
from aaai_gait.data import file_sha256
from aaai_gait.draft04_cohort import ROOT, OUT, CACHE


def move_verified(source, target):
    if not source.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if file_sha256(source) != file_sha256(target):
            raise ValueError(
                f"Generated preview has different bytes from the existing preview: {target}"
            )
        # Both are generated review products with the same measured bytes.
        source.unlink()
    else:
        source.rename(target)


def sheet_identities():
    rows = []
    for stage, registry, size in [
        ("review", "review_key.csv", 14),
        ("full_review", "full_additional_review_key.csv", 20),
    ]:
        key = pd.read_csv(OUT / registry).sort_values("review_id")
        for offset in range(0, len(key), size):
            part = key.iloc[offset : offset + size]
            first, last = int(part.iloc[0].review_id), int(part.iloc[-1].review_id)
            filename = f"{first:03}.jpg" if stage == "review" else f"{first}-{last}.jpg"
            path = ROOT / "data/videos-gavd/previews/draft04" / stage / filename
            rows.append(
                dict(
                    registry=registry,
                    first_review_id=first,
                    last_review_id=last,
                    number_of_intervals=len(part),
                    frames_per_interval=5,
                    path=str(path.relative_to(ROOT)),
                    sha256=file_sha256(path),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "review_sheet_identities.csv", index=False)


def place(final=False):
    rows = []
    for rec in sorted((CACHE / "records").glob("*.json")):
        r = json.loads(rec.read_text())
        seq, upload = r["sequence_id"], r["source_id"]
        target = (
            ROOT
            / "data/videos-gavd"
            / upload
            / "previews"
            / f"draft04_{seq}_skeleton.jpg"
        )
        source = CACHE / "strips" / (seq + ".jpg")
        move_verified(source, target)
        if target.is_file():
            rows.append(
                dict(
                    source_id=upload,
                    sequence_id=seq,
                    path=str(target.relative_to(ROOT)),
                    sha256=file_sha256(target),
                )
            )
    for name in ["review", "full_review"]:
        folder = CACHE / name
        for path in folder.glob("*.jpg"):
            target = (
                ROOT / "data/videos-gavd" / "previews" / "draft04" / name / path.name
            )
            move_verified(path, target)
    if final:
        sheet_identities()
        pd.DataFrame(rows).to_csv(OUT / "preview_identities.csv", index=False)
    print(f"{len(rows)} source-keyed preview strips were verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    place(parser.parse_args().final)

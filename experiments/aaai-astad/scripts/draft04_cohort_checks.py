"""Byte identities, interval overlap and five-point thumbnail screening for duplicate footage."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import pandas as pd
from aaai_gait.data import file_sha256
from aaai_gait.draft04_cohort import OUT, ROOT, CACHE
from aaai_gait.iteration_data import audit_media


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    seq = pd.read_csv(OUT / "sequences.csv", keep_default_na=False)
    src = pd.read_csv(OUT / "media_sources.csv", keep_default_na=False)
    rows = []
    for row in src.itertuples(index=False):
        folder = ROOT / "data/videos-gavd"
        paths = [ROOT / row.manifest_path] if row.manifest_path else []
        for directory in (folder / row.source_id, folder):
            paths += [
                directory / (row.source_id + s)
                for s in (".mp4", ".mkv", ".mov", ".webm")
            ]
        for p in sorted({p for p in paths if p.is_file()}):
            digest = file_sha256(p)
            rows.append(
                dict(
                    source_id=row.source_id,
                    relative_path=str(p.relative_to(ROOT)),
                    bytes=p.stat().st_size,
                    sha256=digest,
                    manifest_sha256=row.manifest_sha256,
                    matches_focal_manifest=bool(
                        row.manifest_sha256 and digest == row.manifest_sha256
                    ),
                )
            )
    pd.DataFrame(rows).to_csv(output / "candidate_files.csv", index=False)
    overlaps = []
    for src_id, grp in seq.groupby("source_id"):
        prev = []
        for r in grp.sort_values(["first_frame", "last_frame"]).itertuples(index=False):
            prev = [q for q in prev if q.last_frame >= r.first_frame]
            for q in prev:
                overlaps.append(
                    dict(
                        source_id=src_id,
                        sequence_a=q.sequence_id,
                        sequence_b=r.sequence_id,
                        start=max(q.first_frame, r.first_frame),
                        end=min(q.last_frame, r.last_frame),
                    )
                )
            prev.append(r)
    pd.DataFrame(
        overlaps, columns=["source_id", "sequence_a", "sequence_b", "start", "end"]
    ).to_csv(output / "shared_frame_ranges.csv", index=False)
    audit, near = audit_media(ROOT, seq, workers=3)
    audit["video_path"] = audit.video_path.map(
        lambda s: str(Path(s).relative_to(ROOT)) if s else ""
    )
    audit.to_csv(output / "thumbnail_fingerprints.csv", index=False)
    near.to_csv(output / "thumbnail_candidates.csv", index=False)
    print(
        "within-source overlaps",
        len(overlaps),
        "cross-upload candidate pairs",
        len(near),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE / "reinventory")
    main(parser.parse_args().output)

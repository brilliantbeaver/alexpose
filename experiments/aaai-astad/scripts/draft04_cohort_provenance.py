"""Reconcile the as-found cache, later recovery, and historical development exposure."""

import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.draft04_cohort import (
    ROOT,
    EXP,
    OUT,
    CACHE,
    EXAMPLE,
    resolve_source,
    real_example,
)
from draft04_cohort_inventory import REG_SHA


def check_alternative_encodings(search_root, install=False):
    records = json.loads((ROOT / "data/videos-gavd/manifest.json").read_text())[
        "sources"
    ]
    reference = {r["video_id"]: r for r in records}
    rows = []
    for path in sorted(search_root.rglob("*.mp4")):
        source = path.stem
        if source not in reference:
            continue
        expected = reference[source].get("sha256")
        digest = file_sha256(path)
        rows.append(
            {
                "source_id": source,
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": digest,
                "manifest_sha256": expected,
                "matches_manifest": bool(expected and expected == digest),
            }
        )
        if not install or digest != expected:
            continue
        # Only recover the identified subtitle-only original. Leave other encodings in place.
        if source != "EHx08gSNfxQ":
            continue
        folder = ROOT / "data/videos-gavd" / source
        target = folder / f"{source}.mp4"
        (folder / "previews").mkdir(parents=True, exist_ok=True)
        if target.exists() and file_sha256(target) == digest:
            continue
        cap = cv2.VideoCapture(str(target))
        ok, _ = cap.read()
        cap.release()
        if ok:
            raise ValueError(
                f"A different decodable encoding already occupies {target.name}"
            )
        if target.exists():
            quarantine = folder / ".invalid" / file_sha256(target)
            quarantine.mkdir(parents=True, exist_ok=True)
            target.rename(quarantine / target.name)
        os.link(path, target)
        assert file_sha256(target) == digest
    observed = pd.DataFrame(rows)
    previous = pd.read_csv(OUT / "alternate_originals.csv", keep_default_na=False)
    columns = ["source_id", "path", "sha256", "bytes", "matches_manifest"]
    pd.testing.assert_frame_equal(
        observed[columns].sort_values("path").reset_index(drop=True),
        previous[columns].sort_values("path").reset_index(drop=True),
        check_dtype=False,
    )
    print(
        f"{len(rows)} alternative files, {observed.matches_manifest.sum()} matching the focal manifest."
    )


def manifest_reconciliation():
    after_network = pd.read_csv(OUT / "candidate_files.csv", keep_default_na=False)
    network = pd.read_csv(OUT / "retrieval_attempts.csv", keep_default_na=False)
    new_paths = set(network.loc[network.status.eq("retrieved"), "path"])
    before = after_network[~after_network.relative_path.isin(new_paths)]
    inventory = pd.read_csv(OUT / "media_sources.csv", keep_default_na=False)
    entries = {
        r["video_id"]: r
        for r in json.loads((ROOT / "data/videos-gavd/manifest.json").read_text())[
            "sources"
        ]
    }
    output = []
    for r in inventory.itertuples(index=False):
        source = r.source_id
        found = before[before.source_id.eq(source)]
        entry = entries.get(source, {})
        path = resolve_source(source, entry)
        digest = file_sha256(path) if path else ""
        as_found = "|".join(sorted(set(found.sha256)))
        output.append(
            dict(
                source_id=source,
                manifest_status=r.manifest_status,
                fingerprint_expected_by_focal_manifest=r.manifest_sha256,
                as_found_candidate_files=len(found),
                post_network_files_before_local_recovery=int(
                    after_network.source_id.eq(source).sum()
                ),
                new_network_original=source
                in set(network.loc[network.status.eq("retrieved"), "source_id"]),
                as_found_candidate_sha256=as_found,
                as_found_decodable=bool(r.video_path),
                as_found_manifest_match=bool(found.matches_focal_manifest.any()),
                current_decodable=bool(path),
                current_original=str(path.relative_to(ROOT)) if path else "",
                current_sha256=digest,
                current_bytes=path.stat().st_size if path else 0,
                current_manifest_match=bool(digest and digest == r.manifest_sha256),
                current_prediction_match=bool(digest and digest == r.prediction_sha256),
            )
        )
    table = pd.DataFrame(output)
    table.to_csv(OUT / "encoding_reconciliation.csv", index=False)
    focus = table[table.manifest_status.eq("available")]
    assert (
        len(focus),
        focus.as_found_candidate_files.gt(0).sum(),
        focus.as_found_manifest_match.sum(),
    ) == (100, 100, 0)
    print(
        focus[
            [
                "as_found_decodable",
                "as_found_manifest_match",
                "current_decodable",
                "current_manifest_match",
            ]
        ].sum()
    )


def exposure(archive):
    registry = archive / "source_registry.csv"
    if file_sha256(registry) != REG_SHA:
        raise ValueError(
            "The supplied exposure registry differs from the archived study."
        )
    historical = pd.read_csv(registry, keep_default_na=False)
    cat = pd.read_csv(OUT / "sequences.csv", keep_default_na=False)
    sources = (
        cat.groupby("source_id")
        .label.agg(lambda s: "|".join(sorted(set(s))))
        .rename("folders")
    )
    result = sources.to_frame().join(
        historical.set_index("source_id")[["prior_use", "binary_label"]], how="left"
    )
    result["present_in_304_upload_prediction_registry"] = result.binary_label.notna()
    result["prior_use"] = result.prior_use.fillna("outside_304_upload_registry")
    result["in_28_development_normals"] = result.binary_label.eq(0)
    result.drop(columns="binary_label").to_csv(OUT / "development_exposure.csv")


def example():
    import numpy as np

    rec = json.loads((CACHE / "records" / (EXAMPLE + ".json")).read_text())
    existing = pd.read_csv(OUT / "example_trace.csv", keep_default_na=False)
    fields = existing.columns
    pd.DataFrame([rec])[fields].to_csv(OUT / "example_trace.csv", index=False)
    pixels, normalized, times = real_example()
    np.savez_compressed(
        CACHE / "example.npz",
        raw_window=pixels,
        normalized_window=normalized,
        time_seconds=times,
        source_id=rec["source_id"],
        sequence_id=rec["sequence_id"],
    )


def replay_example():
    """Decode and estimate every example frame in a fresh temporary pose directory."""
    import platform
    import tempfile
    import time
    import numpy as np
    from aaai_gait.data import extract_sequence, load_pose
    from aaai_gait.draft04_cohort import scan_interval

    started = time.perf_counter()
    row = (
        pd.read_csv(OUT / "sequences.csv", keep_default_na=False)
        .set_index("sequence_id", drop=False)
        .loc[EXAMPLE]
        .to_dict()
    )
    row["csv_path"] = str(ROOT / row["csv_path"])
    video = ROOT / row["video_path"]
    model = ROOT / "data/models/pose_landmarker_full.task"
    source = pd.read_csv(OUT / "example_trace.csv").iloc[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = extract_sequence(row, video, tmp, frame_number_base=1, model_path=model)
        fresh = load_pose(path)
        new_sha = file_sha256(path)
    existing = load_pose(EXP / source.pose_path)
    fields = ["raw_xy", "confidence", "frame_numbers", "decoded", "fps"]
    matches = {
        key: bool(np.array_equal(fresh[key], existing[key], equal_nan=True))
        for key in fields
    }
    frames, clock, _ = scan_interval(video, row["csv_path"], want_images=False)
    matches["original_decoded_seconds"] = bool(
        np.array_equal(clock, np.load(EXP / source.clock_path), equal_nan=True)
    )
    assert all(matches.values()), matches
    result = dict(
        producer="draft04_cohort_provenance.py replay-example",
        python=platform.python_version(),
        source_id=row["source_id"],
        sequence_id=EXAMPLE,
        media_sha256=file_sha256(video),
        csv_sha256=file_sha256(row["csv_path"]),
        model_sha256=file_sha256(model),
        initial_pose_sha256=source.pose_sha256,
        fresh_pose_sha256=new_sha,
        frame_count=len(frames),
        decoded=int(fresh["decoded"].sum()),
        raw_detected=int(np.isfinite(fresh["raw_xy"]).all(-1).any(-1).sum()),
        elapsed_seconds=round(time.perf_counter() - started, 3),
        identical_arrays=matches,
    )
    (OUT / "worked_example_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))


def verify_inventory():
    """Check the recovered snapshot against the initial frozen annotation identities."""
    import re

    rerun = CACHE / "reinventory"
    current = pd.read_csv(rerun / "sequences.csv", keep_default_na=False)
    sources = pd.read_csv(rerun / "media_sources.csv", keep_default_na=False)
    initial = pd.read_csv(OUT / "sequences.csv", keep_default_na=False)
    key = ["source_id", "sequence_id", "csv_sha256"]
    pd.testing.assert_frame_equal(
        initial[key].sort_values(key).reset_index(drop=True),
        current[key].sort_values(key).reset_index(drop=True),
    )
    chosen = set(pd.read_csv(OUT / "reconstruction_sample.csv").sequence_id)
    assert set(current.loc[current.sample_selected, "sequence_id"]) == chosen
    elapsed = float(
        re.search(
            r"Inventory time ([0-9.]+) seconds", (CACHE / "reinventory.log").read_text()
        ).group(1)
    )
    receipt = dict(
        method="Reopened each per-condition CSV through build_study_manifest, rehashed current media and verified source and sequence identities against the as-found table.",
        folders=current.label.nunique(),
        uploads=len(sources),
        sequences=len(current),
        annotation_rows=int(current.n_frames.sum()),
        current_decodable_uploads=int(sources.video_path.ne("").sum()),
        current_focal_manifest_matches=int(sources.matches_focal_manifest.sum()),
        current_historical_prediction_matches=int(
            sources.matches_prediction_encoding.sum()
        ),
        source_sequence_csv_sha256_sets_identical=True,
        as_found_short_panel_sha256=file_sha256(OUT / "reconstruction_sample.csv"),
        post_search_snapshot_path=str(rerun.relative_to(EXP)) + "/",
        post_search_source_table_sha256=file_sha256(rerun / "media_sources.csv"),
        post_search_sequence_table_sha256=file_sha256(rerun / "sequences.csv"),
        elapsed_seconds=round(elapsed, 3),
    )
    (OUT / "inventory_replay.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        receipt["uploads"], receipt["sequences"], receipt["current_decodable_uploads"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "alternatives",
            "encodings",
            "exposure",
            "example",
            "replay-example",
            "verify-inventory",
        ],
    )
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument(
        "--install-matching",
        action="store_true",
        help="Link the verified EHx video into its source directory.",
    )
    args = parser.parse_args()
    if args.action == "alternatives":
        check_alternative_encodings(args.directory.resolve(), args.install_matching)
    elif args.action == "encodings":
        manifest_reconciliation()
    elif args.action == "exposure":
        exposure(args.directory)
    elif args.action == "example":
        example()
    elif args.action == "verify-inventory":
        verify_inventory()
    else:
        replay_example()

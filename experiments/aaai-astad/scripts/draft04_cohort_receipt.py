"""Record the extraction inputs and measured local queue times after a completed acceptance stage."""

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.draft04_cohort import ROOT, EXP, OUT, CACHE, EXAMPLE
from draft04_cohort_inventory import REG_SHA, WIN_SHA


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds")


def receipt(stage):
    prefix = "full_" + (stage + "_" if stage != "all" else "")
    attrition = pd.read_csv(OUT / f"{prefix}attrition.csv", keep_default_na=False)
    catalog = pd.read_csv(OUT / "sequences.csv")
    source_table = pd.read_csv(
        OUT / "encoding_reconciliation.csv", keep_default_na=False
    )
    queues = []
    for name, filename, workers, selects in [
        ("short", "extraction", 5, "extraction_plan"),
        ("additional", "full_extraction", 5, "full_remaining"),
        ("recovered", "recovered_extraction", 1, "full_retrieved"),
        ("tail", "tail_extraction", 3, "full_tail"),
        ("second_tail", "tail2_wait_and_extract", 3, "full_tail2"),
        ("third_tail", "tail3_wait_and_extract", 3, "full_tail3"),
    ]:
        path = CACHE / (filename + ".log")
        if not path.exists() or not (CACHE / (selects + ".csv")).exists():
            continue
        plan = pd.read_csv(CACHE / (selects + ".csv"))
        progress = [
            line
            for line in path.read_text(errors="replace").splitlines()
            if line[:1].isdigit()
            and line.split()[0].isdigit()
            and len(line.split()) == 5
        ]
        achieved = len(progress)
        target = int(progress[-1].split()[1]) if progress else None
        stat = path.stat()
        queue_start = (
            max(stat.st_birthtime, (CACHE / (selects + ".csv")).stat().st_birthtime)
            if name in ("second_tail", "third_tail")
            else stat.st_birthtime
        )
        queues.append(
            dict(
                queue=name,
                workers=workers,
                plan_intervals=len(plan),
                plan_sha256=file_sha256(CACHE / (selects + ".csv")),
                command=f"python scripts/draft04_cohort_extract.py artifacts/draft04/cohort/{selects}.csv --workers {workers}",
                plan_native_frames=int(plan.n_frames.sum()),
                log_sha256=file_sha256(path),
                log_created_utc=utc(stat.st_birthtime),
                first_possible_work_utc=utc(queue_start),
                last_logged_result_utc=utc(stat.st_mtime),
                observed_log_span_seconds=round(stat.st_mtime - queue_start, 3),
                completed_progress_rows=achieved,
                submitted_new_or_rechecked_intervals=target,
                status=(
                    "complete"
                    if target == achieved
                    else "still_running_at_stage_receipt"
                ),
            )
        )
    important = [
        ROOT / "data/gavd/source/manifest.json",
        ROOT / "data/videos-gavd/manifest.json",
        ROOT / "data/videos-ms/gavd-sequences/manifest.json",
        ROOT / "data/models/pose_landmarker_full.task",
        ROOT / "ambient/pose/keypoint_extractor.py",
        EXP / "aaai_gait/data.py",
        EXP / "aaai_gait/study_data.py",
        EXP / "aaai_gait/draft04_cohort.py",
        EXP / "aaai_gait/draft04_detector_windows.py",
        EXP / "pyproject.toml",
        EXP / "uv.lock",
    ]
    verified = [
        p
        for p in OUT.glob("*.csv")
        if p.name.startswith(prefix)
        or p.name
        in (
            "sequences.csv",
            "folders.csv",
            "media_sources.csv",
            "encoding_reconciliation.csv",
            "candidate_files.csv",
            "development_exposure.csv",
            "full_additional_alignment.csv",
            "reused_recordings.csv",
            "full_related_recordings.csv",
        )
    ]
    complete_rows = attrition.loc[attrition.pre_pose_status.eq("candidate")]
    first_writes = [
        (CACHE / "poses" / (seq + ".npz")).stat().st_birthtime
        for seq in complete_rows.sequence_id
    ]
    first_queue_start = (CACHE / "extraction.log").stat().st_birthtime
    content = dict(
        native_frames_extracted_or_reused_for_this_stage=int(
            complete_rows.n_frames.sum()
        ),
        unique_pose_products_for_stage=len(complete_rows),
        first_pose_completion_utc=utc(min(first_writes)),
        last_pose_completion_utc=utc(max(first_writes)),
        elapsed_from_short_panel_launch_to_last_pose_write_seconds=round(
            max(first_writes) - first_queue_start, 3
        ),
        run_clock_note="The original worked example predates the short-panel queue. These elapsed times include system sleep/maintenance pauses recorded on the host and concurrent model work.",
        stage=stage,
        python=platform.python_version(),
        platform=platform.platform(),
        architecture=platform.machine(),
        packages={
            p: version(p) for p in ["mediapipe", "opencv-python", "numpy", "pandas"]
        },
        observed_log_time_definition="File creation to last emitted row in each local queue log. Queues ran concurrently.",
        input_sha256={
            str(p.relative_to(ROOT)): file_sha256(p) for p in important if p.exists()
        },
        historical_csv_sha256={
            "source_registry.csv": REG_SHA,
            "window_metadata.csv": WIN_SHA,
        },
        original_extraction_source_sha256=file_sha256(
            EXP / "scripts/draft04_cohort_frozen_extract.py"
        ),
        original_python_312_pyc_sha256="49f8b465b88a64beb1ca0b3abb99670317e5cf99862f0c1b233935de560be61b",
        original_driver_evidence="Recompiling the archived producer under its original filename with the recorded source mtime and size reproduced the original Python bytecode SHA-256. The replay wrapper adds input and output checks and moves previews to source directories.",
        observation_producer="aaai_gait.data.extract_sequence, one-based CSV frames, per-frame 5%-margin boxes and full task model",
        model_seed="No randomized sample selection or user-set pose seed. All available intervals in the full analysis.",
        catalog_csv_rows=len(catalog),
        catalog_uploads=catalog.source_id.nunique(),
        current_decodable_uploads=int(source_table.current_decodable.sum()),
        included_in_stage=int(attrition.fresh_pose_accepted.sum()),
        stage_sequences=len(attrition),
        stage_uploads=attrition.source_id.nunique(),
        recovered_worked_example=EXAMPLE,
        queue_reuse="The 303 short-panel intervals reused their fresh poses in the full schedule. The additional schedule includes the independently extracted worked example. Disjoint reverse tails of the additional queue were assigned successively to three workers after the short-panel queue ended. Later matching cache reads used the original fresh pose bytes.",
        observation_fingerprints="Each accepted sequence row pins the annotation, media, raw pose and presentation-clock file; every accepted source and raw pose was rehashed by the accepted-stage audit.",
        queues=queues,
        evidence_sha256={p.name: file_sha256(p) for p in sorted(verified)},
        replay_implementation_sha256={
            p.name: file_sha256(p)
            for p in sorted((EXP / "scripts").glob("draft04_cohort*.py"))
        },
    )
    identity_payload = {
        "stage": stage,
        "inputs": content["input_sha256"],
        "pose_rows": list(
            attrition.loc[
                attrition.fresh_pose_accepted,
                ["sequence_id", "pose_sha256", "clock_sha256"],
            ].itertuples(index=False, name=None)
        ),
    }
    content["identity"] = (
        "draft04-observations-"
        + hashlib.sha256(
            json.dumps(identity_payload, sort_keys=True).encode()
        ).hexdigest()[:16]
    )
    path = OUT / f"{prefix}receipt.json"
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")
    print(path.name, content["identity"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["normal", "focal", "all"])
    receipt(parser.parse_args().stage)

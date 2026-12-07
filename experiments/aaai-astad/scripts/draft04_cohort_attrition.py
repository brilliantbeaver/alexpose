"""Audit the full schedule from annotations through pose and recording-level support."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aaai_gait.data import JOINTS, file_sha256, load_pose
from aaai_gait.draft04_cohort import CACHE, EXP, FOCAL, OUT, ROOT
from aaai_gait.draft04_detector_windows import materialize


def schedule():
    original = pd.read_csv(OUT / "full_schedule.csv", keep_default_na=False)
    later = pd.read_csv(OUT / "full_retrieved_schedule.csv", keep_default_na=False)
    return pd.concat(
        [original[~original.sequence_id.isin(later.sequence_id)], later],
        ignore_index=True,
    ).sort_values(["label", "source_id", "sequence_id"])


def source_identity(sources):
    table = pd.read_csv(
        OUT / "encoding_reconciliation.csv", keep_default_na=False
    ).set_index("source_id")
    for row in table[table.current_decodable & table.index.isin(sources)].itertuples():
        if file_sha256(ROOT / row.current_original) != row.current_sha256:
            raise ValueError(f"Current video changed after recovery for {row.Index}")
    return table


def check_observations(row, model_hash):
    for path, expected in [
        (EXP / row.pose_path, row.pose_sha256),
        (EXP / row.clock_path, row.clock_sha256),
    ]:
        if file_sha256(path) != expected:
            raise ValueError(
                f"The stored file differs from its acceptance record: {row.sequence_id}"
            )
    pose = load_pose(EXP / row.pose_path)
    provenance = json.loads(str(pose["provenance"]))
    for field, expected in {
        "source_id": row.source_id,
        "sequence_id": row.sequence_id,
        "csv_sha256": row.csv_sha256,
        "video_sha256": row.video_sha256,
        "model_sha256": model_hash,
        "min_visibility": 0.5,
        "bbox_margin": 0.05,
        "frame_number_base": 1,
    }.items():
        if provenance[field] != expected:
            raise ValueError(f"{row.sequence_id} differs at {field}")
    if pose["raw_xy"].shape != (row.annotated_frames, 33, 2) or pose[
        "confidence"
    ].shape != (row.annotated_frames, 33):
        raise ValueError(f"Unexpected raw BlazePose layout: {row.sequence_id}")
    if int(pose["decoded"].sum()) != row.decoded_frames:
        raise ValueError(f"Decoder count differs: {row.sequence_id}")
    raw = pose["raw_xy"][:, JOINTS]
    confidence = pose["confidence"][:, JOINTS]
    valid = (
        np.isfinite(raw).all(axis=-1) & np.isfinite(confidence) & (confidence >= 0.5)
    )
    outside = (
        (raw[:, :, 0] < 0)
        | (raw[:, :, 0] >= row.width)
        | (raw[:, :, 1] < 0)
        | (raw[:, :, 1] >= row.height)
    )
    finite = np.isfinite(raw).all(axis=-1)
    observed = valid & ~outside & pose["decoded"][:, None]
    bits = {
        "finite_xy": finite,
        "inadequate_confidence": ~(np.isfinite(confidence) & (confidence >= 0.5)),
        "out_of_image": finite & outside,
        "decoder_valid": pose["decoded"],
        "natural_valid": observed,
    }
    directory = CACHE / "natural_masks"
    directory.mkdir(exist_ok=True)
    path = directory / (row.sequence_id + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if (
                any(not np.array_equal(old[key], value) for key, value in bits.items())
                or str(old["pose_sha256"]) != row.pose_sha256
            ):
                raise ValueError(
                    f"Previously stored natural masks differ for {row.sequence_id}"
                )
    else:
        np.savez_compressed(
            path,
            **bits,
            frame_numbers=pose["frame_numbers"],
            joint_numbers=np.array(JOINTS),
            pose_sha256=row.pose_sha256,
            width=row.width,
            height=row.height,
            minimum_confidence=0.5,
        )
    return dict(
        sequence_id=row.sequence_id,
        joint_frame_opportunities=len(raw) * len(JOINTS),
        finite_out_of_image_joint_frames=int((outside & finite).sum()),
        natural_mask_path=str(path.relative_to(EXP)),
        natural_mask_sha256=file_sha256(path),
        confident_joint_frames=int(valid.sum()),
        out_of_image_confident_joint_frames=int((valid & outside).sum()),
        in_image_confident_joint_frames=int(observed.sum()),
    )


def acceptance(stage, scores_path=None, roles_path=None):
    tab = schedule()
    tab["in_focal_folder"] = tab.label.isin(FOCAL)
    focal_ids = set(tab.loc[tab.in_focal_folder, "source_id"])
    tab["in_focal_recording_cohort"] = tab.source_id.isin(focal_ids)
    if stage == "focal":
        tab = tab[tab.label.isin(FOCAL)].copy()
    if stage == "normal":
        tab = tab[tab.label.eq("normal")].copy()
    encoded = source_identity(tab.source_id.unique())
    prefix = "full_" + (stage + "_" if stage != "all" else "")
    decisions = pd.read_csv(
        OUT / f"{prefix}review_decisions.csv", keep_default_na=False
    )
    expected = tab[tab.pre_pose_status.eq("candidate")]
    assert set(decisions.sequence_id) == set(expected.sequence_id)
    assert expected.source_id.map(encoded.current_sha256).equals(expected.video_sha256)
    model_hash = file_sha256(ROOT / "data/models/pose_landmarker_full.task")
    observations = pd.DataFrame(
        [check_observations(r, model_hash) for r in decisions.itertuples()]
    )
    keep = [
        "sequence_id",
        "alignment",
        "assistance",
        "review_note",
        "decoded_frames",
        "raw_detected_frames",
        "monotonic_complete_clock",
        "pose_sha256",
        "clock_sha256",
        "included",
    ]
    tab = tab.merge(
        decisions[keep], on="sequence_id", how="left", validate="one_to_one"
    )
    tab = tab.merge(observations, on="sequence_id", how="left", validate="one_to_one")
    tab["fresh_pose_accepted"] = tab.pop("included").eq(True)
    tab["as_found_manifest_match"] = tab.source_id.map(encoded.as_found_manifest_match)
    tab["as_found_decodable"] = tab.source_id.map(encoded.as_found_decodable)
    tab["annotation_sha256_verified"] = [
        file_sha256(ROOT / r.csv_path) == r.csv_sha256 for r in tab.itertuples()
    ]
    assert tab.annotation_sha256_verified.all()
    accepted = OUT / (
        "full_accepted_" + (stage + "_" if stage != "all" else "") + "sequences.csv"
    )
    windows, meta = materialize(accepted)
    meta["finite_samples"] = [
        int(np.isfinite(w.coordinates()).all(-1).sum()) for w in windows
    ]
    all_counts = meta.groupby("sequence_id").size()
    supported_counts = meta[meta.finite_samples.gt(0)].groupby("sequence_id").size()
    tab["scheduled_windows"] = tab.sequence_id.map(all_counts).fillna(0).astype(int)
    tab["windows_with_at_least_one_finite_normalized_joint"] = (
        tab.sequence_id.map(supported_counts).fillna(0).astype(int)
    )
    tab["availability_reason"] = np.select(
        [
            tab.pre_pose_status.ne("candidate"),
            tab.alignment.ne("aligned"),
            tab.monotonic_complete_clock.eq(False),
            tab.raw_detected_frames.eq(0),
            tab.scheduled_windows.eq(0),
            tab.windows_with_at_least_one_finite_normalized_joint.eq(0),
        ],
        [
            tab.pre_pose_status,
            "unresolved_subject_or_cut",
            "incomplete_decoded_clock",
            "no_raw_pose",
            "no_complete_window",
            "no_finite_anchor_normalized_window",
        ],
        default="has_window_observations",
    )
    if scores_path:
        roles = pd.read_csv(roles_path).set_index("source_id")
        output = pd.read_csv(
            scores_path, usecols=["recording_id", "method", "support", "challenge"]
        )
        leg = output[output.challenge.eq("leg")]
        common = set(leg.groupby("recording_id").support.all().loc[lambda s: s].index)
        tab["recording_id"] = tab.source_id.map(roles.recording_id)
        tab["grouped_recording_has_paired_scenario_support"] = tab.recording_id.isin(
            common
        )
        tab["sequence_has_windows_in_a_paired_recording"] = tab.scheduled_windows.gt(
            0
        ) & tab.recording_id.isin(common)
        rows_path = scores_path.parent / "sequence_contribution_rows.csv.gz"
        seq_support = pd.read_csv(rows_path)
        evidence_fields = [
            "scenarios_any_descriptor",
            "scenarios_challenged_side",
            "windows_finite_some",
            "windows_finite_all_eight",
            "windows_challenged_some",
            "windows_challenged_all_eight",
        ]
        extra_fields = []
        for method in ["visible", "both_A"]:
            subset = seq_support.loc[
                seq_support.method.eq(method),
                ["source_id", "sequence_id", *evidence_fields],
            ]
            names = {field: f"{method}_{field}" for field in evidence_fields}
            tab = tab.merge(
                subset.rename(columns=names),
                on=["source_id", "sequence_id"],
                how="left",
                validate="one_to_one",
            )
            for renamed in names.values():
                tab[renamed] = tab[renamed].astype("Int64")
            extra_fields.extend(names.values())
        trace = {
            "focal_folder_sequence_rows": int(tab.in_focal_folder.sum()),
            "sequence_rows_in_focal_recordings": int(
                tab.in_focal_recording_cohort.sum()
            ),
            "nonfocal_folder_sequence_rows_in_focal_recordings": int(
                (tab.in_focal_recording_cohort & ~tab.in_focal_folder).sum()
            ),
            "recording_scores_path": str(scores_path.resolve().relative_to(EXP)),
            "recording_scores_sha256": file_sha256(scores_path),
            "role_table_path": str(roles_path.resolve().relative_to(EXP)),
            "role_table_sha256": file_sha256(roles_path),
            "per_sequence_rows_path": str(rows_path.resolve().relative_to(EXP)),
            "per_sequence_rows_sha256": file_sha256(rows_path),
            "decoder_masks": "Natural validity is computed before hiding or repair.",
            "descriptor_columns": "An empty per-sequence support field means the sequence has no contribution row in this scored support set. A numeric zero means it had a row but supplied no finite value for that criterion.",
        }
        (OUT / f"{prefix}scoring_trace.json").write_text(
            json.dumps(trace, indent=2) + "\n"
        )
    fields = [
        "source_id",
        "sequence_id",
        "label",
        "camera_views",
        "in_focal_folder",
        "in_focal_recording_cohort",
        "first_frame",
        "last_frame",
        "n_frames",
        "manifest_status",
        "historical_clip_status",
        "historical_pose_windows",
        "as_found_decodable",
        "as_found_manifest_match",
        "video_sha256",
        "matches_focal_manifest",
        "matches_prediction_encoding",
        "quarantined",
        "pre_pose_status",
        "alignment",
        "assistance",
        "review_note",
        "decoded_frames",
        "raw_detected_frames",
        "monotonic_complete_clock",
        "joint_frame_opportunities",
        "confident_joint_frames",
        "finite_out_of_image_joint_frames",
        "natural_mask_path",
        "natural_mask_sha256",
        "out_of_image_confident_joint_frames",
        "in_image_confident_joint_frames",
        "pose_sha256",
        "clock_sha256",
        "fresh_pose_accepted",
        "scheduled_windows",
        "windows_with_at_least_one_finite_normalized_joint",
        "availability_reason",
    ]
    if scores_path:
        fields.extend(
            [
                "recording_id",
                "grouped_recording_has_paired_scenario_support",
                "sequence_has_windows_in_a_paired_recording",
            ]
        )
    if scores_path:
        fields.extend(extra_fields)
    tab[fields].to_csv(OUT / f"{prefix}attrition.csv", index=False)
    per_upload = []
    for source, rows in tab.groupby("source_id"):
        media = encoded.loc[source]
        row = dict(
            source_id=source,
            folders="|".join(sorted(set(rows.label))),
            in_focal_recording_cohort=bool(rows.in_focal_recording_cohort.any()),
            sequences_from_focal_folders=int(rows.in_focal_folder.sum()),
            annotated_sequences=len(rows),
            native_annotation_rows=int(rows.n_frames.sum()),
            manifest_status=media.manifest_status,
            as_found_candidate_files=int(media.as_found_candidate_files),
            as_found_decodable=bool(media.as_found_decodable),
            as_found_focal_manifest_match=bool(media.as_found_manifest_match),
            current_decodable=bool(media.current_decodable),
            current_focal_manifest_match=bool(media.current_manifest_match),
            current_video_sha256=media.current_sha256,
            historical_sequences_with_eligible_pose=int(
                rows.historical_pose_windows.gt(0).sum()
            ),
            quarantined_sequences=int(rows.quarantined.sum()),
            candidate_intervals=int(rows.pre_pose_status.eq("candidate").sum()),
            visually_aligned_intervals=int(rows.alignment.eq("aligned").sum()),
            fresh_accepted_pose_intervals=int(rows.fresh_pose_accepted.sum()),
            intervals_with_finite_normalized_position=int(
                rows.windows_with_at_least_one_finite_normalized_joint.gt(0).sum()
            ),
            scheduled_windows=int(rows.scheduled_windows.sum()),
            windows_with_observed_normalized_joint=int(
                rows.windows_with_at_least_one_finite_normalized_joint.sum()
            ),
        )
        if scores_path:
            row.update(
                recording_id=rows.recording_id.iat[0],
                paired_recording=bool(
                    rows.grouped_recording_has_paired_scenario_support.any()
                ),
                intervals_in_paired_recording=int(
                    rows.sequence_has_windows_in_a_paired_recording.sum()
                ),
                visible_intervals_finite_in_all_eight=int(
                    rows.visible_scenarios_any_descriptor.eq(8).sum()
                ),
                visible_windows_finite_in_all_eight=int(
                    rows.visible_windows_finite_all_eight.sum()
                ),
            )
        per_upload.append(row)
    pd.DataFrame(per_upload).to_csv(OUT / f"{prefix}uploads.csv", index=False)
    counts = []
    for label, rows in tab.groupby("label"):
        groups = {
            "annotated": np.ones(len(rows), bool),
            "decodable_original": rows.video_sha256.ne(""),
            "candidate_interval": rows.pre_pose_status.eq("candidate"),
            "five_frame_aligned": rows.alignment.eq("aligned"),
            "fresh_pose_and_clock": rows.fresh_pose_accepted,
            "scheduled_window": rows.scheduled_windows.gt(0),
            "available_normalized_input": rows.windows_with_at_least_one_finite_normalized_joint.gt(
                0
            ),
        }
        if scores_path:
            groups["scheduled_in_paired_recording"] = (
                rows.sequence_has_windows_in_a_paired_recording
            )
        if scores_path:
            groups["visible_descriptor_in_every_scenario"] = (
                rows.visible_scenarios_any_descriptor.eq(8).fillna(False)
            )
        for name, mask in groups.items():
            selected = rows.loc[mask]
            counts.append(
                dict(
                    condition=label,
                    stage=name,
                    uploads=selected.source_id.nunique(),
                    sequences=len(selected),
                    annotated_frames=int(selected.n_frames.sum()),
                    scheduled_windows=int(selected.scheduled_windows.sum()),
                    windows_with_observed_normalized_joint=int(
                        selected.windows_with_at_least_one_finite_normalized_joint.sum()
                    ),
                    unique_recordings=(
                        selected.recording_id.nunique() if scores_path else ""
                    ),
                )
            )
    pd.DataFrame(counts).to_csv(OUT / f"{prefix}funnel.csv", index=False)
    for field in ["camera_views", "assistance"]:
        cov = tab.assign(group=tab[field].replace("", "unknown").fillna("unassessed"))
        cov["accepted_upload"] = cov.source_id.where(cov.fresh_pose_accepted)
        cov["observable_upload"] = cov.source_id.where(
            cov.windows_with_at_least_one_finite_normalized_joint.gt(0)
        )
        aggregate = dict(
            uploads=("source_id", "nunique"),
            sequences=("sequence_id", "size"),
            accepted_uploads=("accepted_upload", "nunique"),
            accepted_sequences=("fresh_pose_accepted", "sum"),
            uploads_with_observed_window=("observable_upload", "nunique"),
            scheduled_windows=("scheduled_windows", "sum"),
            windows_with_observed_normalized_joint=(
                "windows_with_at_least_one_finite_normalized_joint",
                "sum",
            ),
            raw_joint_frame_opportunities=("joint_frame_opportunities", "sum"),
            confident_out_of_image_joint_frames=(
                "out_of_image_confident_joint_frames",
                "sum",
            ),
            in_image_confident_joint_frames=("in_image_confident_joint_frames", "sum"),
        )
        if scores_path:
            cov["supported_recording"] = cov.recording_id.where(
                cov.sequence_has_windows_in_a_paired_recording
            )
            aggregate["paired_recordings_with_scheduled_sequence"] = (
                "supported_recording",
                "nunique",
            )
        coverage = cov.groupby(["label", "group"], dropna=False).agg(**aggregate)
        coverage["natural_observed_fraction"] = (
            coverage.in_image_confident_joint_frames.div(
                coverage.raw_joint_frame_opportunities.where(
                    coverage.raw_joint_frame_opportunities.ne(0)
                )
            )
        )
        coverage.to_csv(OUT / f"{prefix}coverage_by_{field}.csv")
    print(
        stage,
        len(tab),
        tab.source_id.nunique(),
        int(tab.fresh_pose_accepted.sum()),
        int(tab.scheduled_windows.sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["normal", "focal", "all"])
    parser.add_argument("--recording-scores", type=Path)
    parser.add_argument("--roles", type=Path)
    args = parser.parse_args()
    if bool(args.recording_scores) != bool(args.roles):
        parser.error("Provide both recording scores and their role table.")
    acceptance(args.stage, args.recording_scores, args.roles)

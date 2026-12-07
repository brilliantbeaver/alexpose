"""Prepare fold-independent subject-gated 10 Hz poses from the five-label GAVD inventory.

Run gavd5_cohort.py first. Each sequence uses only frames explicitly in its CSV.
An optional fingerprinted cache accelerates image inference. --from-video forces
a new pass through the same Ambient image API and records the installed versions.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
OUT = EXP / "artifacts/gavd5"
REFERENCE = REPO / "experiments/aaai-worldmodels"
CACHE = REFERENCE / "artifacts/runs/restart-full10hz-v1"
CACHE_LEDGER_HASH = "a2aeb20ed3547517690215fd38ddc774528d1d03c59ba473d1d63aa65b728276"
MODEL = REPO / "data/models/pose_landmarker_lite.task"
BODY = np.array([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28])
MIN_CONFIDENCE = 0.5
EXCLUSIONS = REFERENCE / "docs/source_exclusions.json"
RATE = 10


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sampled_numbers(numbers, fps):
    """Nearest native frame to each 0.1 s tick, starting afresh at annotation gaps."""
    numbers = np.asarray(numbers, dtype=np.int64)
    if not len(numbers) or numbers[0] < 1 or np.any(np.diff(numbers) <= 0) or not np.isfinite(fps) or fps < RATE:
        raise ValueError("Invalid frame numbers or native frame rate")
    spans = np.split(numbers, np.where(np.diff(numbers) != 1)[0] + 1)
    sampled = []
    for span in spans:
        ticks = np.arange(int(np.floor((span[-1] - span[0]) * RATE / fps + 1e-9)) + 1)
        sampled.append(span[0] + np.floor(ticks * fps / RATE + 0.5).astype(np.int64))
    return np.concatenate(sampled)


def extract_source(video, frame_numbers):
    """Decode from the beginning, counting frames once. Keep native decoded times."""
    import cv2
    from ambient.pose.keypoint_extractor import SequenceKeypointExtractor

    capture = cv2.VideoCapture(str(video))
    extractor = SequenceKeypointExtractor()
    xy = np.full((len(frame_numbers), 33, 2), np.nan, dtype=np.float32)
    confidence = np.zeros(xy.shape[:2], dtype=np.float32)
    times = np.empty(len(frame_numbers), dtype=float)
    index = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {video}")
        for zero_based in range(int(frame_numbers[-1])):
            if not capture.grab():
                raise ValueError(f"Premature end of {video} at decoded index {zero_based}")
            if zero_based + 1 != frame_numbers[index]:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError(f"Cannot retrieve decoded index {zero_based} from {video}")
            times[index] = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            pose = extractor.extract_from_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), str(MODEL))
            for point in pose.keypoints:
                if not 0 <= point.id < 33:
                    raise ValueError("Expected BlazePose-33")
                xy[index, point.id] = [point.x, point.y]
                confidence[index, point.id] = point.confidence
            index += 1
    finally:
        capture.release()
        extractor.cleanup()
    return dict(xy=xy, confidence=confidence, timestamp_seconds=times, frame_numbers=frame_numbers)


def scaled_box(row, width, height):
    """Map the original annotation image to the decoded image if geometry allows it."""
    try:
        info, box = ast.literal_eval(row.vid_info), ast.literal_eval(row.bbox)
        aw, ah = float(info["width"]), float(info["height"])
        left, top, w, h = [float(box[k]) for k in ("left", "top", "width", "height")]
        if not np.isfinite([aw, ah, left, top, w, h]).all() or min(aw, ah, w, h) <= 0:
            return None, "unresolved_bbox"
        if abs((width / height) / (aw / ah) - 1) > 0.05:
            return None, "unresolved_aspect_ratio"
        return np.array([left * width / aw, top * height / ah,
                         (left + w) * width / aw, (top + h) * height / ah]), ""
    except (KeyError, SyntaxError, TypeError, ValueError):
        return None, "unresolved_bbox"


def normalize(xy, confidence):
    visible = np.isfinite(xy).all(axis=2) & (confidence >= MIN_CONFIDENCE)
    center = xy[:, [23, 24]].mean(axis=1)
    shoulders = xy[:, [11, 12]].mean(axis=1)
    scale = np.linalg.norm(shoulders - center, axis=1)
    supported = visible[:, [11, 12, 23, 24]].all(axis=1) & (scale > 1)
    valid = visible & supported[:, None]
    relative = np.zeros_like(xy)
    np.divide(xy - center[:, None], scale[:, None, None], where=valid[:, :, None], out=relative)
    usable = valid[:, BODY].sum(axis=1) >= 6
    return relative, valid, usable


def sequence_arrays(rows, raw, numbers, width, height):
    idx = np.searchsorted(raw["frame_numbers"], numbers)
    if not np.array_equal(raw["frame_numbers"][idx], numbers):
        raise ValueError("Source cache is missing requested frames")
    xy, confidence = raw["xy"][idx], raw["confidence"][idx].copy()
    rows = rows.set_index("frame_num").loc[numbers]
    boxes = np.full((len(numbers), 4), np.nan, dtype=np.float32)
    reasons = []
    for i, row in enumerate(rows.itertuples()):
        box, reason = scaled_box(row, width, height)
        if box is not None:
            boxes[i] = box
            left, top, right, bottom = box
            hips = xy[i, [23, 24]]
            if not np.isfinite(hips).all() or min(confidence[i, [23, 24]]) < MIN_CONFIDENCE:
                reason = "missing_pelvis"
            else:
                x, y = hips.mean(axis=0)
                reason = "inside_box" if left <= x <= right and top <= y <= bottom else "outside_annotated_person_box"
        if reason != "inside_box":
            confidence[i] = 0
        reasons.append(reason)
    relative, valid, usable = normalize(xy, confidence)
    times = raw["timestamp_seconds"][idx]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Missing or non-increasing decoded timestamps")
    return dict(xy=xy, confidence=confidence, relative_xy=relative, valid=valid,
                usable=usable, frame_numbers=numbers, decoded_indexes=numbers-1,
                timestamp_seconds=times, image_dimensions=np.array([width, height]),
                bbox_xyxy=boxes, gate_reason=np.asarray(reasons))


def load_reference(source, path, expected, ledger):
    """Check the exact cache bytes and bind the stored observation to current inputs."""
    if digest(path) != ledger[source]["source_cache_sha256"]:
        raise ValueError(f"Source pose checksum mismatch for {source}")
    with np.load(path, allow_pickle=False) as bundle:
        metadata = json.loads(str(bundle["provenance_json"]))
        for name, value in expected.items():
            if metadata.get(name) != value:
                raise ValueError(f"Reference pose {name} mismatches for {source}")
        raw = {k: bundle[k] for k in ("xy", "confidence", "frame_numbers", "timestamp_seconds")}
        if not np.array_equal(bundle["decoded_indexes"], raw["frame_numbers"] - 1):
            raise ValueError("Decoded frame origin mismatch")
    return raw, metadata["versions"]


def build(*, from_video=False):
    import cv2

    cohort = pd.read_csv(OUT / "cohort.csv", keep_default_na=False)
    if cohort.seq.duplicated().any():
        raise ValueError("Nonunique sequence IDs")
    exclusions = json.loads(EXCLUSIONS.read_text())["excluded_sources"]
    cohort["pose_eligible"] = False
    cohort["pose_path"] = ""
    cohort["n_sampled"] = 0
    cohort["n_usable"] = 0
    cohort["inside_box"] = 0
    cohort["pose_sha256"] = ""
    cohort.loc[cohort.eligible & cohort.source_id.isin(exclusions), "reason"] = "manual_source_identity_failure"
    selected = cohort.loc[cohort.eligible & ~cohort.source_id.isin(exclusions)]
    (OUT / "poses").mkdir(parents=True, exist_ok=True)
    ledger_path = CACHE / "source_progress.json"
    ledger = {}
    if not from_video and ledger_path.exists():
        if digest(ledger_path) != CACHE_LEDGER_HASH:
            raise ValueError("Unrecognized reference source pose ledger")
        ledger = {r["source_id"]: r for r in json.loads(ledger_path.read_text())["sources"]}
    model_sha = digest(MODEL)
    extractor_sha = digest(REPO / "ambient/pose/keypoint_extractor.py")
    support_sha = {f"ambient/pose/{m}.py": digest(REPO / f"ambient/pose/{m}.py")
                   for m in ("model_management", "mediapipe_singleton")}
    gate_counts = Counter()
    provenance = {}
    for source, group in selected.groupby("source_id"):
        first = group.iloc[0]
        video = REPO / first.video_path
        if digest(video) != first.video_sha256:
            raise ValueError(f"Video checksum mismatch for {source}")
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        if min(width, height) < 1:
            raise ValueError(f"Unreadable video {source}")
        all_annotations, samples, hashes = {}, {}, {}
        for r in group.itertuples():
            csv_path = REPO / r.csv_path
            hashes[r.seq] = digest(csv_path)
            if hashes[r.seq] != r.csv_sha256:
                raise ValueError(f"Annotation checksum mismatch for {r.seq}")
            rows = pd.read_csv(csv_path, keep_default_na=False).sort_values("frame_num")
            if not (rows.id.eq(source) & rows.seq.eq(r.seq) & rows.gait_pat.eq(r.label)).all():
                raise ValueError(f"Annotation ID mismatch for {r.seq}")
            all_annotations[r.seq] = rows
            samples[r.seq] = sampled_numbers(rows.frame_num, fps)
        union = np.unique(np.concatenate(list(samples.values())))
        path = CACHE / "source_poses" / f"{source}.npz"
        use_cache = path.exists() and source in ledger
        if use_cache:
            expected = dict(source_id=source, video_sha256=first.video_sha256, annotation_sha256=hashes,
                            sampling_hz=10, pose_format="BLAZEPOSE_33", coordinate_units="pixels",
                            pose_model_sha256=model_sha, extractor_sha256=extractor_sha,
                            extractor_support_sha256=support_sha, image_dimensions=[width, height],
                            requested_frame_numbers=union.tolist(), frame_origin=1, decoded_index_origin=0,
                            fps=fps)
            raw, versions = load_reference(source, path, expected, ledger)
        else:
            raw = extract_source(video, union)
            versions = {k: importlib.metadata.version(k) for k in
                        ("mediapipe", "opencv-contrib-python", "numpy", "pandas")}
        if raw["xy"].shape != (len(union), 33, 2) or raw["confidence"].shape != (len(union), 33):
            raise ValueError(f"Invalid pose shape for {source}")
        provenance[source] = dict(method="verified_reference_cache" if use_cache else "decoded_current_video",
                                  video_sha256=first.video_sha256, versions=versions, n_frames=len(union))
        if use_cache:
            provenance[source]["source_cache_sha256"] = ledger[source]["source_cache_sha256"]
        for r in group.itertuples():
            vals = sequence_arrays(all_annotations[r.seq], raw, samples[r.seq], width, height)
            file = OUT / "poses" / f"{r.seq}.npz"
            temp = file.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **vals, seq=r.seq, source_id=source, label=r.label,
                                fps=fps, csv_sha256=r.csv_sha256, video_sha256=first.video_sha256)
            temp.replace(file)
            counts = Counter(vals["gate_reason"].tolist())
            gate_counts.update(counts)
            usable = int(vals["usable"].sum())
            cohort.loc[r.Index, ["n_sampled", "n_usable", "inside_box", "pose_eligible", "reason",
                                  "pose_path", "pose_sha256"]] = [
                len(vals["usable"]), usable, counts["inside_box"], usable >= 8,
                "" if usable >= 8 else "fewer_than_8_usable_samples", str(file.relative_to(REPO)), digest(file)]
    cols = ["seq", "source_id", "label", "fold", "pose_eligible", "reason", "n_sampled", "n_usable",
            "inside_box", "pose_path", "pose_sha256"]
    index_path = OUT / "poses_index.csv"
    tmp_index = index_path.with_suffix(".tmp")
    cohort[cols].to_csv(tmp_index, index=False)
    tmp_index.replace(index_path)
    report = dict(schema="gavd5-pose-v1", cohort_sha256=digest(OUT / "cohort.csv"),
                  code_sha256=digest(Path(__file__)), model_sha256=model_sha, extractor_sha256=extractor_sha,
                  extractor_support_sha256=support_sha, index_sha256=digest(index_path), sampling_hz=RATE,
                  source_exclusion_sha256=digest(EXCLUSIONS), confidence_threshold=MIN_CONFIDENCE,
                  minimum_usable_frames=8, minimum_body_joints=6, body_joint_ids=BODY.tolist(),
                  gate_counts=dict(gate_counts), sources=provenance)
    (OUT / "poses_provenance.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return cohort.groupby("label")[["n_sampled", "n_usable", "pose_eligible"]].sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-video", action="store_true", help="Force inference on RGB frames")
    print(build(from_video=parser.parse_args().from_video))

"""Recording and frame identities for the missing-leg study."""

from __future__ import annotations

import ast
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aaai_gait.data import JOINTS, find_video, normalize_window

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/aaai-astad"
OUT = EXP / "docs/draft04/evidence/cohort"
CACHE = EXP / "artifacts/draft04/cohort"
EXAMPLE = "cljo2wwu7001a3n6ljmqm39l6"
FOCAL = ("normal", "parkinsons", "stroke", "cerebral palsy", "myopathic")


def resolve_source(source, manifest_entry):
    """Consider the recorded manifest location as well as both shared cache layouts."""
    canonical = find_video(ROOT, source)
    relatives = [manifest_entry.get("path", "")] if manifest_entry else []
    paths = [ROOT / relative for relative in relatives if relative]
    if canonical is not None and canonical not in paths:
        paths.append(canonical)
    for path in paths:
        if path.is_file():
            cap = cv2.VideoCapture(str(path))
            try:
                ok, _ = cap.read()
                if ok:
                    return path
            finally:
                cap.release()
    return None


def scan_interval(video, csv_path, want_images=True):
    """Decode the annotation interval on its native clock and show three annotated boxes."""
    ann = pd.read_csv(csv_path).sort_values("frame_num")
    frames = ann.frame_num.to_numpy(int)
    times = np.full(len(ann), np.nan)
    indices = {0, len(ann) // 2, len(ann) - 1}
    pictures = []
    cap = cv2.VideoCapture(str(video))
    try:
        previous = None
        for t, row in enumerate(ann.itertuples(index=False)):
            decoder_index = int(row.frame_num) - 1
            if previous is None or previous + 1 != decoder_index:
                cap.set(cv2.CAP_PROP_POS_FRAMES, decoder_index)
            ok, frame = cap.read()
            previous = decoder_index if ok else None
            if not ok:
                continue
            times[t] = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not want_images or t not in indices:
                continue
            h, w = frame.shape[:2]
            box, info = ast.literal_eval(row.bbox), ast.literal_eval(row.vid_info)
            sx, sy = w / info["width"], h / info["height"]
            a = (round(box["left"] * sx), round(box["top"] * sy))
            b = (
                round((box["left"] + box["width"]) * sx),
                round((box["top"] + box["height"]) * sy),
            )
            cv2.rectangle(frame, a, b, (20, 220, 255), max(1, round(w / 400)))
            pictures.append((t, frame))
    finally:
        cap.release()
    return frames, times, pictures


def real_example():
    """Reconstruct one adjacent-valid window on decoded presentation timestamps."""
    from aaai_gait.data import load_pose

    record = OUT / "example_trace.csv"
    row = pd.read_csv(record).iloc[0]
    pose = load_pose(EXP / row.pose_path)
    raw, conf = pose["raw_xy"][:, JOINTS].copy(), pose["confidence"][:, JOINTS]
    valid = (conf >= 0.5) & np.isfinite(conf) & np.isfinite(raw).all(-1)
    valid &= (raw[..., 0] >= 0) & (raw[..., 0] < row.width)
    valid &= (raw[..., 1] >= 0) & (raw[..., 1] < row.height)
    raw[~valid] = np.nan
    clock = np.load(EXP / row.clock_path)
    target = clock[0] + np.arange(32) / 15
    if (
        not np.isfinite(clock).all()
        or not (np.diff(clock) > 0).all()
        or target[-1] > clock[-1]
    ):
        raise ValueError("Example has insufficient timestamp support")
    left = np.searchsorted(clock, target, side="right").clip(1, len(clock) - 1) - 1
    right = left + 1
    fraction = (target - clock[left]) / (clock[right] - clock[left])
    raw_window = (
        raw[left] * (1 - fraction[:, None, None]) + raw[right] * fraction[:, None, None]
    )
    raw_window[np.diff(pose["frame_numbers"])[left] != 1] = np.nan
    for bound, index in ((0, left), (1, right)):
        exact = np.isclose(fraction, bound, atol=1e-7, rtol=0)
        raw_window[exact] = raw[index[exact]]
    return raw_window.astype("float32"), normalize_window(raw_window), target

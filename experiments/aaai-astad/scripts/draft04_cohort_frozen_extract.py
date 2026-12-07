"""Re-extract source-keyed BlazePose observations and save decoded clocks."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from aaai_gait.data import extract_sequence, file_sha256, load_pose
from aaai_gait.draft04_cohort import CACHE, EXP, OUT, ROOT, EXAMPLE, scan_interval, real_example


def run_one(record):
    cv2.setNumThreads(1)
    row = dict(record)
    video = ROOT / row["video_path"]
    pose_file = extract_sequence(row, video, CACHE / "poses", frame_number_base=1,
                                 model_path=ROOT / "data/models/pose_landmarker_full.task")
    pose = load_pose(pose_file)
    frames, times, pics = scan_interval(video, row["csv_path"])
    assert np.array_equal(pose["frame_numbers"], frames)
    (CACHE / "clock").mkdir(exist_ok=True)
    clock_path = CACHE / "clock" / (row["sequence_id"] + ".npy")
    np.save(clock_path, times)
    strip_folder = CACHE / "strips"
    strip_folder.mkdir(exist_ok=True)
    strip = []
    for i, bgr in pics:
        h, w = bgr.shape[:2]
        points, conf = pose["raw_xy"][i], pose["confidence"][i]
        for side in ((11,23,25,27,29,31),(12,24,26,28,30,32)):
            for a,b in zip(side,side[1:]):
                if min(conf[[a,b]])>=.5 and np.isfinite(points[[a,b]]).all():
                    cv2.line(bgr,tuple(np.rint(points[a]).astype(int)),tuple(np.rint(points[b]).astype(int)),
                             (15,230,40) if side[0]==11 else (240,90,220),max(1,round(w/300)))
        strip.append(cv2.resize(bgr,(180,112),interpolation=cv2.INTER_AREA))
    if len(strip)==3:
        cv2.imwrite(str(strip_folder/(row["sequence_id"]+".jpg")),np.hstack(strip))
    result = {k:row[k] for k in ("source_id","sequence_id","label","csv_sha256","video_sha256","video_path","camera_views")}
    result.update(pose_path=str(pose_file.relative_to(EXP)), clock_path=str(clock_path.relative_to(EXP)),
                  pose_sha256=file_sha256(pose_file), clock_sha256=file_sha256(clock_path),
                  width=row['width'], height=row['height'], fps=float(pose["fps"]),
                  decoded_frames=int(pose["decoded"].sum()), annotated_frames=len(frames),
                  monotonic_complete_clock=bool(np.isfinite(times).all() and (np.diff(times)>0).all()),
                  raw_detected_frames=int(np.isfinite(pose["raw_xy"]).all(-1).any(-1).sum()))
    marker=CACHE/"records";marker.mkdir(exist_ok=True)
    (marker/(row["sequence_id"]+".json")).write_text(json.dumps(result,sort_keys=True))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    df=pd.read_csv(args.csv,keep_default_na=False)
    pending=[r for r in df.to_dict("records") if not (CACHE/"records"/(r["sequence_id"]+".json")).exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index,row in enumerate(pool.map(run_one,pending,chunksize=1)):
            print(index+1,len(pending),row['source_id'],row['sequence_id'],row['raw_detected_frames'],flush=True)

"""Compare moving frames in two recordings flagged by visual inspection."""

import cv2
import numpy as np
import pandas as pd
from aaai_gait.draft04_cohort import ROOT, OUT


def decode(row):
    cap = cv2.VideoCapture(str(ROOT / row.video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row.first_frame) - 1)
    end = int(row.last_frame)
    f = int(row.first_frame)
    times = []
    views = []
    try:
        while f <= end:
            ok, bgr = cap.read()
            if not ok:
                break
            seconds = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            # Standardize the center, avoiding overlaid text near the edges.
            h, w = bgr.shape[:2]
            a = cv2.cvtColor(
                bgr[h // 8 : h * 7 // 8, w // 5 : w * 4 // 5], cv2.COLOR_BGR2GRAY
            )
            views.append(cv2.resize(a, (48, 32), interpolation=cv2.INTER_AREA))
            times.append(seconds)
            f += 1
    finally:
        cap.release()
    return np.array(times), np.array(views, dtype=np.float32) / 255


def compare(a, b):
    ta, xa = decode(a)
    tb, xb = decode(b)
    ta -= ta[0]
    tb -= tb[0]
    # Nearest native frame every 0.1 s; test offsets retaining at least 20 samples.
    t = np.arange(0, min(ta[-1], tb[-1]) + 1e-6, 0.1)
    sample = lambda arr, ts, query: arr[np.abs(ts[:, None] - query).argmin(0)]
    best = None
    for offset in np.arange(-max(ta[-1], tb[-1]), max(ta[-1], tb[-1]) + 0.01, 0.1):
        ti = t[(t + offset >= 0) & (t + offset <= tb[-1])]
        if len(ti) < 20:
            continue
        x = sample(xa, ta, ti)
        y = sample(xb, tb, ti + offset)
        dx = np.diff(x, axis=0).flatten()
        dy = np.diff(y, axis=0).flatten()
        corr = float(np.corrcoef(dx, dy)[0, 1])
        if best is None or corr > best[0]:
            best = (corr, float(np.abs(x - y).mean()), float(offset), len(ti))
    return best


if __name__ == "__main__":
    key = pd.read_csv(OUT / "full_additional_review_key.csv").set_index("review_id")
    seq = pd.read_csv(OUT / "sequences.csv").set_index("sequence_id")
    pairs = [
        (1371, 1461),
        (1372, 1463),
        (1374, 1465),
        (1352, 1417),
        (1353, 1418),
        (1841, 1972),
        (1843, 1975),
        (1844, 1976),
        (1880, 2049),
        (1881, 2050),
        (1882, 2052),
        (1852, 2141),
        (1852, 2203),
        (2141, 2203),
        (1873, 2084),
        (1672, 1993),
    ]
    out = []
    for i, j in pairs:
        a, b = key.at[i, "sequence_id"], key.at[j, "sequence_id"]
        best = compare(seq.loc[a], seq.loc[b])
        if best is not None:
            out.append(
                dict(
                    sequence_a=a,
                    sequence_b=b,
                    source_a=seq.at[a, "source_id"],
                    source_b=seq.at[b, "source_id"],
                    temporal_difference_correlation=best[0],
                    mean_absolute_graylevel_difference_0_to_1=best[1],
                    best_offset_s=best[2],
                    sample_pairs=best[3],
                )
            )
    pd.DataFrame(out).to_csv(OUT / "footage_pair_motion.csv", index=False)

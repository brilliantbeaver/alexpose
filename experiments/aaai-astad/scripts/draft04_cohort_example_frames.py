"""Draw every annotated example frame, preserving its decoder number and person box."""

import ast
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image, ImageDraw

from aaai_gait.draft04_cohort import EXAMPLE, ROOT, OUT


def render():
    row = pd.read_csv(OUT / "sequences.csv").set_index("sequence_id").loc[EXAMPLE]
    frame_rows = pd.read_csv(ROOT / row.csv_path).sort_values("frame_num")
    cap = cv2.VideoCapture(str(ROOT / row.video_path))
    tiles = []
    previous = None
    try:
        for ann in frame_rows.itertuples():
            index = int(ann.frame_num) - 1
            if previous is None or previous + 1 != index:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, bgr = cap.read()
            if not ok:
                raise IOError(f"Cannot read example frame {ann.frame_num}")
            previous = index
            height, width = bgr.shape[:2]
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            box, meta = ast.literal_eval(ann.bbox), ast.literal_eval(ann.vid_info)
            sx, sy = width / meta["width"], height / meta["height"]
            corners = [
                box["left"] * sx,
                box["top"] * sy,
                (box["left"] + box["width"]) * sx,
                (box["top"] + box["height"]) * sy,
            ]
            ImageDraw.Draw(img).rectangle(corners, outline="yellow", width=2)
            img.thumbnail((116, 75))
            tile = Image.new("RGB", (118, 91), "white")
            tile.paste(img, (0, 14))
            ImageDraw.Draw(tile).text((2, 0), str(ann.frame_num), fill="black")
            tiles.append(tile)
    finally:
        cap.release()
    count = 12
    page = Image.new(
        "RGB", (count * 118, ((len(tiles) + count - 1) // count) * 91), "white"
    )
    for i, tile in enumerate(tiles):
        page.paste(tile, ((i % count) * 118, (i // count) * 91))
    path = (
        ROOT
        / "data/videos-gavd"
        / row.source_id
        / "previews"
        / f"draft04_{EXAMPLE}_all_frames.jpg"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(path, quality=92)
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    render()

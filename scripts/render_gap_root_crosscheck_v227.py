"""Render co-occurrence crops for the two R25 candidate identity bridges."""
import json
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
BATCH = ROOT / "gap_redetection_review" / "internal_gap_visual_review_v227_round25"
OUT7 = BATCH / "root_check_pair7.jpg"
OUT20 = BATCH / "root_check_pair20.jpg"


def render(video, ids, frames, output, crop_box):
    source = ROOT / "botsort_by_class_60_repaired_v227" / f"{video}.jsonl"
    records = [json.loads(line) for line in source.open(encoding="utf-8")]
    x1, y1, x2, y2 = crop_box
    tiles = []
    for frame in frames:
        image_path = BATCH / "source_frames" / f"{video}_f{frame:04d}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        crop = image[y1:y2, x1:x2].copy()
        for row in records[frame]["detections"]:
            track_id = row.get("track_id")
            if track_id not in ids:
                continue
            color = (50, 255, 50) if track_id == ids[0] else (0, 165, 255)
            a, b, c, d = [round(v) for v in row["xyxy"]]
            cv2.rectangle(crop, (a - x1, b - y1), (c - x1, d - y1), color, 2)
            label = f"{track_id} {row['class']} c{row.get('conf', 0):.2f}"
            cv2.putText(crop, label, (max(2, a - x1), max(16, b - y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2, cv2.LINE_AA)
        title = f"{video} f{frame}: green={ids[0]} orange={ids[1]}"
        cv2.putText(crop, title, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(crop, title, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(crop, (360, 300), interpolation=cv2.INTER_AREA))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    canvas = np.vstack(rows)
    if output.exists():
        raise FileExistsError(output)
    if not cv2.imwrite(str(output), canvas):
        raise RuntimeError(output)
    print(output)


def main():
    render("vutm_001", (41676, 37662), [831, 832, 840, 848, 850, 851, 883, 884], OUT7, (630, 270, 800, 500))
    render("hust_002", (15613, 14413), [1458, 1459, 1460, 1465, 1470, 1472, 1475, 1477], OUT20, (1430, 670, 1700, 900))


if __name__ == "__main__":
    main()

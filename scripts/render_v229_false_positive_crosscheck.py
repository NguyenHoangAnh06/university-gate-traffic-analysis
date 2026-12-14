"""Render source-context crops and nearby person detections for V229 proposals."""
import json
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
BATCH = ROOT / "gap_redetection_review" / "short_track_noise_review_v229_batch1"


def render(video, target_id, frames, crop_box, output):
    records = [json.loads(line) for line in (ROOT / "botsort_by_class_60_repaired_v228" / f"{video}.jsonl").open(encoding="utf-8")]
    x1, y1, x2, y2 = crop_box
    tiles = []
    for frame in frames:
        path = BATCH / "source_frames" / f"{video}_f{frame:04d}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        crop = image[y1:y2, x1:x2].copy()
        for row in records[frame]["detections"]:
            if row.get("class") != "person" or row.get("track_id") is None and target_id is None:
                continue
            a, b, c, d = [round(v) for v in row["xyxy"]]
            if c < x1 or a > x2 or d < y1 or b > y2:
                continue
            target = row.get("track_id") == target_id
            color = (0, 255, 255) if target else (255, 255, 0)
            cv2.rectangle(crop, (a - x1, b - y1), (c - x1, d - y1), color, 2)
            label = f"{row.get('track_id')} c{row.get('conf', 0):.2f}"
            cv2.putText(crop, label, (max(2, a - x1), max(14, b - y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)
        title = f"{video} f{frame} yellow=target ID{target_id}, cyan=other person"
        cv2.putText(crop, title, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(crop, title, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(crop, (360, 240), interpolation=cv2.INTER_AREA))
    rows = []
    for i in range(0, len(tiles), 4):
        current = tiles[i:i + 4]
        while len(current) < 4:
            current.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(current))
    canvas = np.vstack(rows)
    if output.exists():
        raise FileExistsError(output)
    if not cv2.imwrite(str(output), canvas):
        raise RuntimeError(output)
    print(output)


def main():
    render("huce_001", 28998, [1126, 1127, 1128, 1129, 1130, 1138, 1139, 1140, 1141, 1142], (1230, 380, 1390, 500), BATCH / "root_check_candidate23.jpg")
    render("hust_001", 41040, list(range(1079, 1084)), (850, 440, 1010, 590), BATCH / "root_check_candidate40.jpg")


if __name__ == "__main__":
    main()

"""Build a local evidence sheet for the VUTM001 f1808-f1815 adjacent-ID sequence."""

import json
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
LABELS = ROOT / "botsort_by_class_60_repaired_v263" / "vutm_001.jsonl"
FRAME_DIRS = [
    ROOT / "gap_redetection_review" / "short_track_noise_review_v263_batch4" / "source_frames",
    ROOT / "gap_redetection_review" / "short_track_noise_review_v253_batch3" / "source_frames",
    ROOT / "gap_redetection_review" / "short_track_noise_review_v231_batch1" / "source_frames",
    ROOT / "gap_redetection_review" / "short_track_noise_review_v212_batch1" / "source_frames",
]
OUTPUT = ROOT / "gap_redetection_review" / "short_track_noise_review_v263_batch4" / "vutm_001_adjacent_person_ids_f1808_1815.jpg"
FRAME_RANGE = range(1808, 1816)
ROI = (1540, 190, 1780, 410)


def main():
    records = {}
    with LABELS.open(encoding="utf-8") as stream:
        for frame, line in enumerate(stream):
            if frame in FRAME_RANGE:
                records[frame] = json.loads(line)
    tiles = []
    for frame in FRAME_RANGE:
        filename = f"vutm_001_f{frame:04d}.jpg"
        image_path = next((directory / filename for directory in FRAME_DIRS if (directory / filename).exists()), None)
        if image_path is None:
            raise FileNotFoundError(filename)
        image = cv2.imread(str(image_path))
        if image is None or frame not in records:
            raise FileNotFoundError(image_path)
        x1, y1, x2, y2 = ROI
        crop = image[y1:y2, x1:x2].copy()
        for row in records[frame].get("detections", []):
            if row.get("class") != "person":
                continue
            bx1, by1, bx2, by2 = map(float, row["xyxy"])
            if bx2 < x1 or bx1 > x2 or by2 < y1 or by1 > y2:
                continue
            color = (40, 220, 40) if row.get("track_id") is not None else (230, 40, 210)
            a = (int(round(bx1 - x1)), int(round(by1 - y1)))
            b = (int(round(bx2 - x1)), int(round(by2 - y1)))
            cv2.rectangle(crop, a, b, color, 2)
            text = f"ID{row['track_id']}" if row.get("track_id") is not None else "untracked"
            cv2.putText(crop, text, (a[0], max(13, a[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
        crop = cv2.resize(crop, (480, 440), interpolation=cv2.INTER_CUBIC)
        tile = np.full((470, 480, 3), 24, dtype=np.uint8)
        cv2.putText(tile, f"VUTM001 f{frame} | tracked green, untracked magenta", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (245, 245, 245), 1, cv2.LINE_AA)
        tile[25:465] = crop
        tiles.append(tile)
    rows = [np.hstack(tiles[i:i + 4]) for i in (0, 4)]
    sheet = np.vstack(rows)
    if not cv2.imwrite(str(OUTPUT), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"Unable to write {OUTPUT}")
    print(OUTPUT)


if __name__ == "__main__":
    main()

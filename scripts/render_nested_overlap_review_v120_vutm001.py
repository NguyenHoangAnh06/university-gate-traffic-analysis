"""Check the V120 pairs whose exact-frame lists overlap in VUTM_001."""

import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
LABELS = ROOT / "botsort_by_class_60_repaired_v120" / "vutm_001.jsonl"
OUT = ROOT / "gap_redetection_review" / "nested_overlap_v120_vutm001"
FRAMES = (2595, 2610)
IDS = ((80359, "L80359", (50, 240, 50)), (78349, "S78349", (0, 165, 255)),
       (77095, "L77095", (255, 80, 220)), (80479, "S80479", (255, 200, 20)))


def main():
    labels = {}
    with LABELS.open(encoding="utf-8") as stream:
        for frame, line in enumerate(stream):
            if frame in FRAMES:
                labels[frame] = json.loads(line)["detections"]
    OUT.mkdir(parents=True, exist_ok=True)
    panels = []
    for frame in FRAMES:
        cache = OUT / f"vutm_001_{frame:05d}.jpg"
        if not cache.exists():
            with urllib.request.urlopen(f"http://127.0.0.1:8774/api/image/vutm_001/{frame}.jpg", timeout=60) as response:
                cache.write_bytes(response.read())
        image = cv2.imread(str(cache))
        rows = labels[frame]
        selected = [(next(row for row in rows if row.get("track_id") == tid), label, color)
                    for tid, label, color in IDS]
        x1 = min(row["xyxy"][0] for row, _, _ in selected)
        y1 = min(row["xyxy"][1] for row, _, _ in selected)
        x2 = max(row["xyxy"][2] for row, _, _ in selected)
        y2 = max(row["xyxy"][3] for row, _, _ in selected)
        pad = max(150, int(max(x2 - x1, y2 - y1) * 1.1))
        left, top = max(0, int(x1 - pad)), max(0, int(y1 - pad))
        right, bottom = min(image.shape[1], int(x2 + pad)), min(image.shape[0], int(y2 + pad))
        crop = image[top:bottom, left:right].copy()
        for row, label, color in selected:
            a, b, c, d = [int(round(v)) for v in row["xyxy"]]
            cv2.rectangle(crop, (a - left, b - top), (c - left, d - top), color, 3)
            cv2.putText(crop, label, (max(0, a - left), max(22, b - top - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        scale = min(1200 / crop.shape[1], 780 / crop.shape[0])
        crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
        canvas = np.zeros((820, 1200, 3), np.uint8)
        ox, oy = (1200 - crop.shape[1]) // 2, 18 + (780 - crop.shape[0]) // 2
        canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        cv2.putText(canvas, f"VUTM_001 frame {frame}: both reviewed pairs", (12, 810),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(canvas)
    out_path = OUT / "both_pairs.jpg"
    if not cv2.imwrite(str(out_path), np.vstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"Could not write {out_path}")
    print(out_path)


if __name__ == "__main__":
    main()

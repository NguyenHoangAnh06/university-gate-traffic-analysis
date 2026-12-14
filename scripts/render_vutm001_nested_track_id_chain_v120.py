"""Render VUTM_001's persistent-small-track / changing-large-ID sequence."""

import urllib.request
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
LABELS = ROOT / "botsort_by_class_60_repaired_v120" / "vutm_001.jsonl"
OUT = ROOT / "gap_redetection_review" / "vutm001_large_id_chain_v120"
FRAMES = (2555, 2573, 2592, 2610, 2675, 2729, 2800, 2880, 2889, 2916, 2924, 2980, 2986, 3004)
ID_STYLES = {
    66493: (50, 240, 50), 80359: (0, 165, 255), 84157: (255, 80, 220),
    88261: (255, 200, 20), 88993: (200, 100, 255), 90487: (80, 220, 255),
    78349: (30, 30, 255),
}
TILE_W, TILE_H = 480, 320


def main():
    labels = {}
    with LABELS.open(encoding="utf-8") as stream:
        for frame, line in enumerate(stream):
            if frame in FRAMES:
                labels[frame] = __import__("json").loads(line)["detections"]
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "source_frames"
    cache.mkdir(parents=True, exist_ok=True)
    tiles = []
    for frame in FRAMES:
        image_path = cache / f"vutm_001_{frame:05d}.jpg"
        if not image_path.exists():
            with urllib.request.urlopen(f"http://127.0.0.1:8774/api/image/vutm_001/{frame}.jpg", timeout=60) as response:
                image_path.write_bytes(response.read())
        image = cv2.imread(str(image_path))
        active = [row for row in labels[frame] if row.get("track_id") in ID_STYLES]
        if not active:
            raise AssertionError(f"No chain IDs found at frame {frame}")
        x1 = min(row["xyxy"][0] for row in active)
        y1 = min(row["xyxy"][1] for row in active)
        x2 = max(row["xyxy"][2] for row in active)
        y2 = max(row["xyxy"][3] for row in active)
        pad = max(150, int(max(x2 - x1, y2 - y1) * 1.0))
        left, top = max(0, int(x1 - pad)), max(0, int(y1 - pad))
        right, bottom = min(image.shape[1], int(x2 + pad)), min(image.shape[0], int(y2 + pad))
        crop = image[top:bottom, left:right].copy()
        for row in active:
            tid = row["track_id"]
            a, b, c, d = [int(round(v)) for v in row["xyxy"]]
            color = ID_STYLES[tid]
            cv2.rectangle(crop, (a - left, b - top), (c - left, d - top), color, 3)
            cv2.putText(crop, f"ID {tid}", (max(0, a - left), max(22, b - top - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2, cv2.LINE_AA)
        scale = min((TILE_W - 12) / crop.shape[1], (TILE_H - 32) / crop.shape[0])
        resized = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
        tile = np.zeros((TILE_H, TILE_W, 3), np.uint8)
        ox, oy = (TILE_W - resized.shape[1]) // 2, 4 + (TILE_H - 32 - resized.shape[0]) // 2
        tile[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
        cv2.putText(tile, f"VUTM_001 frame {frame}", (6, TILE_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    path = OUT / "track_id_chain.jpg"
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(path)


if __name__ == "__main__":
    main()

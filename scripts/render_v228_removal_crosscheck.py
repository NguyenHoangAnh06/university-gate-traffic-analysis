"""Make root-adjudication crops for the proposed V228 single-row removals."""
import json
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v228_batch1"
INPUT = ROOT / "review_candidates.json"
OUT = ROOT / "root_removal_crosscheck.jpg"
TARGETS = {16, 27, 28, 31, 32, 34}


def main():
    candidates = json.loads(INPUT.read_text(encoding="utf-8"))
    panels = []
    for review_index in sorted(TARGETS):
        candidate = candidates[review_index - 1]
        video = candidate["video"]
        track_id = candidate["track_id"]
        frames = candidate["frames"]
        box = candidate["boxes"][0]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        pad = max(90, int(max(box[2] - box[0], box[3] - box[1]) * 3.0))
        for frame in frames:
            path = ROOT / "source_frames" / f"{video}_f{frame:04d}.jpg"
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            h, w = image.shape[:2]
            xa, ya = max(0, int(cx - pad)), max(0, int(cy - pad))
            xb, yb = min(w, int(cx + pad)), min(h, int(cy + pad))
            crop = image[ya:yb, xa:xb].copy()
            x1, y1, x2, y2 = [round(v) for v in box]
            cv2.rectangle(crop, (x1 - xa, y1 - ya), (x2 - xa, y2 - ya), (0, 255, 255), 3)
            label = f"#{review_index} {video} {candidate['class']} ID{track_id} f{frame}"
            cv2.putText(crop, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(crop, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append((review_index, frame, crop))

    tile_w, tile_h = 440, 300
    columns = 3
    rows = (len(panels) + columns - 1) // columns
    canvas = np.zeros((rows * tile_h, columns * tile_w, 3), dtype=np.uint8)
    for i, (_, _, crop) in enumerate(panels):
        h, w = crop.shape[:2]
        scale = min((tile_w - 8) / w, (tile_h - 8) / h)
        resized = cv2.resize(crop, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        y, x = divmod(i, columns)
        y0 = y * tile_h + (tile_h - resized.shape[0]) // 2
        x0 = x * tile_w + (tile_w - resized.shape[1]) // 2
        canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    if OUT.exists():
        raise FileExistsError(OUT)
    if not cv2.imwrite(str(OUT), canvas):
        raise RuntimeError(f"Could not write {OUT}")
    print(OUT)


if __name__ == "__main__":
    main()

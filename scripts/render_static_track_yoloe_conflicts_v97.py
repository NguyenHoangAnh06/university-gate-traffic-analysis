"""Render V97 static tracks repeatedly assigned a different YOLOE class."""

import json
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from redetect_vehicle_observation_gaps import PROJECT, REVIEW, extract_frames, read_csv


CORROBORATION = REVIEW / "static_track_detector_corroboration_v97.json"
STATIC = REVIEW / "static_object_review_v97.json"
OUTPUT = REVIEW / "static_track_yoloe_review_v97"
TILE_W, TILE_H = 400, 270


def main():
    corroboration = json.loads(CORROBORATION.read_text(encoding="utf-8"))["videos"]
    static = json.loads(STATIC.read_text(encoding="utf-8"))
    manifest = {row["video_id"]: row for row in read_csv(PROJECT / "data/manifest.csv")}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    index = []

    for video, tracks in corroboration.items():
        candidates = [t for t in tracks if t["other_class_support_iou_0_4"] >= 2 and t["same_class_support_iou_0_4"] == 0]
        if not candidates:
            continue
        static_by_id = {str(t["track_id"]): t for t in static.get(video, [])}
        candidates.sort(key=lambda t: (
            -sum(1 for s in t["samples"] if s["best_other_class"] and s["best_other_class"]["iou"] >= 0.5),
            -t["other_class_support_iou_0_4"], -t["priority"],
        ))
        tasks = []
        for track in candidates:
            original = static_by_id[str(track["track_id"])]
            sample_map = {int(s["frame"]): s["box"]["xyxy"] for s in original["samples"]}
            for sample in track["samples"]:
                tasks.append({
                    "track": track,
                    "frame": int(sample["frame"]),
                    "target_box": sample_map[int(sample["frame"])],
                    "other": sample["best_other_class"],
                })

        frame_ids = sorted({task["frame"] for task in tasks})
        with tempfile.TemporaryDirectory(prefix=f"yoloe_review_{video}_") as tmp:
            cache = Path(tmp)
            extract_frames(manifest[video], frame_ids, cache)
            number = {frame: i + 1 for i, frame in enumerate(frame_ids)}
            tiles = []
            for task in tasks:
                image = cv2.imread(str(cache / f"{number[task['frame']]:04d}.jpg"))
                if image is None:
                    raise RuntimeError(f"Could not load {video} frame {task['frame']}")
                target = task["target_box"]
                other = task["other"]
                boxes = [target]
                if other:
                    boxes.append(other["xyxy"])
                x0 = max(0, int(min(b[0] for b in boxes) - 100))
                y0 = max(0, int(min(b[1] for b in boxes) - 90))
                x1 = min(image.shape[1], int(max(b[2] for b in boxes) + 100))
                y1 = min(image.shape[0], int(max(b[3] for b in boxes) + 90))
                crop = image[y0:y1, x0:x1]
                canvas = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)
                scale = min((TILE_W - 8) / max(1, crop.shape[1]), (TILE_H - 38) / max(1, crop.shape[0]))
                resized = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))), interpolation=cv2.INTER_CUBIC)
                ox, oy = (TILE_W - resized.shape[1]) // 2, 4 + (TILE_H - 38 - resized.shape[0]) // 2
                canvas[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
                sx, sy = scale, scale
                tx1, ty1, tx2, ty2 = target
                cv2.rectangle(canvas,
                              (int(ox + (tx1 - x0) * sx), int(oy + (ty1 - y0) * sy)),
                              (int(ox + (tx2 - x0) * sx), int(oy + (ty2 - y0) * sy)),
                              (40, 240, 80), 2)
                if other:
                    ax1, ay1, ax2, ay2 = other["xyxy"]
                    cv2.rectangle(canvas,
                                  (int(ox + (ax1 - x0) * sx), int(oy + (ay1 - y0) * sy)),
                                  (int(ox + (ax2 - x0) * sx), int(oy + (ay2 - y0) * sy)),
                                  (0, 100, 255), 2)
                label = f"ID {task['track']['track_id']} {task['track']['class']} / "
                if other:
                    label += f"YOLOE {other['class']} {other['conf']:.2f} IoU {other['iou']:.2f}"
                label += f" · f{task['frame']}"
                cv2.putText(canvas, label, (4, TILE_H - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(canvas)

        pages = []
        for offset in range(0, len(tiles), 20):
            page = tiles[offset:offset + 20]
            while len(page) % 4:
                page.append(np.zeros_like(page[0]))
            sheet = np.vstack([np.hstack(page[i:i + 4]) for i in range(0, len(page), 4)])
            filename = f"{video}_page_{len(pages) + 1}.jpg"
            cv2.imwrite(str(OUTPUT / filename), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])
            pages.append(filename)
        index.append({"video": video, "tracks": [t["track_id"] for t in candidates], "pages": pages})
        print(video, "candidate tracks", len(candidates), "samples", len(tiles), flush=True)

    (OUTPUT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote", OUTPUT, flush=True)


if __name__ == "__main__":
    main()

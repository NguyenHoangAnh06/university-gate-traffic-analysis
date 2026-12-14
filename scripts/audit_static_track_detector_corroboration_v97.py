"""Run the already-selected open-vocabulary detector on V97 static-track crops.

This is evidence for image review only. It does not edit labels or fit/tune the
model. Detector settings match the existing YOLOE review runs.
"""

import json
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLOE

from redetect_vehicle_observation_gaps import PROJECT, REVIEW, extract_frames, read_csv


INPUT = REVIEW / "static_object_review_v97.json"
OUTPUT = REVIEW / "static_track_detector_corroboration_v97.json"
WEIGHTS = PROJECT.parent / "yoloe-26x-seg.pt"
PROMPTS = ["person", "motorcycle", "car", "bus", "truck", "bicycle"]
CONFIDENCE = 0.10
IMAGE_SIZE = 1280
CROP_BATCH = 8


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def crop_for_box(image, box):
    x1, y1, x2, y2 = map(float, box)
    pad_x = max(48, int((x2 - x1) * 1.2))
    pad_y = max(48, int((y2 - y1) * 1.2))
    xa, ya = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    xb, yb = min(image.shape[1], int(x2 + pad_x)), min(image.shape[0], int(y2 + pad_y))
    return image[ya:yb, xa:xb], (xa, ya)


def model_rows(result, offset):
    if result.boxes is None:
        return []
    ox, oy = offset
    rows = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        name = result.names.get(cls_id, str(cls_id))
        x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
        rows.append({
            "class": name,
            "conf": round(float(box.conf[0]), 4),
            "xyxy": [round(x1 + ox, 2), round(y1 + oy, 2), round(x2 + ox, 2), round(y2 + oy, 2)],
        })
    return rows


def flush_batch(model, batch, report):
    if not batch:
        return
    results = model.predict(
        [item["crop"] for item in batch], imgsz=IMAGE_SIZE, conf=CONFIDENCE,
        device=0, half=True, max_det=100, verbose=False,
    )
    for item, result in zip(batch, results):
        detections = model_rows(result, item["offset"])
        same = sorted((d for d in detections if d["class"] == item["target_class"]),
                      key=lambda d: iou(item["target_box"], d["xyxy"]), reverse=True)
        other = sorted((d for d in detections if d["class"] != item["target_class"]),
                       key=lambda d: iou(item["target_box"], d["xyxy"]), reverse=True)
        item["result"] = {
            "best_same_class": ({**same[0], "iou": round(iou(item["target_box"], same[0]["xyxy"]), 4)} if same else None),
            "best_other_class": ({**other[0], "iou": round(iou(item["target_box"], other[0]["xyxy"]), 4)} if other else None),
            "detection_count": len(detections),
        }
        report[item["video"]][item["track_id"]]["samples"].append({
            "frame": item["frame"], **item["result"],
        })
    batch.clear()


def main():
    static = json.loads(INPUT.read_text(encoding="utf-8"))
    manifest = {row["video_id"]: row for row in read_csv(PROJECT / "data/manifest.csv")}
    model = YOLOE(str(WEIGHTS))
    model.set_classes(PROMPTS)
    report = defaultdict(dict)
    total_samples = 0

    for video, candidates in static.items():
        if not candidates:
            report[video] = {}
            continue
        frame_ids = sorted({int(sample["frame"]) for case in candidates for sample in case["samples"]})
        with tempfile.TemporaryDirectory(prefix=f"static_{video}_") as directory:
            cache = Path(directory)
            extract_frames(manifest[video], frame_ids, cache)
            frame_to_file = {frame: cache / f"{n:04d}.jpg" for n, frame in enumerate(frame_ids, 1)}
            for case in candidates:
                track_id = str(case["track_id"])
                report[video][track_id] = {
                    "class": case["class"],
                    "observations": case["observations"],
                    "median_conf": case["median_conf"],
                    "priority": case["priority"],
                    "samples": [],
                }
            batch = []
            for case in candidates:
                for sample in case["samples"]:
                    frame = int(sample["frame"])
                    image = cv2.imread(str(frame_to_file[frame]))
                    if image is None:
                        raise RuntimeError(f"Could not read {video} frame {frame}")
                    crop, offset = crop_for_box(image, sample["box"]["xyxy"])
                    batch.append({
                        "video": video,
                        "track_id": str(case["track_id"]),
                        "frame": frame,
                        "target_class": case["class"],
                        "target_box": sample["box"]["xyxy"],
                        "crop": crop,
                        "offset": offset,
                    })
                    total_samples += 1
                    if len(batch) >= CROP_BATCH:
                        flush_batch(model, batch, report)
            flush_batch(model, batch, report)
        print(video, "tracks", len(candidates), "samples", sum(len(v["samples"]) for v in report[video].values()), flush=True)

    finalized = {}
    for video, tracks in report.items():
        finalized[video] = []
        for track_id, data in tracks.items():
            samples = data["samples"]
            data["same_class_support_iou_0_4"] = sum(
                1 for row in samples if row["best_same_class"] and row["best_same_class"]["iou"] >= 0.4
            )
            data["other_class_support_iou_0_4"] = sum(
                1 for row in samples if row["best_other_class"] and row["best_other_class"]["iou"] >= 0.4
            )
            finalized[video].append({"track_id": int(track_id), **data})
        finalized[video].sort(key=lambda row: (-row["other_class_support_iou_0_4"],
                                                row["same_class_support_iou_0_4"],
                                                -row["priority"]))
    OUTPUT.write_text(json.dumps({
        "model": WEIGHTS.name,
        "prompts": PROMPTS,
        "imgsz": IMAGE_SIZE,
        "confidence": CONFIDENCE,
        "samples": total_samples,
        "evidence_only": True,
        "videos": finalized,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote", OUTPUT, "samples", total_samples, flush=True)


if __name__ == "__main__":
    main()

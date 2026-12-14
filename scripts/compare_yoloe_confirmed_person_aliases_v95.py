"""Compare YOLOE on known static false-positive regions and new candidates."""

import csv
import json
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLOE


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review/tracker_all13"
STATIC_REVIEW = ROOT / "gap_redetection_review/static_object_review_v94.json"
KNOWN_AUDIT = ROOT / "stationary_false_positive_review/audit.json"
ACCEPTED = ROOT / "stationary_false_positive_review/accepted.json"
WEIGHTS = PROJECT.parent / "yoloe-26x-seg.pt"
OUTPUT = ROOT / "cross_video_person_alias_review_v95"
PROMPTS = ["person", "motorcycle", "car", "bus", "truck", "bicycle"]
CONFIDENCE = 0.10
IMAGE_SIZE = 1280

NEW_TARGETS = {
    "hust_003": {53478},
    "neu_003": {70752, 71130},
}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def detections(result):
    rows = []
    boxes = result.boxes
    if boxes is None:
        return rows
    for index in range(len(boxes)):
        cls_id = int(boxes.cls[index].item())
        name = result.names[cls_id] if isinstance(result.names, dict) else result.names[cls_id]
        rows.append({
            "class": str(name),
            "conf": round(float(boxes.conf[index].item()), 4),
            "xyxy": [round(float(value), 1) for value in boxes.xyxy[index].tolist()],
        })
    return rows


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    static = json.loads(STATIC_REVIEW.read_text(encoding="utf-8"))
    known_audit = json.loads(KNOWN_AUDIT.read_text(encoding="utf-8"))
    accepted = json.loads(ACCEPTED.read_text(encoding="utf-8"))
    with (PROJECT / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = {row["video_id"]: row for row in csv.DictReader(stream)}

    tasks = defaultdict(list)
    for video, track_ids in NEW_TARGETS.items():
        candidates = {item["track_id"]: item for item in static[video] if item["class"] == "person"}
        for track_id in track_ids:
            item = candidates[track_id]
            for sample in item["samples"]:
                tasks[video].append({
                    "kind": "new_candidate", "track_id": track_id,
                    "frame": sample["frame"], "box": sample["box"]["xyxy"],
                    "candidate_class": "person", "candidate_conf": sample["box"]["conf"],
                })

    for video, track_id, reason in accepted:
        for item in known_audit[video]:
            if item["track"] != track_id:
                continue
            for sample in item["samples"]:
                tasks[video].append({
                    "kind": "known_false_positive", "track_id": track_id,
                    "frame": sample["frame"], "box": sample["box"]["xyxy"],
                    "candidate_class": sample["box"]["class"], "candidate_conf": sample["box"]["conf"],
                    "prior_review_reason": reason,
                })
            break

    model = YOLOE(str(WEIGHTS))
    model.set_classes(PROMPTS)
    outputs = []
    for video, video_tasks in tasks.items():
        video_tasks.sort(key=lambda row: row["frame"])
        frame_ids = sorted({row["frame"] for row in video_tasks})
        clip = manifest[video]
        width, height = int(clip["width"]), int(clip["height"])
        source = PROJECT.parent / clip["source_path"]
        filters = [
            "fps=10:round=up:start_time=0",
            "select='" + "+".join(f"eq(n,{frame})" for frame in frame_ids) + "'",
        ]
        if clip["hdr_flag"].lower() == "true":
            filters.extend([
                "zscale=t=linear:npl=100", "tonemap=tonemap=hable",
                "zscale=t=bt709:p=bt709:m=bt709:r=tv",
            ])
        with tempfile.TemporaryDirectory() as temporary:
            command = [
                "ffmpeg", "-y", "-loglevel", "error", "-hwaccel", "cuda", "-i", str(source),
                "-vf", ",".join(filters), "-fps_mode", "passthrough",
                "-frames:v", str(len(frame_ids)), str(Path(temporary) / "%04d.jpg"),
            ]
            subprocess.run(command, check=True)
            images = {
                frame: cv2.imread(str(Path(temporary) / f"{index + 1:04d}.jpg"))
                for index, frame in enumerate(frame_ids)
            }

        for task in video_tasks:
            image = images[task["frame"]]
            x1, y1, x2, y2 = task["box"]
            x1, y1, x2, y2 = map(int, map(round, (x1, y1, x2, y2)))
            pad_x, pad_y = max(64, x2 - x1), max(72, y2 - y1)
            xa, ya = max(0, x1 - pad_x), max(0, y1 - pad_y)
            xb, yb = min(width, x2 + pad_x), min(height, y2 + pad_y)
            crop = image[ya:yb, xa:xb]
            full_result = model.predict(
                image, imgsz=IMAGE_SIZE, conf=CONFIDENCE, device=0, half=True,
                max_det=300, verbose=False,
            )[0]
            crop_result = model.predict(
                crop, imgsz=IMAGE_SIZE, conf=CONFIDENCE, device=0, half=True,
                max_det=100, verbose=False,
            )[0]
            full_rows = detections(full_result)
            crop_rows = detections(crop_result)
            for row in crop_rows:
                row["xyxy"] = [round(row["xyxy"][0] + xa, 1), round(row["xyxy"][1] + ya, 1),
                               round(row["xyxy"][2] + xa, 1), round(row["xyxy"][3] + ya, 1)]
            matched = []
            for method, rows in (("full", full_rows), ("crop", crop_rows)):
                for row in rows:
                    score = iou(row["xyxy"], task["box"])
                    center_inside = (task["box"][0] <= (row["xyxy"][0] + row["xyxy"][2]) / 2 <= task["box"][2]
                                     and task["box"][1] <= (row["xyxy"][1] + row["xyxy"][3]) / 2 <= task["box"][3])
                    if score >= 0.10 or center_inside:
                        matched.append({"method": method, **row, "candidate_iou": round(score, 4),
                                        "center_inside": center_inside})

            canvas = image.copy()
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 4)
            for row in matched:
                a, b, c, d = map(int, map(round, row["xyxy"]))
                color = (0, 0, 255) if row["class"] == "person" else (255, 0, 0)
                cv2.rectangle(canvas, (a, b), (c, d), color, 2)
                cv2.putText(canvas, f"{row['method']} {row['class']} {row['conf']:.2f}",
                            (a, max(24, b - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
            title = f"{video} {task['kind']} ID {task['track_id']} frame {task['frame']}"
            cv2.putText(canvas, title, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, title, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                        (255, 255, 255), 2, cv2.LINE_AA)
            output_image = OUTPUT / f"{video}_{task['kind']}_{task['track_id']}_f{task['frame']:04}.jpg"
            cv2.imwrite(str(output_image), cv2.resize(canvas, (1280, 720)),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            outputs.append({
                **task,
                "yoloe_full_frame": full_rows,
                "yoloe_target_crop": crop_rows,
                "matches": matched,
                "image": output_image.name,
            })
        print(video, len(video_tasks), "frames checked", flush=True)

    report = {
        "model": str(WEIGHTS.name),
        "prompts": PROMPTS,
        "imgsz": IMAGE_SIZE,
        "confidence": CONFIDENCE,
        "interpretation": "independent-model agreement only; not proof a box is a real person or a false positive",
        "samples": outputs,
    }
    (OUTPUT / "yoloe_person_alias_checks_v95.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote", OUTPUT / "yoloe_person_alias_checks_v95.json", flush=True)


if __name__ == "__main__":
    main()

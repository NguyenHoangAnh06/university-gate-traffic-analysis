#!/usr/bin/env python3
"""Compute per-video micro precision/recall/F1 for the saved YOLO baselines."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / "data" / "final_v268_truck_bus_reviewed_25"
PREDICTIONS = PROJECT / "predictions" / "default_yolo_v8_v11_v26_m_reviewed_25"
REPORT = PROJECT / "reports" / "default_yolo_v8_v11_v26_m_reviewed_25"
MODEL_NAMES = ["yolov8m", "yolo11m", "yolo26m"]
CLASS_IDS = {"person": 0, "motorcycle": 1, "bicycle": 2, "car": 3, "bus": 4, "truck": 5}
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.50


def iou_xyxy(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-12)


def evaluate_video(model: str, video: str) -> dict:
    gt_path = DATASET / "labels" / "roi" / f"{video}.jsonl"
    pred_path = PREDICTIONS / model / f"{video}.jsonl"
    totals = {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0, "frames": 0}

    with gt_path.open(encoding="utf-8") as gt_stream, pred_path.open(encoding="utf-8") as pred_stream:
        for gt_line, pred_line in zip(gt_stream, pred_stream, strict=True):
            gt_record, pred_record = json.loads(gt_line), json.loads(pred_line)
            frame_index = int(gt_record["frame_idx"])
            if int(pred_record["frame_idx"]) != frame_index or pred_record["video_id"] != video:
                raise RuntimeError(f"Frame order mismatch for {model}/{video}:{frame_index}")

            gt_by_class: dict[int, list[list[float]]] = defaultdict(list)
            pred_by_class: dict[int, list[dict]] = defaultdict(list)
            for detection in gt_record["detections"]:
                class_id = CLASS_IDS[detection["class"]]
                gt_by_class[class_id].append([float(value) for value in detection["xyxy"]])
            for detection in pred_record["detections"]:
                if float(detection["conf"]) >= CONF_THRESHOLD:
                    pred_by_class[int(detection["class_id"])].append(detection)

            for class_id in CLASS_IDS.values():
                gt_boxes = gt_by_class.get(class_id, [])
                predictions = sorted(pred_by_class.get(class_id, []), key=lambda item: float(item["conf"]), reverse=True)
                matched: set[int] = set()
                for detection in predictions:
                    box = [float(value) for value in detection["xyxy"]]
                    best_iou, best_index = 0.0, -1
                    for gt_index, gt_box in enumerate(gt_boxes):
                        if gt_index in matched:
                            continue
                        overlap = iou_xyxy(box, gt_box)
                        if overlap > best_iou:
                            best_iou, best_index = overlap, gt_index
                    if best_iou >= IOU_THRESHOLD:
                        matched.add(best_index)
                tp = len(matched)
                totals["tp"] += tp
                totals["fp"] += sum(len(items) for key, items in pred_by_class.items() if key == class_id) - tp
                totals["fn"] += len(gt_boxes) - tp
                totals["gt"] += len(gt_boxes)
                totals["pred"] += len(predictions)
            totals["frames"] += 1

    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"model": model, "video": video, **totals, "precision": precision, "recall": recall, "f1": f1}


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    manifest = json.loads((DATASET / "dataset_manifest.json").read_text(encoding="utf-8"))
    videos = manifest["videos_included"]
    existing_metrics = {item["model"]: item for item in json.loads((REPORT / "metrics.json").read_text(encoding="utf-8"))}
    results = []
    for model in MODEL_NAMES:
        for video in videos:
            result = evaluate_video(model, video)
            results.append(result)
            print(
                f"{model}/{video}: P={result['precision']:.4f} R={result['recall']:.4f} "
                f"F1={result['f1']:.4f} ({result['frames']} frames)",
                flush=True,
            )

    for model in MODEL_NAMES:
        model_results = [item for item in results if item["model"] == model]
        for key in ("tp", "fp", "fn", "gt", "pred", "frames"):
            calculated = sum(item[key] for item in model_results)
            expected = existing_metrics[model]["tp"] + existing_metrics[model]["fp"] if key == "pred" else existing_metrics[model].get(key)
            if expected is None or calculated != expected:
                raise RuntimeError(f"Per-video {key} sum mismatch for {model}: {calculated} != {expected}")

    REPORT.mkdir(parents=True, exist_ok=True)
    long_fields = ["model", "video", "frames", "precision", "recall", "f1", "tp", "fp", "fn", "gt", "pred"]
    write_csv(REPORT / "per_video_metrics.csv", long_fields, results)
    wide_rows = []
    for video in videos:
        row = {"video": video}
        for result in results:
            if result["video"] == video:
                model = result["model"]
                row[f"{model}_precision"] = result["precision"]
                row[f"{model}_recall"] = result["recall"]
                row[f"{model}_f1"] = result["f1"]
        wide_rows.append(row)
    wide_fields = ["video"] + [f"{model}_{metric}" for model in MODEL_NAMES for metric in ("precision", "recall", "f1")]
    write_csv(REPORT / "per_video_metrics_wide.csv", wide_fields, wide_rows)
    (REPORT / "per_video_metrics.json").write_text(json.dumps({"conf_threshold": CONF_THRESHOLD, "iou_threshold": IOU_THRESHOLD, "results": results}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved per-video metrics to {REPORT}", flush=True)


if __name__ == "__main__":
    main()

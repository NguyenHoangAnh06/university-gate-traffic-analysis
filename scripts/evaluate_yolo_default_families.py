#!/usr/bin/env python3
"""Run same-scale pretrained YOLOv8m, YOLO11m, and YOLO26m on the current reviewed release."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
DATASET = PROJECT / "data" / "final_v268_truck_bus_reviewed_25"
APP_LOCAL = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "CampusFlowMOT"
WEIGHTS_DIR = APP_LOCAL / "checkpoints"
PRED_ROOT = PROJECT / "predictions" / "default_yolo_v8_v11_v26_m_reviewed_25"
REPORT_DIR = PROJECT / "reports" / "default_yolo_v8_v11_v26_m_reviewed_25"
CLASSES = {0: "person", 1: "motorcycle", 2: "bicycle", 3: "car", 4: "bus", 5: "truck"}
COCO_TO_PROJECT = {0: 0, 1: 2, 2: 3, 3: 1, 5: 4, 7: 5}
MODEL_SPECS = [
    ("yolov8m", WEIGHTS_DIR / "yolov8m.pt"),
    ("yolo11m", WORKSPACE / "yolo11m.pt"),
    ("yolo26m", WORKSPACE / "yolo26m.pt"),
]
IMGSZ = 640
PRED_CONF = 0.001  # retain a broad score range for AP; report P/R/F1 at 0.25
DEFAULT_CONF = 0.25
NMS_IOU = 0.70
MAX_DET = 300
BATCH = 4
DEVICE = 0
IOU_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]

sys.path.insert(0, str(PROJECT / "scripts"))
from assemble_final_data_v268 import active_regions, roi_contains  # noqa: E402


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_name_map(names: dict | list | tuple) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    return {index: str(value) for index, value in enumerate(names)}


def iou_xyxy(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-12)


def average_precision_from_sorted_tp(true_positive: list[int], gt_count: int) -> float:
    """Compute 101-point AP from TP flags already ordered by descending score."""
    if gt_count == 0 or not true_positive:
        return 0.0
    import numpy as np

    tp_cumulative = np.cumsum(np.asarray(true_positive, dtype=np.int64))
    positions = np.arange(1, len(true_positive) + 1, dtype=np.float64)
    precision_envelope = np.maximum.accumulate((tp_cumulative / positions)[::-1])[::-1]
    total = 0.0
    for target_percent in range(101):
        required_tp = (gt_count * target_percent + 99) // 100
        index = int(np.searchsorted(tp_cumulative, required_tp, side="left"))
        if index < len(precision_envelope):
            total += float(precision_envelope[index])
    return total / 101


def evaluate_class(predictions: list[tuple[float, str, list[float]]], ground_truth: dict[str, list[list[float]]]) -> dict:
    gt_count = sum(len(boxes) for boxes in ground_truth.values())
    # Cache each prediction's overlaps against GT boxes in the same frame.
    overlaps: list[tuple[float, str, list[float]]] = []
    for score, frame_key, box in predictions:
        overlaps.append((score, frame_key, [iou_xyxy(box, gt) for gt in ground_truth.get(frame_key, [])]))
    order = sorted(range(len(overlaps)), key=lambda index: overlaps[index][0], reverse=True)
    ap_by_iou: dict[str, float] = {}
    counts_at_default: tuple[int, int, int] | None = None

    for threshold in IOU_THRESHOLDS:
        matched: dict[str, set[int]] = defaultdict(set)
        tp_flags = [0] * len(overlaps)
        for index in order:
            score, frame_key, ious = overlaps[index]
            available = [(iou, gt_index) for gt_index, iou in enumerate(ious) if gt_index not in matched[frame_key]]
            best_iou, best_index = max(available, default=(0.0, -1))
            if best_iou >= threshold:
                matched[frame_key].add(best_index)
                tp_flags[index] = 1
        ap_by_iou[f"{threshold:.2f}"] = average_precision_from_sorted_tp(
            [tp_flags[index] for index in order], gt_count
        )
        if threshold == 0.50:
            tp = sum(tp_flags[i] for i, item in enumerate(overlaps) if item[0] >= DEFAULT_CONF)
            pred_count = sum(item[0] >= DEFAULT_CONF for item in overlaps)
            fp = pred_count - tp
            fn = gt_count - tp
            counts_at_default = (tp, fp, fn)

    tp, fp, fn = counts_at_default or (0, 0, gt_count)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "gt": gt_count,
        "pred_at_conf_0_25": tp + fp,
        "tp_at_iou50_conf_0_25": tp,
        "fp_at_iou50_conf_0_25": fp,
        "fn_at_iou50_conf_0_25": fn,
        "precision_at_iou50_conf_0_25": precision,
        "recall_at_iou50_conf_0_25": recall,
        "f1_at_iou50_conf_0_25": f1,
        "ap50": ap_by_iou["0.50"],
        "ap50_95": sum(ap_by_iou.values()) / len(IOU_THRESHOLDS),
        "ap_by_iou": ap_by_iou,
    }


def evaluate_predictions(model_name: str, prediction_dir: Path, videos: list[str]) -> dict:
    per_class: dict[str, dict] = {}
    for project_class_id, class_name in CLASSES.items():
        gt_by_frame: dict[str, list[list[float]]] = defaultdict(list)
        predictions: list[tuple[float, str, list[float]]] = []
        for video in videos:
            gt_path = DATASET / "labels" / "roi" / f"{video}.jsonl"
            pred_path = prediction_dir / f"{video}.jsonl"
            with gt_path.open(encoding="utf-8") as gt_stream, pred_path.open(encoding="utf-8") as pred_stream:
                for gt_line, pred_line in zip(gt_stream, pred_stream, strict=True):
                    gt_record = json.loads(gt_line)
                    pred_record = json.loads(pred_line)
                    if gt_record["frame_idx"] != pred_record["frame_idx"]:
                        raise RuntimeError(f"Frame order mismatch during metrics: {video}:{gt_record['frame_idx']}")
                    key = f"{video}:{gt_record['frame_idx']}"
                    for detection in gt_record["detections"]:
                        if detection["class"] == class_name:
                            gt_by_frame[key].append(list(map(float, detection["xyxy"])))
                    for detection in pred_record["detections"]:
                        if detection["class_id"] == project_class_id:
                            predictions.append((float(detection["conf"]), key, list(map(float, detection["xyxy"]))))
        per_class[class_name] = evaluate_class(predictions, gt_by_frame)

    tp = sum(row["tp_at_iou50_conf_0_25"] for row in per_class.values())
    fp = sum(row["fp_at_iou50_conf_0_25"] for row in per_class.values())
    fn = sum(row["fn_at_iou50_conf_0_25"] for row in per_class.values())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    summary = {
        "model": model_name,
        "precision_micro_iou50_conf_0_25": precision,
        "recall_micro_iou50_conf_0_25": recall,
        "f1_micro_iou50_conf_0_25": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt": sum(row["gt"] for row in per_class.values()),
        "map50": sum(row["ap50"] for row in per_class.values()) / len(per_class),
        "map50_95": sum(row["ap50_95"] for row in per_class.values()) / len(per_class),
        "precision_macro_iou50_conf_0_25": sum(row["precision_at_iou50_conf_0_25"] for row in per_class.values()) / len(per_class),
        "recall_macro_iou50_conf_0_25": sum(row["recall_at_iou50_conf_0_25"] for row in per_class.values()) / len(per_class),
        "f1_macro_iou50_conf_0_25": sum(row["f1_at_iou50_conf_0_25"] for row in per_class.values()) / len(per_class),
        "per_class": per_class,
    }
    return summary


def main() -> None:
    from ultralytics import YOLO
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment; refusing a silent CPU benchmark")
    # cuda.is_available() can still be true when WDDM/driver refuses a context.
    # Probe a real allocation before creating output folders or downloading weights.
    probe = torch.empty((32, 32), device="cuda:0")
    torch.cuda.synchronize(0)
    del probe
    torch.cuda.empty_cache()
    if not DATASET.is_dir():
        raise FileNotFoundError(DATASET)
    dataset_manifest = json.loads((DATASET / "dataset_manifest.json").read_text(encoding="utf-8"))
    videos = dataset_manifest["videos_included"]
    roi_config = json.loads((DATASET / "roi_config.json").read_text(encoding="utf-8"))
    if PRED_ROOT.exists() or REPORT_DIR.exists():
        raise FileExistsError("Evaluation output already exists; refusing to overwrite")
    PRED_ROOT.mkdir(parents=True)
    REPORT_DIR.mkdir(parents=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "per_class").mkdir()

    run_config = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "reference": f"{DATASET.name} ROI pseudo-labels (not independently verified ground truth)",
        "dataset_frames": dataset_manifest["frames_total"],
        "videos": videos,
        "model_scale": "m",
        "imgsz": IMGSZ,
        "prediction_score_floor_for_ap": PRED_CONF,
        "default_operating_confidence_for_precision_recall_f1": DEFAULT_CONF,
        "iou_nms": NMS_IOU,
        "max_det": MAX_DET,
        "batch": BATCH,
        "device": "cuda:0",
        "half_precision": False,
        "coco_class_ids": sorted(COCO_TO_PROJECT),
        "class_mapping": {str(key): CLASSES[value] for key, value in COCO_TO_PROJECT.items()},
        "iou_metric_thresholds": IOU_THRESHOLDS,
        "ap_method": "101-point interpolated precision",
        "roi_rule": "filter predicted box centers with the same active-anchor ROI rule used to build labels/roi",
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }
    (REPORT_DIR / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    progress_path = REPORT_DIR / "progress.jsonl"

    import cv2  # noqa: F401  # verifies the installed OpenCV image reader

    summaries = []
    for model_name, weight_path in MODEL_SPECS:
        if not weight_path.exists() and model_name != "yolov8m":
            raise FileNotFoundError(weight_path)
        print(f"[{model_name}] loading checkpoint {weight_path}", flush=True)
        load_start = time.perf_counter()
        model = YOLO(str(weight_path))
        load_seconds = time.perf_counter() - load_start
        names = checkpoint_name_map(model.names)
        for coco_id in COCO_TO_PROJECT:
            expected = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}[coco_id]
            if names.get(coco_id) != expected:
                raise RuntimeError(f"{model_name}: unexpected COCO class {coco_id}: {names.get(coco_id)!r}")
        if not weight_path.exists():
            # Ultralytics may have resolved a relative model asset during load.
            discovered = Path("yolov8m.pt").resolve()
            if discovered.exists():
                weight_path.parent.mkdir(parents=True, exist_ok=True)
                discovered.replace(weight_path)
        weight_hash = file_sha256(weight_path)
        model_dir = PRED_ROOT / model_name
        model_dir.mkdir()
        torch.cuda.reset_peak_memory_stats(0)
        all_frames = raw_boxes = roi_boxes = 0
        inference_start = time.perf_counter()

        for video in videos:
            image_dir = DATASET / "frames" / video
            image_paths = sorted(image_dir.glob("*.jpg"))
            if not image_paths:
                raise FileNotFoundError(f"No frame images for {video}")
            output_path = model_dir / f"{video}.jsonl"
            temp_path = output_path.with_suffix(".jsonl.tmp")
            video_raw = video_roi = seen = 0
            video_start = time.perf_counter()
            with temp_path.open("w", encoding="utf-8", newline="\n") as output:
                result_stream = model.predict(
                    # A directory source makes Ultralytics decode frames lazily.
                    # Passing a Python list of every frame path makes some
                    # versions eagerly cache all decoded images in RAM.
                    source=str(image_dir),
                    stream=True,
                    imgsz=IMGSZ,
                    conf=PRED_CONF,
                    iou=NMS_IOU,
                    max_det=MAX_DET,
                    classes=sorted(COCO_TO_PROJECT),
                    device=DEVICE,
                    batch=BATCH,
                    workers=2,
                    verbose=False,
                    save=False,
                )
                for result in result_stream:
                    frame_index = int(Path(result.path).stem)
                    regions = active_regions(roi_config["videos"][video], frame_index)
                    detections = []
                    boxes = result.boxes
                    if boxes is not None and len(boxes):
                        coordinates = boxes.xyxy.detach().float().cpu().tolist()
                        scores = boxes.conf.detach().float().cpu().tolist()
                        coco_ids = boxes.cls.detach().int().cpu().tolist()
                        for box, score, coco_id in zip(coordinates, scores, coco_ids, strict=True):
                            project_class = COCO_TO_PROJECT.get(int(coco_id))
                            if project_class is None:
                                continue
                            video_raw += 1
                            detection = {
                                "class_id": project_class,
                                "class": CLASSES[project_class],
                                "conf": round(float(score), 6),
                                "xyxy": [round(float(value), 3) for value in box],
                            }
                            if roi_contains(detection, regions):
                                detections.append(detection)
                    video_roi += len(detections)
                    output.write(json.dumps({"video_id": video, "frame_idx": frame_index, "detections": detections}, separators=(",", ":")) + "\n")
                    seen += 1
                    if seen % 250 == 0:
                        print(f"[{model_name}] {video}: {seen}/{len(image_paths)} frames", flush=True)
            if seen != len(image_paths):
                raise RuntimeError(f"{model_name}/{video}: got {seen} frames from predictor, expected {len(image_paths)}")
            temp_path.replace(output_path)
            all_frames += seen
            raw_boxes += video_raw
            roi_boxes += video_roi
            elapsed = time.perf_counter() - video_start
            with progress_path.open("a", encoding="utf-8") as progress:
                progress.write(json.dumps({"model": model_name, "video": video, "frames": seen, "raw_boxes": video_raw, "roi_boxes": video_roi, "seconds": round(elapsed, 3)}) + "\n")
            print(f"[{model_name}] {video}: {seen} frames, {video_roi} ROI boxes, {elapsed/60:.1f} min", flush=True)

        inference_seconds = time.perf_counter() - inference_start
        peak_memory = int(torch.cuda.max_memory_allocated(0))
        prediction_summary = {
            "model": model_name,
            "weights": str(weight_path),
            "weights_sha256": weight_hash,
            "load_seconds": load_seconds,
            "inference_seconds": inference_seconds,
            "frames": all_frames,
            "raw_boxes_at_conf_floor": raw_boxes,
            "roi_boxes_at_conf_floor": roi_boxes,
            "images_per_second": all_frames / inference_seconds if inference_seconds else 0,
            "peak_gpu_memory_bytes": peak_memory,
        }
        (model_dir / "prediction_summary.json").write_text(json.dumps(prediction_summary, indent=2) + "\n", encoding="utf-8")
        print(f"[{model_name}] predictions complete: {all_frames} frames, {all_frames/inference_seconds:.1f} img/s; computing metrics", flush=True)
        summary = evaluate_predictions(model_name, model_dir, videos)
        summary.update({key: value for key, value in prediction_summary.items() if key not in {"model", "weights"}})
        summaries.append(summary)
        (REPORT_DIR / "per_class" / f"{model_name}.csv").write_text(
            "class,gt,pred_at_conf_0_25,tp_at_iou50_conf_0_25,fp_at_iou50_conf_0_25,fn_at_iou50_conf_0_25,precision_at_iou50_conf_0_25,recall_at_iou50_conf_0_25,f1_at_iou50_conf_0_25,ap50,ap50_95\n"
            + "".join(
                f"{class_name},{row['gt']},{row['pred_at_conf_0_25']},{row['tp_at_iou50_conf_0_25']},{row['fp_at_iou50_conf_0_25']},{row['fn_at_iou50_conf_0_25']},{row['precision_at_iou50_conf_0_25']:.8f},{row['recall_at_iou50_conf_0_25']:.8f},{row['f1_at_iou50_conf_0_25']:.8f},{row['ap50']:.8f},{row['ap50_95']:.8f}\n"
                for class_name, row in summary["per_class"].items()
            ), encoding="utf-8"
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    (REPORT_DIR / "metrics.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (REPORT_DIR / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["model", "precision_micro_iou50_conf_0_25", "recall_micro_iou50_conf_0_25", "f1_micro_iou50_conf_0_25", "map50", "map50_95", "tp", "fp", "fn", "gt", "images_per_second", "inference_seconds", "peak_gpu_memory_bytes"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({key: summary[key] for key in fields})
    (REPORT_DIR / "README.md").write_text(
        f"# Default pretrained YOLO baseline on {DATASET.name}\n\n"
        f"This is a full-frame inference comparison of same-scale COCO-pretrained YOLOv8m, YOLO11m, and YOLO26m on all 21,927 frames in the 11-video `{DATASET.name}` snapshot. Predictions and reference labels are filtered by box-center membership in the same saved ROI. The reference is the V268 pseudo-label plus editor draft, not independent ground truth; these scores measure agreement with that reference only.\n\n"
        "Inference uses imgsz 640, score floor 0.001 (so AP has a broad confidence range), NMS IoU 0.70, max_det 300, batch 4, CUDA FP32. Micro precision/recall/F1 use the default operating confidence 0.25 and IoU matching threshold 0.50. AP50 and mAP50:95 use the stored score range from 0.001 and 101-point interpolated precision; mAP averages the six current classes.\n\n"
        "Files: `summary.csv`, `metrics.json`, and `per_class/*.csv`; per-frame raw detection outputs are under `predictions/default_yolo_v8_v11_v26_m_20261207/`.\n",
        encoding="utf-8",
    )
    print(f"Saved metrics to {REPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()

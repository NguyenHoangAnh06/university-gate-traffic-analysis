#!/usr/bin/env python3
"""Create pre-Gold YOLO proposal files for the five pilot clips only.

These predictions are unverified annotation suggestions. They must not be
imported as Gold or shown during a blind annotation pass.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_CLASS = {
    "person": 0,
    "pedestrian": 0,
    "motorcycle": 1,
    "motorbike": 1,
    "car": 2,
    "bus": 3,
    "truck": 4,
}
OUT_OF_SCOPE_CLASSES = {"bicycle", "bike"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_name(value: Any) -> str:
    return str(value).strip().lower().replace(" ", "_")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yolo11n.pt", help="Pretrained Ultralytics checkpoint; downloads if absent")
    parser.add_argument("--run-id", default="draft-yolo11n-pilot-20261116")
    parser.add_argument("--conf", type=float, default=0.10, help="Low candidate floor; not a GT threshold")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if not 0 < args.conf < 1 or args.imgsz < 32:
        parser.error("--conf must be in (0,1) and --imgsz >= 32")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.run_id):
        parser.error("--run-id may contain only letters, digits, underscore, and hyphen")

    try:
        import ultralytics
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install the pinned annotation runtime before generating proposals") from exc

    project_dir = Path(__file__).resolve().parents[1]
    segments = read_csv(project_dir / "data/gold_segments.csv")
    mappings = read_csv(project_dir / "data/gold_frame_mapping.csv")
    if len(segments) != 5 or len({row["site_id"] for row in read_csv(project_dir / "data/manifest.csv")}) != 5:
        raise RuntimeError("Draft proposals are limited to the five-site pilot in this script")

    map_by_segment: dict[str, list[dict[str, str]]] = {}
    for segment in segments:
        segment_id = segment["segment_id"]
        rows = sorted(
            (row for row in mappings if row["segment_id"] == segment_id),
            key=lambda row: int(row["clip_frame_idx"]),
        )
        expected = round((int(segment["end_ms"]) - int(segment["start_ms"])) * float(segment["benchmark_fps"]) / 1000)
        if len(rows) != expected or [int(row["clip_frame_idx"]) for row in rows] != list(range(expected)):
            raise RuntimeError(f"Pilot mapping is incomplete or non-contiguous for {segment_id}")
        clip_path = project_dir / "review/cvat_import" / f"{segment_id}.mp4"
        if not clip_path.is_file():
            raise RuntimeError(f"Missing prepared pilot clip: {clip_path}")
        map_by_segment[segment_id] = rows

    output_root = project_dir / "predictions/draft_yolo_pilot" / args.run_id
    output_root.mkdir(parents=True, exist_ok=False)
    mapping_path = project_dir / "data/gold_frame_mapping.csv"
    metadata: dict[str, Any] = {
        "status": "running",
        "stage": "pre_gold_draft_proposals",
        "run_id": args.run_id,
        "scope": "five_pilot_segments_only",
        "data_role": "external_test_only",
        "ground_truth": False,
        "purpose": "unverified human-review suggestions only; not for training, checkpoint selection, threshold tuning, or Gold scoring",
        "blind_gold_warning": "Do not import these proposals into a blind annotation pass.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "weights_requested": args.weights,
        "conf_candidate_floor": args.conf,
        "imgsz": args.imgsz,
        "device": args.device,
        "ultralytics_version": ultralytics.__version__,
        "frame_mapping_path": mapping_path.relative_to(project_dir).as_posix(),
        "frame_mapping_sha256": sha256(mapping_path),
        "model_class_names": {},
        "sampling_fps_by_segment": {},
        "clip_sha256_by_segment": {},
        "frames": 0,
        "detections": 0,
        "detections_by_raw_class": {},
    }

    try:
        model = YOLO(args.weights)
        names = model.names
        name_map = {int(key): normalized_name(value) for key, value in names.items()} if isinstance(names, dict) else {
            index: normalized_name(value) for index, value in enumerate(names)
        }
        target_ids = sorted(
            raw_id for raw_id, name in name_map.items()
            if name in PROJECT_CLASS or name in OUT_OF_SCOPE_CLASSES
        )
        missing = {"person", "motorcycle", "car", "bus", "truck"} - set(name_map.values())
        if missing:
            raise RuntimeError(f"Checkpoint is missing required COCO classes: {sorted(missing)}")
        metadata["model_class_names"] = {str(key): value for key, value in name_map.items()}
        metadata["raw_class_ids_used"] = target_ids
        checkpoint_path = Path(getattr(model, "ckpt_path", None) or args.weights).expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = (Path.cwd() / checkpoint_path).resolve()
        metadata["weights_path"] = str(checkpoint_path)
        if checkpoint_path.is_file():
            metadata["weights_sha256"] = sha256(checkpoint_path)

        class_counts: Counter[str] = Counter()
        for segment in segments:
            segment_id = segment["segment_id"]
            clip_path = project_dir / "review/cvat_import" / f"{segment_id}.mp4"
            rows = map_by_segment[segment_id]
            metadata["sampling_fps_by_segment"][segment_id] = float(segment["benchmark_fps"])
            metadata["clip_sha256_by_segment"][segment_id] = sha256(clip_path)
            output_path = output_root / f"{segment_id}.jsonl"
            frame_count = 0
            detection_count = 0
            with output_path.open("x", encoding="utf-8", newline="\n") as stream_out:
                results = model.predict(
                    source=str(clip_path),
                    stream=True,
                    conf=args.conf,
                    imgsz=args.imgsz,
                    device=args.device,
                    classes=target_ids,
                    verbose=False,
                    save=False,
                )
                for frame_index, result in enumerate(results):
                    if frame_index >= len(rows):
                        raise RuntimeError(f"Decoder produced too many frames for {segment_id}")
                    mapped = rows[frame_index]
                    detections: list[dict[str, Any]] = []
                    boxes = result.boxes
                    if boxes is not None and len(boxes):
                        xyxy = boxes.xyxy.cpu().tolist()
                        confidences = boxes.conf.cpu().tolist()
                        raw_ids = boxes.cls.cpu().tolist()
                        for bbox, confidence, raw_id_value in zip(xyxy, confidences, raw_ids):
                            raw_id = int(raw_id_value)
                            raw_name = name_map[raw_id]
                            detections.append(
                                {
                                    "raw_class_id": raw_id,
                                    "raw_class_name": raw_name,
                                    "project_class_id": PROJECT_CLASS.get(raw_name),
                                    "out_of_scope_candidate": raw_name in OUT_OF_SCOPE_CLASSES,
                                    "confidence": float(confidence),
                                    "bbox_xyxy": [round(float(value), 3) for value in bbox],
                                    "track_id": None,
                                    "annotation_status": "auto_candidate",
                                    "source": ["ultralytics_yolo11n_pretrained"],
                                }
                            )
                            class_counts[raw_name] += 1
                    row = {
                        "video_id": mapped["video_id"],
                        "segment_id": segment_id,
                        "frame_idx": int(mapped["clip_frame_idx"]),
                        "frame_timestamp_ms": float(mapped["clip_timestamp_ms"]),
                        "target_timestamp_ms": float(mapped["target_source_timestamp_ms"]),
                        "source_frame_idx": int(mapped["source_frame_idx"]),
                        "source_pts_ms": float(mapped["source_pts_ms"]),
                        "detections": detections,
                    }
                    stream_out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    frame_count += 1
                    detection_count += len(detections)
            if frame_count != len(rows):
                raise RuntimeError(f"Decoded {frame_count}/{len(rows)} frames for {segment_id}")
            metadata["frames"] += frame_count
            metadata["detections"] += detection_count
            metadata["detections_by_raw_class"] = dict(sorted(class_counts.items()))
            metadata["updated_utc"] = datetime.now(timezone.utc).isoformat()
            (output_root / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            print(f"{segment_id}: {frame_count} frames, {detection_count} proposals")

        metadata["status"] = "complete"
        metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
        (output_root / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote pre-Gold proposals to {output_root}")
        return 0
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        (output_root / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())

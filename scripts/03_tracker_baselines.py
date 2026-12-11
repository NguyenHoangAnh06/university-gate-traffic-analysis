#!/usr/bin/env python3
"""Run annotation-only BoT-SORT or ByteTrack proposals after blind Gold freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from proposal_media import build_video_inputs, source_mapping, verify_frozen_pilot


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Local pretrained checkpoint; no implicit download")
    parser.add_argument("--tracker", choices=["botsort", "bytetrack"], required=True)
    parser.add_argument("--run-id", required=True, help="Audit label for this annotation-only run")
    parser.add_argument("--scope", choices=["pilot", "full"], required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe", required=True)
    parser.add_argument("--fps", type=float, help="Required for full scope; must match its frame map")
    parser.add_argument("--mapping-label", help="Frame-map directory label, e.g. candidate or a frozen version")
    parser.add_argument("--conf", type=float, default=0.10, help="Low proposal floor; never a GT acceptance rule")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if not 0 < args.conf < 1 or args.imgsz < 32:
        parser.error("--conf must be in (0,1) and --imgsz >= 32")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.run_id):
        parser.error("--run-id may contain only letters, digits, underscore, and hyphen")
    if args.scope == "full" and (args.fps is None or args.mapping_label is None):
        parser.error("full scope requires explicit --fps and --mapping-label matching a prepared frame map")
    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        parser.error(f"Checkpoint must already exist locally: {weights}")

    try:
        import ultralytics
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Ultralytics is missing from the annotation environment") from exc

    project_dir = Path(__file__).resolve().parents[1]
    verify_frozen_pilot(project_dir)
    tracker_config = Path(ultralytics.__file__).resolve().parent / "cfg/trackers" / f"{args.tracker}.yaml"
    if not tracker_config.is_file():
        raise SystemExit(f"Ultralytics tracker config is missing: {tracker_config}")
    run_root = project_dir / f"predictions/tracker_{args.tracker}" / f"{args.run_id}-{args.scope}"
    if run_root.exists():
        raise SystemExit(f"Refusing to overwrite proposal run: {run_root}")
    run_root.mkdir(parents=True, exist_ok=False)
    metadata_path = run_root / "run.json"
    metadata: dict[str, Any] = {
        "status": "running",
        "run_id": args.run_id,
        "scope": args.scope,
        "data_role": "external_test_only",
        "purpose": "human-review proposals only; never research-model training, checkpoint selection, or threshold tuning",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "weights_path": str(weights),
        "weights_sha256": sha256(weights),
        "tracker": args.tracker,
        "tracker_config_path": str(tracker_config),
        "tracker_config_sha256": sha256(tracker_config),
        "conf_candidate_floor": args.conf,
        "imgsz": args.imgsz,
        "device": args.device,
        "ultralytics_version": ultralytics.__version__,
        "sampling_fps_by_sequence": {},
        "frame_mapping_by_sequence": {},
        "frames": 0,
        "track_rows": 0,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    try:
        with tempfile.TemporaryDirectory(prefix="campusflow_tracker_frames_") as temp_name:
            inputs = build_video_inputs(
                project_dir,
                args.scope,
                args.ffmpeg,
                args.ffprobe,
                Path(temp_name),
                fps=args.fps,
                mapping_label=args.mapping_label,
            )
            for video_input in inputs:
                sequence_key = video_input.segment_id or video_input.video_id
                metadata["sampling_fps_by_sequence"][sequence_key] = video_input.sampling_fps
                metadata["frame_mapping_by_sequence"][sequence_key] = {
                    "path": video_input.mapping_path.relative_to(project_dir).as_posix(),
                    "sha256": video_input.mapping_sha256,
                }
                model = YOLO(str(weights))
                names = model.names
                metadata.setdefault(
                    "model_class_names",
                    {str(key): str(value) for key, value in names.items()} if isinstance(names, dict) else [str(value) for value in names],
                )
                stream = model.track(
                    source=str(video_input.video_path),
                    stream=True,
                    persist=False,
                    tracker=f"{args.tracker}.yaml",
                    conf=args.conf,
                    imgsz=args.imgsz,
                    device=args.device,
                    verbose=False,
                    save=False,
                )
                rows: list[dict[str, Any]] = []
                for position, result in enumerate(stream):
                    mapped = source_mapping(video_input, position)
                    detections: list[dict[str, Any]] = []
                    boxes = result.boxes
                    if boxes is not None and len(boxes):
                        xyxy = boxes.xyxy.cpu().tolist()
                        confidences = boxes.conf.cpu().tolist()
                        raw_ids = boxes.cls.cpu().tolist()
                        track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
                        for bbox, confidence, raw_id_value, track_id in zip(xyxy, confidences, raw_ids, track_ids):
                            raw_id = int(raw_id_value)
                            label_value = names.get(raw_id, str(raw_id)) if isinstance(names, dict) else names[raw_id]
                            label = str(label_value).strip().lower().replace(" ", "_")
                            detections.append(
                                {
                                    "raw_class_id": raw_id,
                                    "raw_class_name": label,
                                    "project_class_id": PROJECT_CLASS.get(label),
                                    "out_of_scope_candidate": label in OUT_OF_SCOPE_CLASSES,
                                    "track_id": int(track_id) if track_id is not None else None,
                                    "confidence": float(confidence),
                                    "bbox_xyxy": [round(float(value), 3) for value in bbox],
                                    "annotation_status": "auto_candidate",
                                    "source": ["ultralytics_yolo", args.tracker],
                                }
                            )
                    rows.append({**mapped, "detections": detections})
                if len(rows) != len(video_input.mappings):
                    raise RuntimeError(
                        f"Tracker decoded {len(rows)} frames for {video_input.video_id}; "
                        f"mapping has {len(video_input.mappings)}"
                    )
                output_path = run_root / f"{video_input.segment_id or video_input.video_id}.jsonl"
                with output_path.open("x", encoding="utf-8", newline="\n") as stream_out:
                    for row in rows:
                        stream_out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                track_count = sum(len(row["detections"]) for row in rows)
                metadata["frames"] += len(rows)
                metadata["track_rows"] += track_count
                print(f"{video_input.video_id} ({args.tracker}): {len(rows)} frames, {track_count} candidate boxes")
                metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        metadata["status"] = "complete"
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        raise

    metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.tracker} annotation proposals to {run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

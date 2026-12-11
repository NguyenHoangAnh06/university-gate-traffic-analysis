#!/usr/bin/env python3
"""Generate unverified high-resolution YOLO and tracker proposals for one short clip.

The proposals are for human review only. They are not ground truth and must not
be used for research-model training, checkpoint selection, threshold tuning, or
benchmark scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--clip", type=Path, default=Path("review/cvat_import/ptit_001_pilot.mp4"))
    parser.add_argument("--frame-map", type=Path, default=Path(
        "predictions/draft_yolo_pilot/draft-yolo11n-pilot-20261116/ptit_001_pilot.jsonl"
    ))
    parser.add_argument("--weights", type=Path, default=Path.home() / "AppData/Local/CampusFlow-Annotation/yolo11n.pt")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.run_id):
        parser.error("--run-id may contain only letters, digits, underscore, and hyphen")
    if args.frames < 1 or args.batch < 1 or args.imgsz < 32 or not 0 < args.conf < 1:
        parser.error("frames and batch must be positive, imgsz >= 32, and conf in (0,1)")

    project_dir = Path(__file__).resolve().parents[1]
    clip_path = (project_dir / args.clip).resolve()
    map_path = (project_dir / args.frame_map).resolve()
    weights_path = args.weights.expanduser().resolve()
    for path in (clip_path, map_path, weights_path):
        if not path.is_file():
            raise SystemExit(f"Required input is missing: {path}")

    run_root = project_dir / "predictions/draft_shortclip_methods" / args.run_id
    preview_root = project_dir / "review/shortclip_proposal_previews" / args.run_id
    if run_root.exists() or preview_root.exists():
        raise SystemExit(f"Refusing to overwrite an existing run: {run_root}")
    run_root.mkdir(parents=True, exist_ok=False)
    preview_root.mkdir(parents=True, exist_ok=False)
    raw_preview_root = preview_root / "raw_frames"
    raw_preview_root.mkdir()

    maps = [json.loads(line) for line in map_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(maps) < args.frames:
        raise RuntimeError(f"Frame map has only {len(maps)} rows; need {args.frames}")
    maps = maps[: args.frames]
    if [int(row["frame_idx"]) for row in maps] != list(range(args.frames)):
        raise RuntimeError("Selected frame map is not contiguous from frame zero")

    capture = cv2.VideoCapture(str(clip_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open pilot clip: {clip_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    for _ in range(args.frames):
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"Pilot clip ended after {len(frames)}/{args.frames} frames")
        frames.append(frame)
    capture.release()
    if width != 480 or height != 854:
        raise RuntimeError(f"Unexpected clip dimensions {width}x{height}; expected 480x854")

    try:
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg
        from ultralytics.trackers import BOTSORT, BYTETracker
    except ImportError as exc:
        raise SystemExit("Ultralytics is missing from the annotation environment") from exc

    sys.path.insert(0, str(project_dir / "scripts"))
    from draft_full_video_proposals import detection_records, ids_from_tracker, make_tracker, with_tracker_ids, write_preview_sheet

    model = YOLO(str(weights_path))
    names = model.names
    name_map = (
        {int(key): str(value).strip().lower().replace(" ", "_") for key, value in names.items()}
        if isinstance(names, dict)
        else {index: str(value).strip().lower().replace(" ", "_") for index, value in enumerate(names)}
    )
    target_names = {"person", "bicycle", "motorcycle", "car", "bus", "truck"}
    missing = {"person", "motorcycle", "car", "bus", "truck"} - set(name_map.values())
    if missing:
        raise RuntimeError(f"Checkpoint is missing required COCO classes: {sorted(missing)}")
    target_ids = sorted(class_id for class_id, name in name_map.items() if name in target_names)
    trackers = {
        "botsort": make_tracker("botsort", Path(ultralytics.__file__).resolve().parent, get_cfg, {"botsort": BOTSORT}, args.fps),
        "bytetrack": make_tracker("bytetrack", Path(ultralytics.__file__).resolve().parent, get_cfg, {"bytetrack": BYTETracker}, args.fps),
    }
    detections_by_method: dict[str, list[list[dict[str, Any]]]] = {
        method: [] for method in ("yolo_only", "botsort", "bytetrack")
    }
    preview_frames = {int(round(value)) for value in np.linspace(0, args.frames - 1, min(10, args.frames))}
    previews: dict[int, dict[str, Any]] = {}
    processed = 0
    target_class_counts: Counter[str] = Counter()

    for start in range(0, args.frames, args.batch):
        batch_frames = frames[start : start + args.batch]
        results = model.predict(
            source=batch_frames,
            stream=True,
            conf=args.conf,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            classes=target_ids,
            verbose=False,
            save=False,
        )
        for result in results:
            position = processed
            if position >= args.frames:
                raise RuntimeError("Detector returned more results than requested")
            raw = result.boxes.cpu().numpy() if result.boxes is not None else np.empty((0, 6), dtype=np.float32)
            base = detection_records(result, name_map)
            tracked_by_method: dict[str, dict[int, int]] = {}
            for method, tracker in trackers.items():
                tracked_by_method[method] = ids_from_tracker(tracker.update(raw, result.orig_img))
            current = {
                "yolo_only": base,
                "botsort": with_tracker_ids(base, tracked_by_method["botsort"], "botsort"),
                "bytetrack": with_tracker_ids(base, tracked_by_method["bytetrack"], "bytetrack"),
            }
            for method, boxes in current.items():
                detections_by_method[method].append(boxes)
            for detection in base:
                target_class_counts[detection["raw_class_name"]] += 1
            if position in preview_frames:
                image_name = f"ptit_001_frame_{position:03d}.jpg"
                image_path = raw_preview_root / image_name
                if not cv2.imwrite(str(image_path), result.orig_img, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                    raise RuntimeError(f"Could not save preview image: {image_path}")
                previews[position] = {
                    "frame_idx": int(maps[position]["frame_idx"]),
                    "timestamp_ms": float(maps[position]["source_pts_ms"]),
                    "image_path": str(image_path),
                    **current,
                }
            processed += 1
            if processed % 25 == 0 or processed == args.frames:
                print(f"ptit_001 active segment: {processed}/{args.frames} frames", flush=True)
    if processed != args.frames:
        raise RuntimeError(f"Detector returned {processed}/{args.frames} frames")

    track_ids: dict[str, set[int]] = {"botsort": set(), "bytetrack": set()}
    for method in ("yolo_only", "botsort", "bytetrack"):
        out_path = run_root / f"{method}.jsonl"
        with out_path.open("x", encoding="utf-8", newline="\n") as stream:
            for index, boxes in enumerate(detections_by_method[method]):
                row = dict(maps[index])
                row["detections"] = boxes
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                if method in track_ids:
                    track_ids[method].update(int(box["track_id"]) for box in boxes if box.get("track_id") is not None)

    preview_path = preview_root / "ptit_001_comparison.jpg"
    write_preview_sheet("ptit_001 (active 10s segment)", previews, preview_path, args.fps)
    gallery = preview_root / "index.html"
    gallery.write_text(
        "<!doctype html><html lang='vi'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>PTIT 10s proposal review {args.run_id}</title><style>body{{font:16px Segoe UI,Arial;background:#111827;color:#f3f4f6;margin:24px}}"
        "main{max-width:1500px;margin:auto}img{width:100%;height:auto}.warn{color:#fbbf24}</style><main>"
        f"<h1>PTIT 10 giây — đề xuất pseudo-label ({args.run_id})</h1>"
        "<p class='warn'>Chưa xác minh; không phải ground truth. Các nhãn chỉ dùng để hỗ trợ review.</p>"
        "<p>Ba cột dùng chung YOLO boxes: YOLO only, YOLO + BoT-SORT, YOLO + ByteTrack. 10 frame đại diện, từ frame 0 đến 99.</p>"
        f"<img src='{preview_path.name}' alt='Comparison of proposals'>"
        "<p>100 frame JSONL được lưu trong thư mục run cạnh báo cáo này.</p></main></html>",
        encoding="utf-8",
    )

    trackers_root = Path(ultralytics.__file__).resolve().parent / "cfg/trackers"
    metadata = {
        "status": "complete",
        "run_id": args.run_id,
        "stage": "pre_gold_shortclip_human_review_proposals",
        "scope": "ptit_001 frames 0-99 at 10 FPS; active CVAT job 6",
        "data_role": "external_test_only",
        "ground_truth": False,
        "purpose": "unverified proposals for human review only; not for training, checkpoint selection, threshold tuning, or benchmark scoring",
        "video_path": str(clip_path),
        "video_sha256": sha256(clip_path),
        "frame_map_path": str(map_path.relative_to(project_dir)),
        "frame_map_sha256": sha256(map_path),
        "frames": args.frames,
        "sampling_fps": args.fps,
        "source_clip_fps": source_fps,
        "frame_width": width,
        "frame_height": height,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "conf_candidate_floor": args.conf,
        "device": args.device,
        "weights_path": str(weights_path),
        "weights_sha256": sha256(weights_path),
        "ultralytics_version": ultralytics.__version__,
        "model_class_names": {str(key): value for key, value in name_map.items()},
        "methods": ["yolo_only", "yolo_plus_botsort", "yolo_plus_bytetrack"],
        "tracker_config_sha256": {
            method: sha256(trackers_root / f"{method}.yaml") for method in ("botsort", "bytetrack")
        },
        "tracker_overrides": {"track_buffer_seconds": 3, "botsort_gmc_method": "none (fixed camera)"},
        "detection_count": int(sum(target_class_counts.values())),
        "detection_counts_by_raw_class": dict(target_class_counts),
        "unique_track_ids": {method: len(values) for method, values in track_ids.items()},
        "outputs": {method: f"{method}.jsonl" for method in detections_by_method},
        "review_gallery": str(gallery.relative_to(project_dir)),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_root / "run.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote 100-frame proposal run: {run_root}")
    print(f"Review preview: {gallery}")
    print(json.dumps({"detections": metadata["detection_count"], "classes": metadata["detection_counts_by_raw_class"], "tracks": metadata["unique_track_ids"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

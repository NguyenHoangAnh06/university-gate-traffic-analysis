#!/usr/bin/env python3
"""Generate unverified full-duration detector, crop, and tracker proposals.

This is a separate pre-Gold visual review tool. It intentionally does not call
the frozen-Gold gate used by the official post-Gold tracker workflow. Outputs
must remain external-test-only pseudo-labels and must never be used for
research-model training, model/checkpoint selection, threshold tuning, or Gold
scoring.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from proposal_media import VideoInput, source_mapping


PROJECT_CLASS = {
    "pedestrian": 0,
    "motorcycle": 1,
    "motorbike": 1,
    "car": 2,
    "bus": 3,
    "truck": 4,
}
OUT_OF_SCOPE_CLASSES = {"bicycle", "bike"}
CANDIDATE_CLASS_NAMES = {"person", *PROJECT_CLASS.keys(), *OUT_OF_SCOPE_CLASSES}
TRACKER_NAMES = ("tracktrack", "botsort", "bytetrack")
OUTPUT_METHODS = ("yolo_only", "yolo_plus_tiles", *TRACKER_NAMES)
CLASS_COLORS = {
    "pedestrian": (0, 220, 255),
    "motorcycle": (255, 160, 0),
    "car": (255, 70, 210),
    "bus": (50, 150, 255),
    "truck": (255, 80, 70),
    "bicycle": (170, 170, 170),
    "bike": (170, 170, 170),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def build_raw_video_inputs(
    project_dir: Path,
    manifest: list[dict[str, str]],
    map_fps: float,
    mapping_label: str,
    frame_stride: int,
) -> list[VideoInput]:
    """Validate the candidate full-duration maps without transcoding whole videos."""
    if not math.isfinite(map_fps) or map_fps <= 0:
        raise RuntimeError("Full-video proposal generation requires a positive FPS")
    if frame_stride < 1:
        raise RuntimeError("Frame stride must be a positive integer")
    mapping_root = project_dir / "data/frame_mapping_sampled" / mapping_label
    workspace_root = project_dir.parent
    inputs: list[VideoInput] = []
    for video in manifest:
        video_id = video["video_id"]
        mapping_path = mapping_root / f"{video_id}.csv"
        if not mapping_path.is_file():
            raise RuntimeError(f"Missing candidate frame map: {mapping_path}")
        rows = read_csv(mapping_path)
        if not rows or [int(row["canonical_frame_index"]) for row in rows] != list(range(len(rows))):
            raise RuntimeError(f"Frame map is missing or non-contiguous for {video_id}")
        for row in rows:
            expected_timestamp = int(row["canonical_frame_index"]) * 1000 / map_fps
            if abs(float(row["timestamp_ms"]) - expected_timestamp) > 0.01:
                raise RuntimeError(f"Frame map {mapping_path} does not match requested {map_fps:g} FPS")
        source_path = workspace_root / Path(video["source_path"])
        if not source_path.is_file():
            raise RuntimeError(f"Source video is missing: {source_path}")
        selected_rows = rows[::frame_stride]
        inputs.append(VideoInput(video_id, None, source_path, selected_rows, map_fps / frame_stride, mapping_path, sha256(mapping_path)))
    return inputs


def read_exact_frame(pipe: Any, byte_count: int) -> bytes | None:
    chunks: list[bytes] = []
    received = 0
    while received < byte_count:
        chunk = pipe.read(byte_count - received)
        if not chunk:
            if not received:
                return None
            raise RuntimeError(f"FFmpeg ended mid-frame ({received}/{byte_count} bytes)")
        chunks.append(chunk)
        received += len(chunk)
    return b"".join(chunks)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def make_tracker(name: str, ultralytics_root: Path, get_cfg: Any, tracker_types: dict[str, Any], sampling_fps: float) -> Any:
    config_path = ultralytics_root / "cfg" / "trackers" / f"{name}.yaml"
    if not config_path.is_file():
        raise RuntimeError(f"Ultralytics tracker config is missing: {config_path}")
    config = get_cfg(str(config_path))
    config.track_buffer = max(1, round(3 * sampling_fps))
    if name in {"tracktrack", "botsort"}:
        config.gmc_method = "none"  # Every source camera is fixed; skip per-frame motion compensation.
    return tracker_types[name](config)


def detection_records(
    result: Any,
    name_map: dict[int, str],
    detector_source: str,
    offset: tuple[int, int] = (0, 0),
    frame_shape: tuple[int, int] | None = None,
    layer: str = "full_frame",
) -> list[dict[str, Any]]:
    boxes = result.boxes
    detections: list[dict[str, Any]] = []
    if boxes is None or not len(boxes):
        return detections
    xyxy = boxes.xyxy.cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    raw_ids = boxes.cls.cpu().tolist()
    ox, oy = offset
    frame_h, frame_w = frame_shape or result.orig_shape
    for bbox, confidence, raw_id_value in zip(xyxy, confidences, raw_ids):
        raw_id = int(raw_id_value)
        raw_name = name_map[raw_id]
        x1, y1, x2, y2 = map(float, bbox)
        x1, x2 = max(0.0, min(float(frame_w), x1 + ox)), max(0.0, min(float(frame_w), x2 + ox))
        y1, y2 = max(0.0, min(float(frame_h), y1 + oy)), max(0.0, min(float(frame_h), y2 + oy))
        detections.append(
            {
                "raw_class_id": raw_id,
                "raw_class_name": raw_name,
                # COCO person detections may be riders; leave that decision to a reviewer.
                "project_class_id": PROJECT_CLASS.get(raw_name),
                "out_of_scope_candidate": raw_name in OUT_OF_SCOPE_CLASSES,
                "track_id": None,
                "confidence": round(float(confidence), 6),
                "bbox_xyxy": [round(value, 3) for value in (x1, y1, x2, y2)],
                "annotation_status": "auto_candidate",
                "human_class_review_required": raw_name == "person",
                "quality_flags": ["pedestrian_vs_vehicle_rider_requires_human_review"] if raw_name == "person" else [],
                "proposal_layer": layer,
                "source": [detector_source, layer],
            }
        )
    return detections


def box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-9)


def square_crop_jobs(frame: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """Return two overlapping square crops along the long axis for small-object recall."""
    height, width = frame.shape[:2]
    side = min(height, width)
    if side < 320 or max(height, width) <= side:
        return []
    if width > height:
        origins = sorted({0, width - side})
        return [(x0, 0, frame[:, x0 : x0 + side].copy()) for x0 in origins]
    origins = sorted({0, height - side})
    return [(0, y0, frame[y0 : y0 + side, :].copy()) for y0 in origins]


def add_tile_supplements(
    full_frame: list[dict[str, Any]],
    tile_rows: list[dict[str, Any]],
    match_iou: float = 0.40,
) -> list[dict[str, Any]]:
    """Keep full-frame boxes primary and add unmatched high-resolution candidates separately."""
    fused = [dict(row) for row in full_frame]
    supplements: list[dict[str, Any]] = []
    for row in sorted(tile_rows, key=lambda item: float(item["confidence"]), reverse=True):
        matches = [
            candidate for candidate in fused
            if candidate["raw_class_name"] == row["raw_class_name"]
            and box_iou(candidate["bbox_xyxy"], row["bbox_xyxy"]) >= match_iou
        ]
        if matches:
            best = max(matches, key=lambda candidate: box_iou(candidate["bbox_xyxy"], row["bbox_xyxy"]))
            best["tile_supported"] = True
            best["tile_support_confidence"] = max(
                float(best.get("tile_support_confidence", 0.0)), float(row["confidence"])
            )
            if "high_resolution_crop" not in best["source"]:
                best["source"].append("high_resolution_crop")
            continue
        if any(
            candidate["raw_class_name"] == row["raw_class_name"]
            and box_iou(candidate["bbox_xyxy"], row["bbox_xyxy"]) >= match_iou
            for candidate in supplements
        ):
            continue
        row = dict(row)
        row["proposal_layer"] = "tile_supplement"
        row["quality_flags"] = list(row.get("quality_flags", [])) + ["tile_only_candidate_requires_review"]
        supplements.append(row)
    return fused + supplements


def ids_from_tracker(tracks: np.ndarray) -> dict[int, int]:
    """Map Ultralytics tracker output's detection index to its tracker ID."""
    result: dict[int, int] = {}
    if tracks is None or not len(tracks):
        return result
    for row in tracks:
        det_index = int(row[-1])
        track_id = int(row[4])
        result[det_index] = track_id
    return result


def with_tracker_ids(detections: list[dict[str, Any]], tracked: dict[int, int], tracker_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, detection in enumerate(detections):
        row = dict(detection)
        row["track_id"] = tracked.get(index)
        row["source"] = [*detection.get("source", []), tracker_name]
        rows.append(row)
    return rows


def choose_preview_frames(frame_count: int, wanted: int = 8) -> set[int]:
    if frame_count <= wanted:
        return set(range(frame_count))
    return {int(round(value)) for value in np.linspace(0, frame_count - 1, wanted)}


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(str(candidate), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_tile(raw_bgr: np.ndarray, detections: list[dict[str, Any]], title: str) -> Image.Image:
    tile_w, tile_h, title_h = 640, 360, 30
    height, width = raw_bgr.shape[:2]
    rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    scale = min(tile_w / width, tile_h / height)
    draw_w, draw_h = max(1, int(width * scale)), max(1, int(height * scale))
    image = image.resize((draw_w, draw_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (tile_w, tile_h + title_h), (20, 24, 30))
    x_offset, y_offset = (tile_w - draw_w) // 2, title_h + (tile_h - draw_h) // 2
    canvas.paste(image, (x_offset, y_offset))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(15)
    label_font = load_font(12)
    draw.text((8, 6), title, fill=(245, 245, 245), font=title_font)
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        box = (
            x_offset + int(x1 * scale),
            y_offset + int(y1 * scale),
            x_offset + int(x2 * scale),
            y_offset + int(y2 * scale),
        )
        color = CLASS_COLORS.get(detection["raw_class_name"], (240, 240, 240))
        draw.rectangle(box, outline=color, width=2)
        track_id = detection.get("track_id")
        suffix = f" #{track_id}" if track_id is not None else ""
        label = f"{detection['raw_class_name']}{suffix} {detection['confidence']:.2f}"
        text_y = max(title_h, box[1] - 16)
        draw.rectangle((box[0], text_y, box[0] + min(250, len(label) * 8 + 6), text_y + 17), fill=(18, 18, 18))
        draw.text((box[0] + 3, text_y), label, fill=color, font=label_font)
    return canvas


def write_preview_sheet(
    video_id: str,
    previews: dict[int, dict[str, Any]],
    output_path: Path,
    sampling_fps: float,
) -> None:
    methods = list(OUTPUT_METHODS)
    ordered = sorted(previews.values(), key=lambda row: row["frame_idx"])
    if not ordered:
        return
    columns, rows = len(methods), len(ordered)
    cell_w, cell_h = 640, 390
    top = 42
    sheet = Image.new("RGB", (columns * cell_w, top + rows * cell_h), (10, 12, 16))
    draw = ImageDraw.Draw(sheet)
    header_font = load_font(22)
    draw.text((12, 8), f"{video_id}: proposals sampled at {sampling_fps:g} FPS ({len(ordered)} spread-out review frames)", fill="white", font=header_font)
    for row_idx, sample in enumerate(ordered):
        raw = cv2.imread(str(sample["image_path"]))
        if raw is None:
            continue
        for col_idx, method in enumerate(methods):
            title = f"{method} | frame {sample['frame_idx']} | {sample['timestamp_ms'] / 1000:.1f}s"
            tile = draw_tile(raw, sample[method], title)
            x = col_idx * cell_w
            y = top + row_idx * cell_h
            sheet.paste(tile, (x, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="JPEG", quality=91, optimize=True)


def write_gallery(path: Path, run_id: str, previews: list[dict[str, str]], run_root: Path) -> None:
    items = []
    for item in previews:
        relative_image = Path(item["image"]).as_posix()
        items.append(
            f"<section><h2>{item['video_id']}</h2><p>Sample frames compare YOLO full frame, high-resolution crop supplements, TrackTrack, BoT-SORT, and ByteTrack.</p>"
            f"<a href=\"{relative_image}\"><img loading=\"lazy\" src=\"{relative_image}\" alt=\"{item['video_id']} proposal preview\"></a></section>"
        )
    body = "\n".join(items)
    html = f"""<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CampusFlow proposal review — {run_id}</title>
<style>body{{font:16px Segoe UI,Arial,sans-serif;background:#111827;color:#f3f4f6;margin:24px}}header{{max-width:1400px;margin:auto}}section{{max-width:1400px;margin:30px auto;padding:18px;background:#1f2937;border-radius:10px}}img{{width:100%;height:auto}}a{{color:#93c5fd}}.warn{{color:#fbbf24}}</style>
<header><h1>Review sơ bộ pseudo-label — {run_id}</h1><p class="warn">Đây là gợi ý chưa xác minh, lấy từ video test ngoài miền; không phải ground truth, không dùng huấn luyện, chọn checkpoint hoặc chỉnh ngưỡng.</p><p>Ba cột mỗi frame: YOLO boxes/classes, YOLO + BoT-SORT IDs, YOLO + ByteTrack IDs. Mỗi video có 8 frame rải trên toàn thời lượng; dữ liệu proposal đầy đủ vẫn nằm trong thư mục run.</p><p>Run output: <code>{run_root.as_posix()}</code></p></header>{body}</html>"""
    path.write_text(html, encoding="utf-8")


def summarize_existing_video(
    project_dir: Path,
    run_root: Path,
    preview_root: Path,
    video_input: VideoInput,
    sampling_fps: float,
) -> tuple[dict[str, Any], Path] | None:
    """Validate and summarize a fully written video so an interrupted run can resume."""
    video_id = video_input.video_id
    expected = len(video_input.mappings)
    sample_frames = choose_preview_frames(expected)
    per_method_counts: dict[str, Counter[str]] = {name: Counter() for name in OUTPUT_METHODS}
    per_method_total: Counter[str] = Counter()
    track_ids: dict[str, set[int]] = {name: set() for name in TRACKER_NAMES}
    previews: dict[int, dict[str, Any]] = {}

    for method in OUTPUT_METHODS:
        path = run_root / method / f"{video_id}.jsonl"
        if not path.is_file():
            return None
        count = 0
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if count >= expected:
                    return None
                mapping = video_input.mappings[count]
                if (
                    int(row.get("frame_idx", -1)) != int(mapping["canonical_frame_index"])
                    or int(row.get("source_frame_idx", -1)) != int(mapping["source_frame_idx"])
                ):
                    return None
                detections = row.get("detections", [])
                per_method_total[method] += len(detections)
                for detection in detections:
                    per_method_counts[method][detection["raw_class_name"]] += 1
                    track_id = detection.get("track_id")
                    if method in track_ids and track_id is not None:
                        track_ids[method].add(int(track_id))
                if count in sample_frames:
                    preview = previews.setdefault(
                        count,
                        {
                            "frame_idx": int(row["frame_idx"]),
                            "timestamp_ms": float(row["frame_timestamp_ms"]),
                        },
                    )
                    preview[method] = detections
                count += 1
        if count != expected:
            return None

    for position, preview in previews.items():
        image_path = preview_root / "raw_frames" / f"{video_id}_frame_{position:05d}.jpg"
        if not image_path.is_file():
            return None
        preview["image_path"] = str(image_path)

    preview_path = preview_root / f"{video_id}_comparison.jpg"
    write_preview_sheet(video_id, previews, preview_path, sampling_fps)
    details = {
        "source_path": next(row["source_path"] for row in read_csv(project_dir / "data/manifest.csv") if row["video_id"] == video_id),
        "source_sha256": next(row["source_sha256"] for row in read_csv(project_dir / "data/manifest.csv") if row["video_id"] == video_id),
        "frame_mapping_path": video_input.mapping_path.relative_to(project_dir).as_posix(),
        "frame_mapping_sha256": video_input.mapping_sha256,
        "frames": expected,
        "duration_seconds_at_sampling_fps": expected / sampling_fps,
        "detections_by_method": dict(per_method_total),
        "class_counts_by_method": {method: dict(counter) for method, counter in per_method_counts.items()},
        "unique_tracker_ids": {method: len(ids) for method, ids in track_ids.items()},
        "preview": preview_path.relative_to(project_dir).as_posix(),
    }
    return details, preview_path


def accumulate_video_summary(metadata: dict[str, Any], video_id: str, details: dict[str, Any]) -> None:
    metadata["video_details"][video_id] = details
    metadata["videos_completed"] += 1
    metadata["frames_processed"] += int(details["frames"])
    for method in OUTPUT_METHODS:
        metadata["detections_by_method"][method] += int(details["detections_by_method"].get(method, 0))
        total_classes = Counter(metadata["class_counts_by_method"][method])
        total_classes.update(details["class_counts_by_method"].get(method, {}))
        metadata["class_counts_by_method"][method] = dict(total_classes)
    for method in TRACKER_NAMES:
        metadata["unique_tracks_by_method"][method] += int(details["unique_tracker_ids"].get(method, 0))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Local pretrained checkpoint; never downloads implicitly")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe", required=True)
    parser.add_argument("--fps", type=float, required=True, help="Must match the existing full-duration frame map")
    parser.add_argument("--mapping-label", required=True, help="Existing candidate frame-map folder name")
    parser.add_argument("--frame-stride", type=int, default=1, help="Use every Nth row from the full-duration candidate map")
    parser.add_argument("--conf", type=float, default=0.10, help="Proposal floor only; not a GT acceptance threshold")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4, help="Number of sampled frames per GPU prediction batch")
    parser.add_argument("--device", default="0")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run after validating existing per-video outputs")
    args = parser.parse_args()
    if not 0 < args.conf < 1 or args.imgsz < 32 or args.frame_stride < 1 or args.batch < 1:
        parser.error("--conf must be in (0,1) and --imgsz >= 32")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.run_id):
        parser.error("--run-id may contain only letters, digits, underscore, and hyphen")
    weights = args.weights.expanduser().resolve()
    ffmpeg = str(Path(args.ffmpeg).expanduser().resolve())
    ffprobe = str(Path(args.ffprobe).expanduser().resolve())
    if not weights.is_file():
        parser.error(f"Checkpoint must already exist locally: {weights}")
    if not Path(ffmpeg).is_file() or not Path(ffprobe).is_file():
        parser.error("Both FFmpeg and FFprobe must already exist at the supplied paths")

    try:
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg
        from ultralytics.data.loaders import LoadPilAndNumpy, SourceTypes
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers import BOTSORT, BYTETracker, TRACKTRACK
    except ImportError as exc:
        raise SystemExit("Ultralytics is missing from the annotation environment") from exc

    project_dir = Path(__file__).resolve().parents[1]
    workspace_root = project_dir.parent
    manifest = read_csv(project_dir / "data/manifest.csv")
    if len(manifest) != 13 or len({row["video_id"] for row in manifest}) != 13:
        raise RuntimeError(f"Expected 13 distinct source videos, found {len(manifest)}")

    run_root = project_dir / "predictions/draft_full_video_methods" / args.run_id
    preview_root = project_dir / "review/full_video_proposal_previews" / args.run_id
    metadata_path = run_root / "run.json"
    previous_metadata: dict[str, Any] | None = None
    if run_root.exists() or preview_root.exists():
        if not args.resume:
            raise SystemExit(f"Refusing to overwrite an existing run or preview: {run_root}")
        if not run_root.is_dir() or not preview_root.is_dir() or not metadata_path.is_file():
            raise SystemExit("Cannot resume: both run/preview directories and run.json must exist")
        previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if previous_metadata.get("run_id") != args.run_id:
            raise SystemExit("Cannot resume a different run id")
        expected_resume = {
            "weights_sha256": sha256(weights),
            "frame_map_fps": args.fps,
            "frame_stride": args.frame_stride,
            "mapping_label": args.mapping_label,
            "conf_candidate_floor": args.conf,
            "imgsz": args.imgsz,
            "device": args.device,
        }
        mismatches = {
            key: (previous_metadata.get(key), value)
            for key, value in expected_resume.items()
            if previous_metadata.get(key) != value
        }
        if mismatches:
            raise SystemExit(f"Cannot resume because run settings differ: {mismatches}")
    else:
        run_root.mkdir(parents=True, exist_ok=False)
    for method in OUTPUT_METHODS:
        (run_root / method).mkdir(exist_ok=True)
    preview_root.mkdir(parents=True, exist_ok=True)
    for method in OUTPUT_METHODS:
        if not (run_root / method).is_dir():
            raise RuntimeError(f"Missing method output folder: {run_root / method}")
    raw_preview_root = preview_root / "raw_frames"
    raw_preview_root.mkdir(exist_ok=True)

    tracker_root = Path(ultralytics.__file__).resolve().parent

    class RawFrameBatchLoader(LoadPilAndNumpy):
        """Feed FFmpeg-selected frames to one persistent Ultralytics stream."""

        def __init__(self, pipe: Any, width: int, height: int, total_frames: int, batch_size: int, video_id: str):
            self.pipe = pipe
            self.width = width
            self.height = height
            self.frame_bytes = width * height * 3
            self.total_frames = total_frames
            self.batch_size = batch_size
            self.video_id = video_id
            self.count = 0
            self.bs = batch_size
            self.mode = "image"
            self.source_type = SourceTypes(from_img=True)

        def __len__(self) -> int:
            return math.ceil(self.total_frames / self.batch_size)

        def __iter__(self):
            self.count = 0
            return self

        def __next__(self):
            if self.count >= self.total_frames:
                raise StopIteration
            batch_count = min(self.batch_size, self.total_frames - self.count)
            start = self.count
            images: list[np.ndarray] = []
            for _ in range(batch_count):
                raw = read_exact_frame(self.pipe, self.frame_bytes)
                if raw is None:
                    raise RuntimeError(f"FFmpeg ended after {self.count}/{self.total_frames} frames for {self.video_id}")
                images.append(np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3).copy())
                self.count += 1
            paths = [f"{self.video_id}_sample_{position:06d}.jpg" for position in range(start, self.count)]
            return paths, images, [""] * len(images)

    tracker_config_paths = {
        name: tracker_root / "cfg" / "trackers" / f"{name}.yaml"
        for name in TRACKER_NAMES
    }
    metadata: dict[str, Any] = {
        "status": "running",
        "stage": "pre_gold_full_duration_visual_proposals",
        "run_id": args.run_id,
        "scope": "all_13_videos_full_timeline_sampled_at_candidate_fps",
        "data_role": "external_test_only",
        "ground_truth": False,
        "purpose": "unverified visual-review suggestions only; never training, checkpoint selection, threshold tuning, or Gold scoring",
        "warning": "Full-video pseudo-labels were generated at the user's request before Gold sign-off; this is not a blind Gold set and must not be reported as verified GT.",
        "frame_map_fps": args.fps,
        "sampling_fps": args.fps / args.frame_stride,
        "frame_stride": args.frame_stride,
        "mapping_label": args.mapping_label,
        "conf_candidate_floor": args.conf,
        "imgsz": args.imgsz,
        "device": args.device,
        "weights_path": str(weights),
        "weights_sha256": sha256(weights),
        "ultralytics_version": ultralytics.__version__,
        "model_class_names": {},
        "methods": ["yolo_only", "yolo_plus_tiles", "yolo_plus_tracktrack", "yolo_plus_botsort", "yolo_plus_bytetrack"],
        "proposal_directory": run_root.relative_to(project_dir).as_posix(),
        "preview_gallery": preview_root.relative_to(project_dir).as_posix() + "/index.html",
        "tracker_config_sha256": {name: sha256(path) for name, path in tracker_config_paths.items()},
        "tracker_overrides": {
            "track_buffer_seconds": 3,
            "camera_motion_compensation": "disabled; source cameras are fixed",
        },
        "preprocessing": "Candidate PTS map subsampled by frame_stride; FFmpeg CUDA decode and HDR-to-BT.709 tone mapping for source files marked HDR; source files unchanged",
        "precision": "FP16",
        "detector_strategy": "YOLO26m pretrained; full-frame proposals plus two overlapping square crops along the long image axis per sampled frame; unmatched crop detections remain marked as tile-only review candidates",
        "videos_completed": 0,
        "frames_processed": 0,
        "detections_by_method": {name: 0 for name in OUTPUT_METHODS},
        "class_counts_by_method": {name: {} for name in OUTPUT_METHODS},
        "unique_tracks_by_method": {name: 0 for name in TRACKER_NAMES},
        "video_details": {},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    prior_elapsed_seconds = float((previous_metadata or {}).get("elapsed_seconds", 0.0))
    if previous_metadata is not None:
        metadata = previous_metadata
        metadata.update(
            {
                "status": "running",
                "videos_completed": 0,
                "frames_processed": 0,
                "detections_by_method": {name: 0 for name in OUTPUT_METHODS},
                "class_counts_by_method": {name: {} for name in OUTPUT_METHODS},
                "unique_tracks_by_method": {name: 0 for name in TRACKER_NAMES},
                "video_details": {},
                "resume_started_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        metadata.pop("error", None)
    metadata["elapsed_seconds"] = prior_elapsed_seconds
    write_json_atomic(metadata_path, metadata)
    review_previews: list[dict[str, str]] = []
    started = time.monotonic()

    try:
        model = YOLO(str(weights))
        names = model.names
        name_map = {int(key): str(value).strip().lower().replace(" ", "_") for key, value in names.items()} if isinstance(names, dict) else {
            index: str(value).strip().lower().replace(" ", "_") for index, value in enumerate(names)
        }
        missing = {"person", "motorcycle", "car", "bus", "truck"} - set(name_map.values())
        if missing:
            raise RuntimeError(f"Checkpoint is missing required COCO classes: {sorted(missing)}")
        target_ids = sorted(raw_id for raw_id, name in name_map.items() if name in CANDIDATE_CLASS_NAMES)
        metadata["model_class_names"] = {str(key): value for key, value in name_map.items()}
        metadata["raw_class_ids_used"] = target_ids
        metadata["detector_source"] = f"ultralytics_{weights.stem}_pretrained"
        metadata["model_class_filter_includes_out_of_scope_candidates"] = sorted(OUT_OF_SCOPE_CLASSES)
        write_json_atomic(metadata_path, metadata)

        sampling_fps = args.fps / args.frame_stride
        inputs = build_raw_video_inputs(project_dir, manifest, args.fps, args.mapping_label, args.frame_stride)
        if {video.video_id for video in inputs} != {row["video_id"] for row in manifest}:
            raise RuntimeError("Prepared sampled inputs do not cover exactly the 13 manifest videos")

        for video_input in inputs:
                video_id = video_input.video_id
                sequence_manifest = next(row for row in manifest if row["video_id"] == video_id)
                sample_frames = choose_preview_frames(len(video_input.mappings))
                previews: dict[int, dict[str, Any]] = {}
                per_method_counts: dict[str, Counter[str]] = {name: Counter() for name in OUTPUT_METHODS}
                per_method_total = Counter()
                track_ids: dict[str, set[int]] = {name: set() for name in TRACKER_NAMES}

                if args.resume:
                    recovered = summarize_existing_video(project_dir, run_root, preview_root, video_input, sampling_fps)
                    if recovered is not None:
                        details, preview_path = recovered
                        accumulate_video_summary(metadata, video_id, details)
                        review_previews.append({"video_id": video_id, "image": preview_path.name})
                        metadata["elapsed_seconds"] = round(prior_elapsed_seconds + time.monotonic() - started, 1)
                        write_json_atomic(metadata_path, metadata)
                        print(f"{video_id}: existing outputs validated; skipping detector", flush=True)
                        continue

                    # Incomplete per-video streams are assistant-owned. Remove only
                    # those partial files and sampled preview frames, then recompute.
                    for method in OUTPUT_METHODS:
                        partial_path = run_root / method / f"{video_id}.jsonl"
                        if partial_path.exists():
                            partial_path.unlink()
                    for position in sample_frames:
                        partial_image = raw_preview_root / f"{video_id}_frame_{position:05d}.jpg"
                        if partial_image.exists():
                            partial_image.unlink()

                output_streams = {
                    method: (run_root / method / f"{video_id}.jsonl").open("x", encoding="utf-8", newline="\n")
                    for method in OUTPUT_METHODS
                }
                trackers = {
                    "tracktrack": make_tracker("tracktrack", tracker_root, get_cfg, {"tracktrack": TRACKTRACK}, sampling_fps),
                    "botsort": make_tracker("botsort", tracker_root, get_cfg, {"botsort": BOTSORT}, sampling_fps),
                    "bytetrack": make_tracker("bytetrack", tracker_root, get_cfg, {"bytetrack": BYTETracker}, sampling_fps),
                }
                frame_count = 0
                frame_w = int(sequence_manifest["width"])
                frame_h = int(sequence_manifest["height"])
                frame_bytes = frame_w * frame_h * 3
                filters = [f"fps={sampling_fps:g}:round=up:start_time=0"]
                if sequence_manifest.get("hdr_flag", "").lower() == "true":
                    filters.extend(
                        [
                            "zscale=t=linear:npl=100",
                            "tonemap=tonemap=hable",
                            "zscale=t=bt709:p=bt709:m=bt709:r=tv",
                        ]
                    )
                filters.append("format=bgr24")
                command = [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-hwaccel",
                    "cuda",
                    "-i",
                    str(video_input.video_path),
                    "-vf",
                    ",".join(filters),
                    # The canonical map can intentionally stop before FFmpeg's
                    # final round-up frame at a variable-duration boundary.
                    # Bound decoded output to the exact mapped row count.
                    "-frames:v",
                    str(len(video_input.mappings)),
                    "-an",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "pipe:1",
                ]
                decoder = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=frame_bytes * args.batch)
                try:
                    loader = RawFrameBatchLoader(
                        decoder.stdout,
                        frame_w,
                        frame_h,
                        len(video_input.mappings),
                        args.batch,
                        video_id,
                    )
                    for _, image_batch, _ in loader:
                        full_results = model.predict(
                            source=image_batch,
                            stream=False,
                            conf=args.conf,
                            imgsz=args.imgsz,
                            device=args.device,
                            half=True,
                            classes=target_ids,
                            max_det=600,
                            batch=args.batch,
                            verbose=False,
                            save=False,
                        )
                        tile_jobs: list[tuple[int, int, int, np.ndarray]] = []
                        for batch_idx, image in enumerate(image_batch):
                            tile_jobs.extend((batch_idx, x0, y0, crop) for x0, y0, crop in square_crop_jobs(image))
                        tile_rows_by_frame: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(image_batch))}
                        if tile_jobs:
                            tile_results = model.predict(
                                source=[job[3] for job in tile_jobs],
                                stream=False,
                                conf=args.conf,
                                imgsz=args.imgsz,
                                device=args.device,
                                half=True,
                                classes=target_ids,
                                max_det=600,
                                batch=args.batch,
                                verbose=False,
                                save=False,
                            )
                            for job, tile_result in zip(tile_jobs, tile_results):
                                batch_idx, x0, y0, _ = job
                                tile_rows_by_frame[batch_idx].extend(
                                    detection_records(
                                        tile_result,
                                        name_map,
                                        metadata["detector_source"],
                                        offset=(x0, y0),
                                        frame_shape=image_batch[batch_idx].shape[:2],
                                        layer="high_resolution_crop",
                                    )
                                )

                        if len(full_results) != len(image_batch):
                            raise RuntimeError(f"YOLO returned {len(full_results)}/{len(image_batch)} full-frame results for {video_id}")
                        for batch_idx, result in enumerate(full_results):
                            position = frame_count
                            mapped = source_mapping(video_input, position)
                            detections = detection_records(result, name_map, metadata["detector_source"])
                            fused_detections = add_tile_supplements(detections, tile_rows_by_frame[batch_idx])
                            tracker_input = np.asarray(
                                [
                                    [*row["bbox_xyxy"], row["confidence"], row["raw_class_id"]]
                                    for row in fused_detections
                                ],
                                dtype=np.float32,
                            ).reshape(-1, 6)
                            tracker_boxes = Boxes(tracker_input, result.orig_shape)
                            tracked_ids: dict[str, dict[int, int]] = {}
                            for method, tracker in trackers.items():
                                tracker_output = tracker.update(tracker_boxes, result.orig_img)
                                tracked_ids[method] = ids_from_tracker(tracker_output)
                                track_ids[method].update(tracked_ids[method].values())

                            method_detections = {"yolo_only": detections, "yolo_plus_tiles": fused_detections}
                            method_detections.update({
                                name: with_tracker_ids(fused_detections, tracked_ids[name], name)
                                for name in TRACKER_NAMES
                            })
                            row_base = {**mapped, "detections": []}
                            for method, method_boxes in method_detections.items():
                                row = {**row_base, "detections": method_boxes}
                                output_streams[method].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                                per_method_total[method] += len(method_boxes)
                                for detection in method_boxes:
                                    per_method_counts[method][detection["raw_class_name"]] += 1

                            if position in sample_frames:
                                image_name = f"{video_id}_frame_{position:05d}.jpg"
                                image_path = raw_preview_root / image_name
                                if not cv2.imwrite(str(image_path), result.orig_img, [cv2.IMWRITE_JPEG_QUALITY, 93]):
                                    raise RuntimeError(f"Could not write preview frame {image_path}")
                                previews[position] = {
                                    "frame_idx": mapped["frame_idx"],
                                    "timestamp_ms": mapped["frame_timestamp_ms"],
                                    "image_path": str(image_path),
                                    **method_detections,
                                }
                            frame_count += 1
                            if frame_count % 100 == 0:
                                for stream_out in output_streams.values():
                                    stream_out.flush()
                                print(f"{video_id}: {frame_count}/{len(video_input.mappings)} frames", flush=True)
                    if read_exact_frame(decoder.stdout, frame_bytes) is not None:
                        raise RuntimeError(f"FFmpeg produced more frames than the map for {video_id}")
                    return_code = decoder.wait()
                    if return_code:
                        raise RuntimeError(f"FFmpeg exited with code {return_code} for {video_id}")
                finally:
                    if decoder.poll() is None:
                        decoder.terminate()
                        decoder.wait(timeout=15)
                    decoder.stdout.close()
                    for stream_out in output_streams.values():
                        stream_out.close()

                if frame_count != len(video_input.mappings):
                    raise RuntimeError(f"Decoded {frame_count}/{len(video_input.mappings)} frames for {video_id}")
                preview_path = preview_root / f"{video_id}_comparison.jpg"
                write_preview_sheet(video_id, previews, preview_path, sampling_fps)
                review_previews.append(
                    {
                        "video_id": video_id,
                        "image": preview_path.name,
                    }
                )
                mapping_path = video_input.mapping_path
                video_details = {
                    "source_path": sequence_manifest["source_path"],
                    "source_sha256": sequence_manifest["source_sha256"],
                    "frame_mapping_path": mapping_path.relative_to(project_dir).as_posix(),
                    "frame_mapping_sha256": video_input.mapping_sha256,
                    "frames": frame_count,
                    "duration_seconds_at_sampling_fps": len(video_input.mappings) / sampling_fps,
                    "detections_by_method": dict(per_method_total),
                    "class_counts_by_method": {method: dict(counter) for method, counter in per_method_counts.items()},
                    "unique_tracker_ids": {method: len(ids) for method, ids in track_ids.items()},
                    "preview": preview_path.relative_to(project_dir).as_posix(),
                }
                accumulate_video_summary(metadata, video_id, video_details)
                metadata["elapsed_seconds"] = round(prior_elapsed_seconds + time.monotonic() - started, 1)
                write_json_atomic(metadata_path, metadata)
                print(
                    f"{video_id}: complete | {frame_count} frames | YOLO {per_method_total['yolo_only']} boxes | "
                    f"TrackTrack {len(track_ids['tracktrack'])} IDs | BoT-SORT {len(track_ids['botsort'])} IDs | "
                    f"ByteTrack {len(track_ids['bytetrack'])} IDs",
                    flush=True,
                )

        gallery_path = preview_root / "index.html"
        write_gallery(gallery_path, args.run_id, review_previews, run_root)
        metadata["status"] = "complete"
        metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["elapsed_seconds"] = round(prior_elapsed_seconds + time.monotonic() - started, 1)
        metadata["gallery_path"] = gallery_path.relative_to(project_dir).as_posix()
        write_json_atomic(metadata_path, metadata)
        print(f"Completed all {metadata['videos_completed']} videos / {metadata['frames_processed']} sampled frames", flush=True)
        print(f"Proposal files: {run_root}", flush=True)
        print(f"Review gallery: {gallery_path}", flush=True)
        return 0
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        metadata["elapsed_seconds"] = round(prior_elapsed_seconds + time.monotonic() - started, 1)
        write_json_atomic(metadata_path, metadata)
        raise


if __name__ == "__main__":
    raise SystemExit(main())

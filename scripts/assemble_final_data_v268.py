#!/usr/bin/env python3
"""Build a self-contained V268 draft dataset: sampled frames and full/ROI labels."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sqlite3
import subprocess
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
DATA = PROJECT / "data"
SOURCE_DIR = PROJECT / "review" / "tracker_all13" / "botsort_by_class_60_repaired_v268"
DRAFT_DB = PROJECT / "review" / "tracker_all13" / "label_editor_v268" / "draft" / "annotations.sqlite3"
ROI_PATH = PROJECT / "review" / "tracker_all13" / "roi_config_v268.json"
OUT = DATA / "final_v268"
ACTIVE_EXCLUDED = {"ptit_001", "ptit_002"}
CLASS_NAMES = ["person", "motorcycle", "bicycle", "car", "bus", "truck"]
CLASS_IDS = {name: index for index, name in enumerate(CLASS_NAMES)}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def area(poly: list[list[float]]) -> float:
    return abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))) / 2


def inside(x: float, y: float, poly: list[list[float]]) -> bool:
    hit = False
    for i, (cx, cy) in enumerate(poly):
        ax, ay = poly[i - 1]
        cross = (x - ax) * (cy - ay) - (y - ay) * (cx - ax)
        if abs(cross) < 1e-7 and min(ax, cx) <= x <= max(ax, cx) and min(ay, cy) <= y <= max(ay, cy):
            return True
        if (ay > y) != (cy > y) and x < (cx - ax) * (y - ay) / (cy - ay) + ax:
            hit = not hit
    return hit


def cross(a: list[float], b: list[float], c: list[float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def polygons_overlap(a: list[list[float]], b: list[list[float]]) -> bool:
    if any(inside(x, y, b) for x, y in a) or any(inside(x, y, a) for x, y in b):
        return True
    for i, p in enumerate(a):
        q = a[(i + 1) % len(a)]
        for j, r in enumerate(b):
            t = b[(j + 1) % len(b)]
            if cross(p, q, r) * cross(p, q, t) < 0 and cross(r, t, p) * cross(r, t, q) < 0:
                return True
    return False


def active_regions(roi_video: dict, frame_index: int) -> list[list[list[float]]]:
    segments = roi_video.get("segments")
    if not segments:
        if roi_video.get("polygons"):
            return roi_video["polygons"]
        if roi_video.get("xyxy"):
            x1, y1, x2, y2 = roi_video["xyxy"]
            return [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]
        return []
    segments = sorted(segments, key=lambda item: int(item["start_frame"]))
    previous_indexes = [i for i, item in enumerate(segments) if int(item["start_frame"]) <= frame_index]
    if not previous_indexes:
        return []
    index = previous_indexes[-1]
    previous = segments[index]["polygons"]
    if int(segments[index]["start_frame"]) == frame_index or index + 1 >= len(segments):
        return previous
    next_polygons = segments[index + 1]["polygons"]
    if any(polygons_overlap(a, b) for a in previous for b in next_polygons):
        return previous + next_polygons
    previous_area = sum(area(poly) for poly in previous)
    next_area = sum(area(poly) for poly in next_polygons)
    return next_polygons if next_area > previous_area else previous


def roi_contains(detection: dict, regions: list[list[list[float]]]) -> bool:
    x1, y1, x2, y2 = map(float, detection["xyxy"])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return not regions or any(inside(cx, cy, polygon) for polygon in regions)


def select_expression(indices: list[int]) -> str:
    """Compress source frame indices into short stride-3 select expressions."""
    if not indices or indices != sorted(set(indices)):
        raise ValueError("Source frame indices must be nonempty, unique, and sorted")
    clauses: list[str] = []
    start = last = indices[0]
    count = 1
    for current in indices[1:]:
        if current == last + 3:
            last = current
            count += 1
            continue
        if count >= 2:
            clauses.append(f"(between(n,{start},{last})*eq(mod(n-{start},3),0))")
        else:
            clauses.append(f"eq(n,{start})")
        start = last = current
        count = 1
    if count >= 2:
        clauses.append(f"(between(n,{start},{last})*eq(mod(n-{start},3),0))")
    else:
        clauses.append(f"eq(n,{start})")
    return "+".join(clauses)


def validate_detection(detection: dict, width: int, height: int) -> None:
    name = detection.get("class")
    if name not in CLASS_IDS:
        raise ValueError(f"Unexpected class {name!r}")
    box = detection.get("xyxy")
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError("Detection does not contain an xyxy box")
    x1, y1, x2, y2 = map(float, box)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid box {box!r} for {width}x{height}")
    conf = float(detection.get("conf", 0))
    if not math.isfinite(conf) or not 0 <= conf <= 1:
        raise ValueError(f"Invalid confidence {conf}")


def extract_frames(source: Path, rows: list[dict[str, str]], hdr: bool, destination: Path, scratch: Path) -> None:
    source_indices = [int(row["source_frame_idx"]) for row in rows]
    if source_indices != sorted(set(source_indices)):
        raise ValueError(f"Non-monotonic or repeated source indices for {source.name}")
    expression = select_expression(source_indices)
    vf = f"select='{expression}'"
    if hdr:
        vf += ",zscale=t=linear:npl=100,tonemap=tonemap=hable,zscale=t=bt709:p=bt709:m=bt709:r=tv"
    vf += ",scale='min(1920,iw)':-2,format=yuvj420p"
    scratch.mkdir(parents=True, exist_ok=False)
    output_pattern = scratch / "source_%06d.jpg"
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(source), "-an",
        "-vf", vf, "-fps_mode", "passthrough", "-q:v", "3", str(output_pattern),
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        raise RuntimeError(f"ffmpeg failed on {source.name}: {result.stderr[-2000:]}")
    produced = sorted(scratch.glob("source_*.jpg"))
    if len(produced) != len(rows):
        raise RuntimeError(f"{source.name}: extracted {len(produced)} frames; expected {len(rows)}")
    destination.mkdir(parents=True, exist_ok=True)
    for image, row in zip(produced, rows, strict=True):
        frame_index = int(row["canonical_frame_index"])
        image.replace(destination / f"{frame_index:06d}.jpg")
    shutil.rmtree(scratch)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {OUT}")
    manifest = load_csv(DATA / "manifest.csv")
    videos = [row for row in manifest if row["video_id"] not in ACTIVE_EXCLUDED]
    if len(videos) != 11:
        raise RuntimeError(f"Expected 11 ROI videos, found {len(videos)}")
    roi_config = json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))
    roi_videos = roi_config.get("videos", {})
    missing_roi = [row["video_id"] for row in videos if row["video_id"] not in roi_videos]
    if missing_roi:
        raise RuntimeError(f"Missing ROI for active videos: {missing_roi}")

    with sqlite3.connect(DRAFT_DB) as conn:
        patches = {
            (video_id, int(frame_index)): (json.loads(payload), updated_at)
            for video_id, frame_index, payload, updated_at in conn.execute(
                "SELECT video_id, frame_index, detections_json, updated_at FROM frame_patches"
            )
        }
    patch_counts = Counter(video_id for video_id, _ in patches)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    stage = Path(tempfile.mkdtemp(prefix=".final_v268_building_", dir=DATA))
    (stage / "frames").mkdir()
    (stage / "labels" / "full").mkdir(parents=True)
    (stage / "labels" / "roi").mkdir(parents=True)
    (stage / "labels" / "mot_roi").mkdir(parents=True)
    (stage / "labels" / "yolo_roi").mkdir(parents=True)
    (stage / "frame_mapping").mkdir()

    all_stats: dict[str, dict[str, int]] = {}
    mot_rows_total = yolo_boxes_total = full_boxes_total = roi_boxes_total = 0
    try:
        for video in videos:
            video_id = video["video_id"]
            print(f"[{video_id}] reading mapping and draft annotations", flush=True)
            mapping_path = DATA / "frame_mapping_sampled" / "candidate" / f"{video_id}.csv"
            rows = load_csv(mapping_path)
            if not rows or [int(row["canonical_frame_index"]) for row in rows] != list(range(len(rows))):
                raise RuntimeError(f"Invalid or discontinuous frame mapping for {video_id}")
            source = (WORKSPACE / video["source_path"]).resolve()
            if not source.is_file() or source.stat().st_size != int(video["source_size_bytes"]):
                raise FileNotFoundError(f"Raw source video missing or size changed: {source}")
            source_jsonl = SOURCE_DIR / f"{video_id}.jsonl"
            source_records = [json.loads(line) for line in source_jsonl.open(encoding="utf-8")]
            if len(source_records) != len(rows):
                raise RuntimeError(f"{video_id}: source labels {len(source_records)} != mapping frames {len(rows)}")
            for index, (record, mapping) in enumerate(zip(source_records, rows, strict=True)):
                if int(record["canonical_frame_index"]) != index or int(record["source_frame_idx"]) != int(mapping["source_frame_idx"]):
                    raise RuntimeError(f"Frame mapping mismatch at {video_id}:{index}")
                if abs(float(record["source_pts_ms"]) - float(mapping["source_pts_ms"])) > 1.0:
                    raise RuntimeError(f"Frame PTS mismatch at {video_id}:{index}")
                patch = patches.get((video_id, index))
                if patch:
                    record["detections"] = patch[0]
                    record["draft_patch_updated_at"] = patch[1]
                else:
                    record["draft_patch_updated_at"] = None
                record["draft_patch_applied"] = patch is not None

            width, height = int(video["width"]), int(video["height"])
            regions_by_frame = [active_regions(roi_videos[video_id], index) for index in range(len(rows))]
            full_path = stage / "labels" / "full" / f"{video_id}.jsonl"
            roi_path = stage / "labels" / "roi" / f"{video_id}.jsonl"
            mot_path = stage / "labels" / "mot_roi" / f"{video_id}.txt"
            yolo_dir = stage / "labels" / "yolo_roi" / video_id
            yolo_dir.mkdir()
            boxes_full = boxes_roi = mot_count = yolo_count = 0
            with full_path.open("w", encoding="utf-8", newline="\n") as full_out, roi_path.open("w", encoding="utf-8", newline="\n") as roi_out, mot_path.open("w", encoding="utf-8", newline="\n") as mot_out:
                for index, record in enumerate(source_records):
                    detections = record.get("detections", [])
                    for detection in detections:
                        validate_detection(detection, width, height)
                    regions = regions_by_frame[index]
                    roi_detections = [d for d in detections if roi_contains(d, regions)]
                    base = {
                        "video_id": video_id,
                        "frame_idx": index,
                        "width": width,
                        "height": height,
                        "detections": detections,
                        "draft_patch_applied": record["draft_patch_applied"],
                        "draft_patch_updated_at": record["draft_patch_updated_at"],
                    }
                    for key in ("timestamp_ms", "source_frame_idx", "source_pts_ms", "source_delta_ms"):
                        if key in record:
                            base[key] = record[key]
                    full_out.write(json.dumps(base, ensure_ascii=False, separators=(",", ":")) + "\n")
                    roi_record = dict(base)
                    roi_record["detections"] = roi_detections
                    roi_record["roi_polygon_count"] = len(regions)
                    roi_out.write(json.dumps(roi_record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    yolo_lines = []
                    for detection in roi_detections:
                        class_id = CLASS_IDS[detection["class"]]
                        x1, y1, x2, y2 = map(float, detection["xyxy"])
                        cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
                        bw, bh = (x2 - x1) / width, (y2 - y1) / height
                        yolo_lines.append(f"{class_id} {cx:.7f} {cy:.7f} {bw:.7f} {bh:.7f}")
                        if detection.get("track_id") is not None:
                            mot_out.write(
                                f"{index + 1},{detection['track_id']},{x1:.3f},{y1:.3f},{x2-x1:.3f},{y2-y1:.3f},1,{class_id},1.000,-1\n"
                            )
                            mot_count += 1
                    (yolo_dir / f"{index:06d}.txt").write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
                    boxes_full += len(detections)
                    boxes_roi += len(roi_detections)
                    yolo_count += len(roi_detections)

            (stage / "frame_mapping" / f"{video_id}.csv").write_bytes(mapping_path.read_bytes())
            frame_dir = stage / "frames" / video_id
            scratch = stage / ".extract" / video_id
            print(f"[{video_id}] extracting {len(rows)} exact source frames", flush=True)
            extract_frames(source, rows, video.get("hdr_flag", "").lower() == "true", frame_dir, scratch)
            all_stats[video_id] = {
                "frames": len(rows), "draft_patched_frames": patch_counts[video_id],
                "full_boxes": boxes_full, "roi_boxes": boxes_roi,
                "roi_mot_rows": mot_count, "roi_yolo_boxes": yolo_count,
            }
            full_boxes_total += boxes_full
            roi_boxes_total += boxes_roi
            mot_rows_total += mot_count
            yolo_boxes_total += yolo_count
            print(f"[{video_id}] done: {len(rows)} frames, {boxes_full} full boxes, {boxes_roi} ROI boxes", flush=True)

        (stage / "labels" / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
        with (stage / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(videos[0]))
            writer.writeheader()
            writer.writerows(videos)
        (stage / "roi_config.json").write_text(json.dumps({
            "source_version": 268,
            "coordinate_system": roi_config.get("coordinate_system"),
            "videos": {video["video_id"]: roi_videos[video["video_id"]] for video in videos},
            "roi_filter_rule": "bbox center inside active ROI; between anchors use union when polygons overlap, otherwise use the larger polygon set",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (stage / "dataset_manifest.json").write_text(json.dumps({
            "dataset": "CampusFlow-MOT final V268 draft snapshot",
            "created_at": timestamp,
            "label_state": "V268 pseudo-label source plus label_editor_v268 draft patches; not fully human-verified ground truth",
            "source_version": 268,
            "draft_patched_frames": len(patches),
            "benchmark_fps": 10,
            "videos_included": [video["video_id"] for video in videos],
            "videos_excluded": sorted(ACTIVE_EXCLUDED),
            "frames_total": sum(item["frames"] for item in all_stats.values()),
            "full_boxes_total": full_boxes_total,
            "roi_boxes_total": roi_boxes_total,
            "mot_roi_rows_total": mot_rows_total,
            "class_ids": CLASS_IDS,
            "source_video_hashes": {video["video_id"]: video["source_sha256"] for video in videos},
            "draft_database_sha256": sha256(DRAFT_DB),
            "per_video": all_stats,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (stage / "README.md").write_text(
            "# CampusFlow-MOT — final V268 data snapshot\n\n"
            "This folder contains 10 FPS frames and annotations for the 11 videos with saved ROIs. PTIT_001 and PTIT_002 are excluded. "
            "The images are extracted at the exact `source_frame_idx` in `frame_mapping/`; HDR sources use the same Hable-to-BT.709 tone mapping as the label editor.\n\n"
            "## Contents\n\n"
            "- `frames/<video_id>/<frame_idx>.jpg`: source-aligned frames.\n"
            "- `labels/full/<video_id>.jsonl`: all current detections, including those outside ROI.\n"
            "- `labels/roi/<video_id>.jsonl`: detections whose box center falls inside the active ROI. This follows the editor rule: overlapping anchor ROIs are unioned; otherwise the larger one is used between anchors.\n"
            "- `labels/mot_roi/<video_id>.txt`: MOT-style multi-class rows for ROI detections with a track ID.\n"
            "- `labels/yolo_roi/<video_id>/<frame_idx>.txt`: normalized YOLO boxes for ROI detections; class order is in `labels/classes.txt`.\n"
            "- `manifest.csv`, `frame_mapping/`, and `roi_config.json`: source metadata and exact frame/ROI mapping.\n\n"
            "## Snapshot and limits\n\n"
            "Labels are the V268 pseudo-label baseline plus the 4,895 saved editor frame patches captured when this package was built. They are not fully human-verified ground truth. `labels/full` is retained for traceability; use `labels/roi` for the current ROI-scoped review. Coordinates in JSONL and MOT are source pixels; YOLO coordinates are normalized. Person class names remain `person` in this snapshot.\n",
            encoding="utf-8",
        )

        # Confirm every mapped frame and every annotation record was written before publishing.
        for video in videos:
            video_id = video["video_id"]
            expected = all_stats[video_id]["frames"]
            found = len(list((stage / "frames" / video_id).glob("*.jpg")))
            if found != expected:
                raise RuntimeError(f"Final image count mismatch for {video_id}: {found} != {expected}")
            for flavor in ("full", "roi"):
                with (stage / "labels" / flavor / f"{video_id}.jsonl").open(encoding="utf-8") as stream:
                    if sum(1 for _ in stream) != expected:
                        raise RuntimeError(f"Final {flavor} label frame count mismatch for {video_id}")

        # Check several decoded images per video for valid JPEG data and expected dimensions.
        from PIL import Image
        for video in videos:
            video_id = video["video_id"]
            indexes = sorted({0, all_stats[video_id]["frames"] // 2, all_stats[video_id]["frames"] - 1})
            for index in indexes:
                with Image.open(stage / "frames" / video_id / f"{index:06d}.jpg") as image:
                    image.verify()
                with Image.open(stage / "frames" / video_id / f"{index:06d}.jpg") as image:
                    if image.size != (int(video["width"]), int(video["height"])):
                        raise RuntimeError(f"Unexpected image size for {video_id}:{index}: {image.size}")

        extract_root = stage / ".extract"
        if extract_root.exists() and not any(extract_root.iterdir()):
            extract_root.rmdir()
        stage.replace(OUT)
        total_bytes = sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())
        print(json.dumps({"output": str(OUT), "bytes": total_bytes, "frames": sum(x["frames"] for x in all_stats.values()), "full_boxes": full_boxes_total, "roi_boxes": roi_boxes_total, "mot_rows": mot_rows_total, "videos": all_stats}, ensure_ascii=False, indent=2), flush=True)
    except Exception:
        print(f"Build stopped; partial staging folder retained for safe inspection: {stage}", flush=True)
        raise


if __name__ == "__main__":
    main()

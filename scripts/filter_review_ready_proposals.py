#!/usr/bin/env python3
"""Build a conservative, review-ready layer from unverified detector/tracker proposals.

This is a fixed post-processing policy, not a model evaluation or a Gold-label
step. Raw proposals remain untouched. It suppresses weak isolated detections,
requires temporal support for weaker boxes, and keeps high-confidence
single-frame candidates for reviewer inspection.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw


# Fixed confidence policy for the pretrained COCO detector. A low-confidence
# box may still pass when it belongs to a persistent track or is supported by
# overlapping high-resolution crops.
TRACK_MEDIAN_FLOOR = {
    "person": 0.50,
    "motorcycle": 0.30,
    "car": 0.38,
    "bus": 0.45,
    "truck": 0.45,
    "bicycle": 0.45,
}
SINGLETON_FLOOR = {
    "person": 0.82,
    "motorcycle": 0.65,
    "car": 0.72,
    "bus": 0.78,
    "truck": 0.78,
    "bicycle": 0.80,
}
TILE_TRACK_MEDIAN_FLOOR = {
    "person": 0.30,
    "motorcycle": 0.20,
    "car": 0.25,
    "bus": 0.35,
    "truck": 0.35,
    "bicycle": 0.35,
}
PROJECT_CLASS_ID = {"person": None, "motorcycle": 1, "car": 2, "bus": 3, "truck": 4, "bicycle": None}
CVAT_LABEL = {
    "person": "person_candidate",
    "motorcycle": "motorcycle",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "bicycle": "bicycle_out_of_scope",
}
CLASS_COLORS = {
    "person": (0, 220, 255),
    "motorcycle": (255, 160, 0),
    "car": (255, 70, 210),
    "bus": (50, 150, 255),
    "truck": (255, 80, 70),
    "bicycle": (170, 170, 170),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def confidence_summary(track: list[tuple[int, dict[str, Any]]]) -> tuple[int, int, float, float]:
    frames = sorted({frame for frame, _ in track})
    max_run = current_run = 0
    previous = None
    for frame in frames:
        current_run = current_run + 1 if previous is not None and frame == previous + 1 else 1
        max_run = max(max_run, current_run)
        previous = frame
    scores = [float(row.get("confidence", 0.0)) for _, row in track]
    return len(frames), max_run, statistics.median(scores), max(scores, default=0.0)


def filter_video(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tracks: dict[tuple[Any, ...], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for row in rows:
        frame = int(row["frame_idx"])
        for index, detection in enumerate(row.get("detections", [])):
            track_id = detection.get("track_id")
            key = (detection.get("raw_class_name"), track_id) if track_id is not None else (
                detection.get("raw_class_name"), "untracked", frame, index
            )
            tracks[key].append((frame, detection))

    decisions: dict[tuple[Any, ...], tuple[bool, dict[str, Any]]] = {}
    track_stats: dict[str, dict[str, int]] = {}
    for key, track in tracks.items():
        name = str(key[0])
        observations, consecutive, median_conf, max_conf = confidence_summary(track)
        tile_supported = any(
            bool(detection.get("tile_supported")) or detection.get("proposal_layer") == "tile_supplement"
            for _, detection in track
        )
        singleton_ok = observations == 1 and max_conf >= SINGLETON_FLOOR.get(name, 1.0)
        persistent_ok = observations >= 3 and consecutive >= 2 and median_conf >= TRACK_MEDIAN_FLOOR.get(name, 1.0)
        tile_persistent_ok = (
            tile_supported
            and observations >= 3
            and consecutive >= 2
            and median_conf >= TILE_TRACK_MEDIAN_FLOOR.get(name, 1.0)
        )
        keep_track = singleton_ok or persistent_ok or tile_persistent_ok
        rationale = (
            "high_confidence_single_frame" if singleton_ok else
            "persistent_track" if persistent_ok else
            "overlapping_crop_and_persistent_track" if tile_persistent_ok else
            "below_fixed_review_floor"
        )
        details = {
            "observations": observations,
            "consecutive_observations": consecutive,
            "track_median_confidence": round(median_conf, 6),
            "track_max_confidence": round(max_conf, 6),
            "track_tile_supported": tile_supported,
            "filter_rationale": rationale,
        }
        decisions[key] = (keep_track, details)
        if keep_track:
            class_stats = track_stats.setdefault(name, {"tracks_kept": 0, "boxes_kept": 0})
            class_stats["tracks_kept"] += 1
            class_stats["boxes_kept"] += observations

    filtered_rows: list[dict[str, Any]] = []
    box_counts: Counter[str] = Counter()
    dropped_counts: Counter[str] = Counter()
    for row in rows:
        kept = []
        for index, detection in enumerate(row.get("detections", [])):
            name = str(detection.get("raw_class_name", ""))
            track_id = detection.get("track_id")
            key = (name, track_id) if track_id is not None else (name, "untracked", int(row["frame_idx"]), index)
            keep, details = decisions[key]
            if not keep:
                dropped_counts[name] += 1
                continue
            candidate = dict(detection)
            candidate.update(details)
            candidate["review_label"] = CVAT_LABEL.get(name)
            candidate["project_class_id"] = PROJECT_CLASS_ID.get(name)
            candidate["human_class_review_required"] = name in {"person", "bicycle"}
            candidate["annotation_status"] = "auto_candidate_needs_review"
            candidate["quality_flags"] = list(candidate.get("quality_flags", []))
            if name == "person":
                candidate["quality_flags"].append("decide_pedestrian_vs_rider")
            elif name == "bicycle":
                candidate["quality_flags"].append("out_of_scope_candidate_review_or_ignore")
            if details["filter_rationale"] != "high_confidence_single_frame":
                candidate["quality_flags"].append("temporally_supported_proposal")
            kept.append(candidate)
            box_counts[name] += 1
        filtered_rows.append({**row, "detections": kept, "proposal_status": "unverified_filtered_candidate"})

    stats = {
        "frames": len(rows),
        "boxes_kept_by_class": dict(sorted(box_counts.items())),
        "boxes_suppressed_by_class": dict(sorted(dropped_counts.items())),
        "tracks_kept_by_class": track_stats,
    }
    return filtered_rows, stats


def load_raw_previews(run_root: Path, video_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw = read_jsonl(run_root / "yolo_plus_tiles" / f"{video_id}.jsonl")
    track = read_jsonl(run_root / "tracktrack" / f"{video_id}.jsonl")
    if len(raw) != len(track):
        raise RuntimeError(f"Frame count mismatch in raw YOLO and TrackTrack outputs for {video_id}")
    return raw, track


def build_preview(
    project_dir: Path,
    run_root: Path,
    review_root: Path,
    video_id: str,
    raw_rows: list[dict[str, Any]],
    track_rows: list[dict[str, Any]],
    filtered_rows: list[dict[str, Any]],
) -> Path:
    sys.path.insert(0, str(project_dir / "scripts"))
    from draft_full_video_proposals import draw_tile, choose_preview_frames

    selected = choose_preview_frames(len(filtered_rows), wanted=8)
    preview_root = review_root / "filtered_previews"
    preview_root.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h, top = 640, 390, 44
    ordered = sorted(selected)
    sheet = Image.new("RGB", (cell_w * 3, top + cell_h * len(ordered)), (10, 12, 16))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), f"{video_id}: raw vs fixed confidence + track-persistence filter (unverified)", fill="white")
    for row_idx, frame_idx in enumerate(ordered):
        image_name = f"{video_id}_frame_{frame_idx:05d}.jpg"
        image_path = review_root / "raw_frames" / image_name
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Missing saved review frame: {image_path}")
        raw_dets = raw_rows[frame_idx]["detections"]
        track_dets = track_rows[frame_idx]["detections"]
        filtered_dets = filtered_rows[frame_idx]["detections"]
        for col, (title, dets) in enumerate(
            [("YOLO + crop candidates", raw_dets), ("TrackTrack raw", track_dets), ("Review-ready filtered", filtered_dets)]
        ):
            timestamp = float(filtered_rows[frame_idx]["frame_timestamp_ms"]) / 1000.0
            tile = draw_tile(frame, dets, f"{title} | frame {frame_idx} | {timestamp:.1f}s")
            sheet.paste(tile, (col * cell_w, top + row_idx * cell_h))
    output = preview_root / f"{video_id}_filtered_review.jpg"
    sheet.save(output, format="JPEG", quality=92, optimize=True)
    return output


def write_filtered_gallery(review_root: Path, run_id: str, video_ids: list[str]) -> Path:
    sections = []
    for video_id in video_ids:
        image = f"{video_id}_filtered_review.jpg"
        sections.append(
            f'<section><h2>{video_id}</h2><p>YOLO plus crops vs raw TrackTrack vs filtered review-ready candidates.</p>'
            f'<a href="{image}"><img loading="lazy" src="{image}" alt="{video_id} filtered proposal comparison"></a></section>'
        )
    body = "\n".join(sections)
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Filtered proposal review — {run_id}</title>
<style>body{{font:16px Segoe UI,Arial,sans-serif;background:#111827;color:#f3f4f6;margin:24px}}header{{max-width:1400px;margin:auto}}section{{max-width:1400px;margin:30px auto;padding:18px;background:#1f2937;border-radius:10px}}img{{width:100%;height:auto}}a{{color:#93c5fd}}.warn{{color:#fbbf24}}</style>
<header><h1>Filtered prelabel candidates — {run_id}</h1>
<p class="warn">Unverified suggestions from external test videos; this is not ground truth. Every object still needs human review.</p>
<p>The three columns compare raw YOLO plus high-resolution crops, raw TrackTrack IDs, and the filtered TrackTrack candidates. Person detections are marked as person_candidate because a detector cannot reliably separate pedestrians from riders here. Bicycles are marked out of scope.</p>
<p><a href="http://localhost:8080/projects/2">Open the editable CVAT review project</a></p></header>{body}</html>"""
    path = review_root / "filtered_previews" / "index.html"
    path.write_text(html, encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--video-id", action="append", help="Process selected videos; repeatable")
    parser.add_argument("--preview-only", action="store_true", help="Write filtered comparison images and stats without JSONL")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    run_root = project_dir / "predictions/draft_full_video_methods" / args.run_id
    review_root = project_dir / "review/full_video_proposal_previews" / args.run_id
    manifest_path = project_dir / "data/manifest.csv"
    import csv
    with manifest_path.open("r", newline="", encoding="utf-8-sig") as stream:
        video_ids = [row["video_id"] for row in csv.DictReader(stream)]
    selected_ids = args.video_id or video_ids
    unexpected = sorted(set(selected_ids) - set(video_ids))
    if unexpected:
        parser.error(f"Unknown video ids: {unexpected}")

    output_root = run_root / "tracktrack_review_ready"
    output_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "status": "unverified_prelabel_review_layer",
        "data_role": "external_test_only",
        "ground_truth": False,
        "filter_policy": {
            "version": 1,
            "track_median_confidence_floor": TRACK_MEDIAN_FLOOR,
            "single_frame_confidence_floor": SINGLETON_FLOOR,
            "tile_supported_track_median_floor": TILE_TRACK_MEDIAN_FLOOR,
            "minimum_observations_for_temporal_support": 3,
            "selected_tracker": "TrackTrack",
            "reason": "Suppress weak isolated boxes while keeping persistent and crop-supported distant-object candidates for human review.",
        },
        "videos": {},
    }

    for video_id in selected_ids:
        raw_rows, track_rows = load_raw_previews(run_root, video_id)
        if not raw_rows:
            raise RuntimeError(f"No proposal rows found for {video_id}")
        filtered_rows, stats = filter_video(track_rows)
        summary["videos"][video_id] = stats
        if not args.preview_only:
            output_path = output_root / f"{video_id}.jsonl"
            with output_path.open("w", encoding="utf-8", newline="\n") as stream:
                for row in filtered_rows:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            summary["videos"][video_id]["review_ready_jsonl"] = output_path.relative_to(project_dir).as_posix()
        preview_path = build_preview(project_dir, run_root, review_root, video_id, raw_rows, track_rows, filtered_rows)
        summary["videos"][video_id]["comparison_preview"] = preview_path.relative_to(project_dir).as_posix()
        print(
            f"{video_id}: {stats['frames']} frames | kept {sum(stats['boxes_kept_by_class'].values())} boxes | "
            f"suppressed {sum(stats['boxes_suppressed_by_class'].values())} weak boxes",
            flush=True,
        )

    summary_path = review_root / "tracktrack_filter_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    gallery_path = write_filtered_gallery(review_root, args.run_id, selected_ids)
    summary["review_gallery"] = gallery_path.relative_to(project_dir).as_posix()
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Summary: {summary_path}")
    print(f"Filtered review gallery: {gallery_path}")
    if args.preview_only:
        print("No review-ready JSONL was written (--preview-only).")
    else:
        print(f"Review-ready proposals: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Export canonical annotations to COCO and MOT formats."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_classes(path: Path) -> list[dict[str, Any]]:
    classes: list[dict[str, Any]] = []
    current_id: int | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- id:"):
            current_id = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("name:") and current_id is not None:
            classes.append({"id": current_id, "name": stripped.split(":", 1)[1].strip()})
            current_id = None
    if not classes:
        raise RuntimeError(f"No classes found in {path}")
    return sorted(classes, key=lambda item: item["id"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-unverified-pilot", action="store_true", help="Export a human-annotated pilot before release audit")
    parser.add_argument("--output-dir", type=Path, default=Path("gt"))
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    output_dir = (project_dir / args.output_dir).resolve()
    validator = project_dir / "scripts/08_validate_gt.py"
    validation_cmd = [sys.executable, str(validator), "--check-images"]
    if not args.allow_unverified_pilot:
        validation_cmd.append("--require-verified")
    validation = subprocess.run(validation_cmd, cwd=project_dir, text=True, capture_output=True)
    if validation.stdout:
        print(validation.stdout, end="")
    if validation.stderr:
        print(validation.stderr, file=sys.stderr, end="")
    if validation.returncode:
        return validation.returncode

    frames = read_jsonl(project_dir / "gt/frames.jsonl")
    annotations = read_jsonl(project_dir / "gt/canonical_annotations.jsonl")
    segment_specs = read_csv(project_dir / "data/gold_segments.csv")
    specs_by_segment = {row["segment_id"]: row for row in segment_specs}
    fps_by_segment = {segment_id: float(row["benchmark_fps"]) for segment_id, row in specs_by_segment.items()}
    if len(fps_by_segment) != len(segment_specs) or any(
        not math.isfinite(fps) or fps <= 0 for fps in fps_by_segment.values()
    ):
        raise RuntimeError("Gold segment table has duplicate segment IDs or a non-positive sampling FPS")
    classes = load_classes(project_dir / "configs/classes.yaml")
    frame_lookup = {
        (frame["segment_id"], int(frame["frame_idx"])): frame for frame in frames
    }
    segment_frames: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in frames:
        segment_frames[frame["segment_id"]].append(frame)
    for values in segment_frames.values():
        values.sort(key=lambda row: int(row["frame_idx"]))
    if set(segment_frames) != set(fps_by_segment):
        raise RuntimeError(
            f"Frame ledger and Gold segment table differ: "
            f"missing_frames={sorted(set(fps_by_segment) - set(segment_frames))}, "
            f"undeclared_segments={sorted(set(segment_frames) - set(fps_by_segment))}"
        )
    for segment_id, rows in segment_frames.items():
        spec = specs_by_segment[segment_id]
        expected_count = round(
            (int(spec["end_ms"]) - int(spec["start_ms"])) * fps_by_segment[segment_id] / 1000
        )
        if len(rows) != expected_count:
            raise RuntimeError(
                f"{segment_id} has {len(rows)} frames, but its time range and sampling FPS require {expected_count}"
            )

    coco: dict[str, Any] = {
        "info": {
            "description": "CampusFlow-MOT blind Gold pilot external-test annotations",
            "version": "1.0.0",
            "year": 2026,
            "data_role": "external_test_only",
            "scope": "gold_pilot_segments",
            "pilot_sampling_fps_by_segment": fps_by_segment,
        },
        "licenses": [],
        "categories": [
            {"id": item["id"] + 1, "project_class_id": item["id"], "name": item["name"], "supercategory": "traffic"}
            for item in classes
        ],
        "images": [],
        "annotations": [],
    }
    for frame in frames:
        coco["images"].append(
            {
                "id": int(frame["image_id"]),
                "file_name": frame["file_name"],
                "width": int(frame["width"]),
                "height": int(frame["height"]),
                "video_id": frame["video_id"],
                "segment_id": frame["segment_id"],
                "frame_idx": int(frame["frame_idx"]),
                "timestamp_ms": float(frame["timestamp_ms"]),
                "source_frame_idx": int(frame["source_frame_idx"]),
                "source_pts_ms": float(frame["source_pts_ms"]),
            }
        )

    mot_rows: dict[str, list[list[Any]]] = {segment_id: [] for segment_id in segment_frames}
    trackeval_rows: dict[tuple[int, str], list[list[Any]]] = {
        (item["id"], segment_id): []
        for item in classes
        for segment_id in segment_frames
    }
    class_counts: Counter[int] = Counter()
    annotations_by_frame: Counter[tuple[str, int]] = Counter()
    ignored_by_class: Counter[int] = Counter()
    for annotation_id, row in enumerate(annotations, start=1):
        if row.get("annotation_status") == "rejected":
            continue
        key = (row["segment_id"], int(row["frame_idx"]))
        frame = frame_lookup[key]
        x1, y1, x2, y2 = (float(value) for value in row["bbox_xyxy"])
        width, height = x2 - x1, y2 - y1
        ignored = bool(row.get("ignore", False)) or row.get("annotation_status") == "ignored"
        coco["annotations"].append(
            {
                "id": annotation_id,
                "image_id": int(frame["image_id"]),
                "category_id": int(row["class_id"]) + 1,
                "bbox": [round(x1, 3), round(y1, 3), round(width, 3), round(height, 3)],
                "area": round(width * height, 3),
                # pycocotools uses iscrowd as its ignore switch; its evaluator
                # overwrites the custom `ignore` field during preparation.
                "iscrowd": 1 if ignored else 0,
                "ignore": ignored,
                "track_id": int(row["track_id"]),
                "occluded": bool(row.get("occluded", False)),
                "truncated": bool(row.get("truncated", False)),
            }
        )
        class_counts[int(row["class_id"])] += 1
        annotations_by_frame[key] += 1
        # MOTChallenge-style frame IDs are one-based; class IDs are exported one-based.
        # Visibility is -1 because no visibility ratio has been annotated.
        mot_rows[row["segment_id"]].append(
            [
                int(row["frame_idx"]) + 1,
                int(row["track_id"]),
                round(x1, 3),
                round(y1, 3),
                round(width, 3),
                round(height, 3),
                0 if ignored else 1,
                int(row["class_id"]) + 1,
                -1,
                -1,
            ]
        )
        for target_class in classes:
            target_class_id = int(target_class["id"])
            if ignored:
                # TrackEval's MOTChallenge backend treats class 8 (distractor)
                # as an ignore object and removes overlapping tracker outputs.
                # Include each explicit ignore object in every classwise run.
                evaluator_class_id = 8
                ignored_by_class[target_class_id] += 1
            elif target_class_id == int(row["class_id"]):
                # Its MOTChallenge backend only evaluates class 1 (pedestrian).
                # Remap this class's GT to that ID for a classwise run.
                evaluator_class_id = 1
            else:
                continue
            trackeval_rows[(target_class_id, row["segment_id"])].append(
                [
                    int(row["frame_idx"]) + 1,
                    int(row["track_id"]),
                    round(x1, 3),
                    round(y1, 3),
                    round(width, 3),
                    round(height, 3),
                    1,
                    evaluator_class_id,
                    -1,
                    -1,
                ]
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "coco_detection.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(coco, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    mot_root = output_dir / "mot_multiclass"
    mot_root.mkdir(parents=True, exist_ok=True)
    for segment_id, segment_frame_rows in sorted(segment_frames.items()):
        sequence_dir = mot_root / segment_id
        gt_dir = sequence_dir / "gt"
        gt_dir.mkdir(parents=True, exist_ok=True)
        with (gt_dir / "gt.txt").open("w", encoding="utf-8", newline="\n") as stream:
            for values in sorted(mot_rows[segment_id], key=lambda item: (item[0], item[1])):
                stream.write(",".join(str(value) for value in values) + "\n")
        length = len(segment_frame_rows)
        width = int(segment_frame_rows[0]["width"])
        height = int(segment_frame_rows[0]["height"])
        image_extension = Path(str(segment_frame_rows[0]["file_name"])).suffix or ".png"
        with (sequence_dir / "seqinfo.ini").open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("[Sequence]\n")
            stream.write(f"name={segment_id}\n")
            stream.write("imDir=img1\n")
            stream.write(f"frameRate={fps_by_segment[segment_id]:g}\nseqLength={length}\n")
            stream.write(f"imWidth={width}\nimHeight={height}\nimExt={image_extension}\n")
        with (sequence_dir / "labels.txt").open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(item["name"] for item in classes) + "\n")

    with (mot_root / "seqmap.txt").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("name\n")
        for segment_id in sorted(segment_frames):
            stream.write(f"{segment_id}\n")
    with (mot_root / "class_map.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["project_class_id", "coco_category_id", "mot_class_id", "class_name"])
        for item in classes:
            writer.writerow([item["id"], item["id"] + 1, item["id"] + 1, item["name"]])

    trackeval_root = output_dir / "mot_trackeval_by_class"
    trackeval_root.mkdir(parents=True, exist_ok=True)
    for item in classes:
        class_id = int(item["id"])
        class_dir = trackeval_root / item["name"]
        seqmaps_dir = class_dir / "seqmaps"
        seqmaps_dir.mkdir(parents=True, exist_ok=True)
        for segment_id, segment_frame_rows in sorted(segment_frames.items()):
            sequence_dir = class_dir / segment_id
            gt_dir = sequence_dir / "gt"
            gt_dir.mkdir(parents=True, exist_ok=True)
            rows = trackeval_rows[(class_id, segment_id)]
            with (gt_dir / "gt.txt").open("w", encoding="utf-8", newline="\n") as stream:
                for values in sorted(rows, key=lambda entry: (entry[0], entry[1])):
                    stream.write(",".join(str(value) for value in values) + "\n")
            first_frame = segment_frame_rows[0]
            with (sequence_dir / "seqinfo.ini").open("w", encoding="utf-8", newline="\n") as stream:
                stream.write("[Sequence]\n")
                stream.write(f"name={segment_id}\n")
                stream.write("imDir=img1\n")
                stream.write(f"frameRate={fps_by_segment[segment_id]:g}\nseqLength={len(segment_frame_rows)}\n")
                stream.write(f"imWidth={int(first_frame['width'])}\nimHeight={int(first_frame['height'])}\n")
                stream.write(f"imExt={Path(str(first_frame['file_name'])).suffix or '.png'}\n")
        with (seqmaps_dir / "CampusFlow-all.txt").open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("name\n")
            for segment_id in sorted(segment_frames):
                stream.write(f"{segment_id}\n")
        (class_dir / "README.md").write_text(
            "# TrackEval classwise view\n\n"
            f"This directory evaluates project class `{item['name']}` as TrackEval's `pedestrian` class (ID 1). "
            "Only run it with predictions filtered to this project class and remapped to ID 1. "
            "Explicitly ignored objects are written as MOTChallenge distractors (ID 8) so overlapping "
            "predictions can be removed by TrackEval preprocessing. Do not combine class folders or "
            "interpret these files as a native multiclass TrackEval benchmark.\n",
            encoding="utf-8",
        )

    class_name = {item["id"]: item["name"] for item in classes}
    summary_lines = [
        "# Export consistency report",
        "",
        f"- COCO images: {len(coco['images'])}",
        f"- COCO annotations: {len(coco['annotations'])}",
        f"- MOT sequences: {len(segment_frames)}",
        f"- MOT rows: {sum(len(rows) for rows in mot_rows.values())}",
        "- Frame IDs are one-based in MOT and zero-based in canonical JSONL/COCO metadata.",
        "- COCO category IDs and MOT class IDs are one-based; `class_map.csv` maps them to project IDs.",
        "- MOT visibility is `-1` because visibility ratios were not annotated.",
        "- COCO ignored instances set both `ignore=1` and `iscrowd=1` so pycocotools excludes detections matched to them.",
        "- `mot_trackeval_by_class/` filters each project class and maps it to TrackEval MOTChallenge pedestrian ID 1; explicit ignored objects map to distractor ID 8.",
        "- TrackEval classwise files must be paired with predictions filtered to the same project class and remapped to ID 1.",
        "",
        "| Class | COCO/MOT boxes |",
        "|---|---:|",
    ]
    for class_id, name in sorted(class_name.items()):
        summary_lines.append(f"| {name} | {class_counts[class_id]} |")
    summary_lines.extend(["", "| TrackEval class view | Target-class boxes | Ignore distractors |", "|---|---:|---:|"])
    for class_id, name in sorted(class_name.items()):
        target_count = sum(
            1 for row in annotations
            if int(row["class_id"]) == class_id
            and not (bool(row.get("ignore", False)) or row.get("annotation_status") == "ignored")
            and row.get("annotation_status") != "rejected"
        )
        summary_lines.append(f"| {name} | {target_count} | {ignored_by_class[class_id]} |")
    summary_lines.extend(
        [
            "",
            "| Sequence | Frames | COCO boxes | MOT rows |",
            "|---|---:|---:|---:|",
        ]
    )
    for segment_id, rows in sorted(segment_frames.items()):
        box_count = sum(count for (sid, _), count in annotations_by_frame.items() if sid == segment_id)
        summary_lines.append(f"| {segment_id} | {len(rows)} | {box_count} | {len(mot_rows[segment_id])} |")
    (project_dir / "reports/export_consistency.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Exported COCO ({len(coco['images'])} images, {len(coco['annotations'])} boxes) and MOT ({len(segment_frames)} sequences)")
    print(f"Consistency report: {project_dir / 'reports/export_consistency.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

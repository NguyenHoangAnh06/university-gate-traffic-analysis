#!/usr/bin/env python3
"""Prepare a blinded stratified frame sample for the independent GT audit."""

from __future__ import annotations

import argparse
import csv
import math
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    import json

    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("review/audit_sample_plan.csv"))
    parser.add_argument("--key-output", type=Path, default=Path("review/audit_sample_key.csv"))
    parser.add_argument("--force", action="store_true", help="Replace the sample plan; never use after reviewer results are entered")
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0, 1]")

    project_dir = Path(__file__).resolve().parents[1]
    validation = subprocess.run(
        [
            sys.executable,
            str(project_dir / "scripts/08_validate_gt.py"),
            "--require-verified",
            "--check-images",
        ],
        cwd=project_dir,
        text=True,
        capture_output=True,
    )
    if validation.stdout:
        print(validation.stdout, end="")
    if validation.stderr:
        print(validation.stderr, file=sys.stderr, end="")
    if validation.returncode:
        raise SystemExit("Refusing to sample an independent audit: verified GT gate failed")

    output_path = project_dir / args.output
    key_output_path = project_dir / args.key_output
    existing_outputs = [path for path in (output_path, key_output_path) if path.exists()]
    if existing_outputs and not args.force:
        raise SystemExit(
            f"Refusing to overwrite existing audit files: {existing_outputs}; pass --force only before review starts"
        )

    frames = read_jsonl(project_dir / "gt/frames.jsonl")
    if not frames:
        raise SystemExit("No GT frame ledger found; import CVAT annotations first")
    by_segment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in frames:
        by_segment[str(frame["segment_id"])].append(frame)
    for rows in by_segment.values():
        rows.sort(key=lambda row: int(row["frame_idx"]))

    selected: dict[tuple[str, int], set[str]] = {}
    annotations_by_frame: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for annotation in read_jsonl(project_dir / "gt/canonical_annotations.jsonl"):
        annotations_by_frame[(str(annotation["segment_id"]), int(annotation["frame_idx"]))].append(annotation)

    for segment_number, (segment_id, rows) in enumerate(sorted(by_segment.items())):
        count = min(len(rows), max(1, math.ceil(len(rows) * args.fraction)))
        rng = random.Random(args.seed + segment_number)
        sampled = sorted(rng.sample(range(len(rows)), count))
        for position in sampled:
            frame = rows[position]
            selected[(segment_id, int(frame["frame_idx"]))] = {"random_stratified_sample"}

        # Add minimal coverage for strata that a random sample could miss.
        # These are explicitly additive to the per-segment 10% sample.
        strata: dict[str, list[int]] = defaultdict(list)
        for frame in rows:
            frame_idx = int(frame["frame_idx"])
            key = (segment_id, frame_idx)
            frame_annotations = annotations_by_frame.get(key, [])
            if not frame_annotations:
                strata["empty_frame"].append(frame_idx)
            for class_id in sorted({int(item["class_id"]) for item in frame_annotations}):
                strata[f"class_{class_id}"].append(frame_idx)
            if any(bool(item.get("occluded")) for item in frame_annotations):
                strata["occluded_object"].append(frame_idx)
            if any(bool(item.get("truncated")) for item in frame_annotations):
                strata["truncated_object"].append(frame_idx)
            if any(bool(item.get("ignore")) or item.get("annotation_status") == "ignored" for item in frame_annotations):
                strata["ignored_object"].append(frame_idx)

        for stratum, frame_indices in sorted(strata.items()):
            if frame_indices and not any((segment_id, frame_idx) in selected for frame_idx in frame_indices):
                chosen = rng.choice(sorted(frame_indices))
                selected.setdefault((segment_id, chosen), set()).add(f"stratum_coverage:{stratum}")
        for frame_idx in sampled:
            key = (segment_id, int(rows[frame_idx]["frame_idx"]))
            frame_annotations = annotations_by_frame.get(key, [])
            if not frame_annotations:
                selected[key].add("empty_frame")
            for class_id in sorted({int(item["class_id"]) for item in frame_annotations}):
                selected[key].add(f"class_{class_id}")
            if any(bool(item.get("occluded")) for item in frame_annotations):
                selected[key].add("occluded_object")
            if any(bool(item.get("truncated")) for item in frame_annotations):
                selected[key].add("truncated_object")
            if any(bool(item.get("ignore")) or item.get("annotation_status") == "ignored" for item in frame_annotations):
                selected[key].add("ignored_object")

    missing_issue_frames: list[str] = []
    issue_path = project_dir / "review/review_issues.csv"
    frame_keys = {(sid, int(row["frame_idx"])) for sid, rows in by_segment.items() for row in rows}
    for issue in read_csv(issue_path):
        if issue.get("severity", "").lower() not in {"severe", "critical"}:
            continue
        try:
            key = (issue["segment_id"], int(issue["frame_idx"]))
        except (KeyError, ValueError):
            missing_issue_frames.append(issue.get("issue_id", "unknown"))
            continue
        if key not in frame_keys:
            missing_issue_frames.append(issue.get("issue_id", "unknown"))
            continue
        selected.setdefault(key, set()).add("severe_issue")

    if missing_issue_frames:
        raise SystemExit(
            "Cannot build an audit plan because severe issues lack a valid Gold frame mapping: "
            + ", ".join(missing_issue_frames)
        )

    frame_lookup = {
        (str(row["segment_id"]), int(row["frame_idx"])): row for row in frames
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    blind_fieldnames = [
        "video_id",
        "segment_id",
        "frame_idx",
        "timestamp_ms",
        "source_frame_idx",
        "source_pts_ms",
        "file_name",
        "blind_reannotation_status",
        "reviewer",
        "independent_object_count",
        "matched_object_count",
        "missed_object_count",
        "false_positive_count",
        "wrong_class_count",
        "identity_mismatch_count",
        "box_iou_median",
        "box_iou_p10",
        "notes",
    ]
    key_fieldnames = ["video_id", "segment_id", "frame_idx", "reason", "gold_object_count"]
    with output_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=blind_fieldnames)
        writer.writeheader()
        for key in sorted(selected):
            frame = frame_lookup[key]
            writer.writerow(
                {
                    "video_id": frame["video_id"],
                    "segment_id": key[0],
                    "frame_idx": key[1],
                    "timestamp_ms": frame["timestamp_ms"],
                    "source_frame_idx": frame["source_frame_idx"],
                    "source_pts_ms": frame["source_pts_ms"],
                    "file_name": frame["file_name"],
                    "blind_reannotation_status": "pending",
                    "reviewer": "",
                    "independent_object_count": "",
                    "matched_object_count": "",
                    "missed_object_count": "",
                    "false_positive_count": "",
                    "wrong_class_count": "",
                    "identity_mismatch_count": "",
                    "box_iou_median": "",
                    "box_iou_p10": "",
                    "notes": "",
                }
            )
    key_output_path.parent.mkdir(parents=True, exist_ok=True)
    with key_output_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=key_fieldnames)
        writer.writeheader()
        for key in sorted(selected):
            frame = frame_lookup[key]
            writer.writerow(
                {
                    "video_id": frame["video_id"],
                    "segment_id": key[0],
                    "frame_idx": key[1],
                    "reason": ";".join(sorted(selected[key])),
                    "gold_object_count": len(annotations_by_frame.get(key, [])),
                }
            )
    print(
        f"Wrote {len(selected)} blind audit frames ({args.fraction:.0%} per sequence plus stratum/severe coverage) "
        f"to {output_path}; keep the Gold key private at {key_output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

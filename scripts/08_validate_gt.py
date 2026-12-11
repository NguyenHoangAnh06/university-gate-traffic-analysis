#!/usr/bin/env python3
"""Run hard integrity checks on canonical frame-level Ground Truth."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_class_ids(path: Path) -> set[int]:
    ids: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- id:"):
            ids.add(int(stripped.split(":", 1)[1].strip()))
    if not ids:
        raise RuntimeError(f"No class IDs found in {path}")
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("gt/canonical_annotations.jsonl"))
    parser.add_argument("--frames", type=Path, default=Path("gt/frames.jsonl"))
    parser.add_argument("--require-verified", action="store_true", help="Require completion log and verified labels")
    parser.add_argument("--check-images", action="store_true", help="Require all referenced CVAT frame images")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    annotations_path = project_dir / args.annotations
    frames_path = project_dir / args.frames
    annotations = read_jsonl(annotations_path)
    frames = read_jsonl(frames_path)
    classes = load_class_ids(project_dir / "configs/classes.yaml")
    maps = read_csv(project_dir / "data/gold_frame_mapping.csv")
    expected = {(r["segment_id"], int(r["clip_frame_idx"])): r for r in maps}
    errors: list[str] = []
    warnings: list[str] = []

    frame_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for row in frames:
        key = (str(row.get("segment_id", "")), int(row.get("frame_idx", -1)))
        if key in frame_by_key:
            errors.append(f"duplicate frame ledger row {key}")
        frame_by_key[key] = row
    missing_frames = sorted(set(expected) - set(frame_by_key))
    extra_frames = sorted(set(frame_by_key) - set(expected))
    if missing_frames:
        errors.append(f"{len(missing_frames)} expected frames are absent from the frame ledger")
    if extra_frames:
        errors.append(f"{len(extra_frames)} frame ledger rows are outside the declared Gold segments")

    frame_counts: dict[tuple[str, int], int] = {}
    seen_object_rows: set[tuple[str, int, int]] = set()
    track_classes: dict[tuple[str, int], int] = {}
    segment_ids = {r["segment_id"] for r in read_csv(project_dir / "data/gold_segments.csv")}
    for key, row in frame_by_key.items():
        mapping = expected.get(key)
        if mapping is None:
            continue
        for field in ("source_frame_idx",):
            if int(row.get(field, -1)) != int(mapping[field]):
                errors.append(f"{key}: {field} does not match source mapping")
        for field in ("timestamp_ms", "source_pts_ms"):
            if abs(float(row.get(field, float("nan"))) - float(mapping["source_pts_ms"])) > 1.0:
                errors.append(f"{key}: {field} differs from source PTS by more than 1 ms")
        if args.check_images:
            image_path = project_dir / "gt" / str(row.get("file_name", ""))
            if not image_path.is_file():
                errors.append(f"{key}: missing image {image_path}")

    for row in annotations:
        segment_id = str(row.get("segment_id", ""))
        frame_idx = int(row.get("frame_idx", -1))
        track_id = int(row.get("track_id", -1))
        key = (segment_id, frame_idx)
        if segment_id not in segment_ids:
            errors.append(f"annotation references undeclared segment {segment_id!r}")
        if key not in frame_by_key:
            errors.append(f"annotation references missing frame {key}")
            continue
        if track_id < 1:
            errors.append(f"{key}: track_id must be >= 1 (got {track_id})")
        object_key = (segment_id, frame_idx, track_id)
        if object_key in seen_object_rows:
            errors.append(f"duplicate (segment_id, frame_idx, track_id) {object_key}")
        seen_object_rows.add(object_key)
        frame_counts[key] = frame_counts.get(key, 0) + 1

        class_id = int(row.get("class_id", -1))
        if class_id not in classes:
            errors.append(f"{key} track {track_id}: invalid class_id {class_id}")
        track_key = (segment_id, track_id)
        previous_class = track_classes.setdefault(track_key, class_id)
        if previous_class != class_id:
            errors.append(f"{track_key}: class changes from {previous_class} to {class_id}")

        bbox = row.get("bbox_xyxy")
        if not isinstance(bbox, list) or len(bbox) != 4:
            errors.append(f"{key} track {track_id}: bbox_xyxy must contain four numbers")
            continue
        try:
            x1, y1, x2, y2 = (float(value) for value in bbox)
        except (TypeError, ValueError):
            errors.append(f"{key} track {track_id}: invalid bbox coordinates {bbox!r}")
            continue
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            errors.append(f"{key} track {track_id}: non-finite bbox coordinates")
            continue
        frame = frame_by_key[key]
        width, height = float(frame["width"]), float(frame["height"])
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            errors.append(f"{key} track {track_id}: out-of-frame or degenerate box {bbox!r}")

        status = str(row.get("annotation_status", "needs_review"))
        if status not in {"needs_review", "verified", "ignored", "rejected"}:
            errors.append(f"{key} track {track_id}: unknown annotation_status {status!r}")
        if args.require_verified and status not in {"verified", "ignored"}:
            errors.append(f"{key} track {track_id}: annotation_status is {status!r}, not verified")

    for key, frame in frame_by_key.items():
        actual_empty = frame_counts.get(key, 0) == 0
        if bool(frame.get("is_empty")) != actual_empty:
            errors.append(f"{key}: is_empty disagrees with canonical annotations")

    if args.require_verified:
        audit_path = project_dir / "review/audit_log.csv"
        audit_rows = read_csv(audit_path)
        latest: dict[str, dict[str, str]] = {}
        for row in audit_rows:
            if row.get("action") == "gold_verified":
                latest[row["segment_id"]] = row
        export_dir = project_dir / "review/cvat_exports/gold_pilot_raw"
        issues_path = project_dir / "review/review_issues.csv"
        issue_rows = read_csv(issues_path)
        for issue in issue_rows:
            if issue.get("severity", "").strip().lower() not in {"severe", "critical"}:
                continue
            if issue.get("status", "").strip().lower() in {"closed", "resolved"}:
                if not issue.get("resolved_utc", "").strip() or not issue.get("resolution_notes", "").strip():
                    errors.append(
                        f"{issue.get('issue_id', 'unknown')}: closed severe issue needs resolved_utc and resolution_notes"
                    )
            else:
                errors.append(
                    f"{issue.get('issue_id', 'unknown')}: severe issue remains open ({issue.get('status', '')!r})"
                )

        expected_frames_by_segment: dict[str, int] = {}
        empty_frames_by_segment: dict[str, int] = {}
        for segment_id in segment_ids:
            expected_frames_by_segment[segment_id] = sum(1 for sid, _ in expected if sid == segment_id)
            empty_frames_by_segment[segment_id] = sum(
                1 for (sid, _), frame in frame_by_key.items() if sid == segment_id and bool(frame.get("is_empty"))
            )
        for segment_id in sorted(segment_ids):
            row = latest.get(segment_id)
            if not row:
                errors.append(f"{segment_id}: missing gold_verified audit entry")
                continue
            if any(not row.get(field, "").strip() for field in ("actor", "annotator", "reviewer", "cvat_version")):
                errors.append(f"{segment_id}: audit entry lacks actor, annotator, reviewer, or CVAT version")
            if row.get("review_status") != "verified":
                errors.append(f"{segment_id}: audit entry does not have verified status")
            for field, expected_count in (
                ("frames_annotated", expected_frames_by_segment[segment_id]),
                ("frames_reviewed", expected_frames_by_segment[segment_id]),
                ("empty_frames_reviewed", empty_frames_by_segment[segment_id]),
                ("severe_issues_open", 0),
            ):
                try:
                    actual_count = int(row.get(field, ""))
                except ValueError:
                    errors.append(f"{segment_id}: audit entry has invalid {field}")
                    continue
                if actual_count != expected_count:
                    errors.append(f"{segment_id}: {field}={actual_count}, expected {expected_count}")
            export_path = export_dir / f"{segment_id}.zip"
            if not export_path.is_file():
                errors.append(f"{segment_id}: missing frozen CVAT export {export_path}")
            elif row.get("export_sha256") != file_sha256(export_path):
                errors.append(f"{segment_id}: audit export SHA256 does not match the raw CVAT export")

    if not annotations:
        warnings.append("no boxes were imported; verify whether all clips are truly empty")
    if errors:
        print(f"GT validation FAILED: {len(errors)} issue(s)")
        for error in errors[:200]:
            print(f"ERROR: {error}")
        if len(errors) > 200:
            print(f"... {len(errors) - 200} additional errors omitted")
        return 1

    print(
        f"GT validation passed: {len(frames)} frames, {len(annotations)} boxes, "
        f"{len(track_classes)} tracks, {len(classes)} classes"
    )
    if warnings:
        for warning in warnings:
            print(f"WARNING: {warning}")
    if not args.require_verified:
        print("Release gate not requested; use --require-verified before freezing GT.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

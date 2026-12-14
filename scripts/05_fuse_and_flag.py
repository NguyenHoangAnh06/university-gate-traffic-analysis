#!/usr/bin/env python3
"""Join detector/tracker proposals and flag disagreements without choosing GT."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scipy.optimize import linear_sum_assignment


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def iou_xyxy(left: list[float], right: list[float]) -> float:
    lx1, ly1, lx2, ly2 = left
    rx1, ry1, rx2, ry2 = right
    ix1, iy1, ix2, iy2 = max(lx1, rx1), max(ly1, ry1), min(lx2, rx2), min(ly2, ry2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    left_area = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
    right_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def load_run(project_dir: Path, path_arg: str, expected_kind: str, scope: str) -> tuple[Path, dict[tuple[str, int], dict[str, Any]]]:
    run_root = (project_dir / path_arg).resolve()
    metadata_path = run_root / "run.json"
    if not metadata_path.is_file():
        raise RuntimeError(f"Missing proposal run manifest: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete" or metadata.get("scope") != scope:
        raise RuntimeError(f"Proposal run is not complete for scope={scope}: {run_root}")
    if metadata.get("data_role") != "external_test_only":
        raise RuntimeError(f"Proposal run is missing external-test-only designation: {run_root}")
    if expected_kind == "yolo" and "yolo_raw" not in run_root.parts:
        raise RuntimeError(f"Expected a YOLO raw run directory, got {run_root}")
    if expected_kind in {"botsort", "bytetrack"} and f"tracker_{expected_kind}" not in run_root.parts:
        raise RuntimeError(f"Expected a {expected_kind} run directory, got {run_root}")

    records: dict[tuple[str, int], dict[str, Any]] = {}
    for path in sorted(run_root.glob("*.jsonl")):
        for row in read_jsonl(path):
            key = (str(row.get("segment_id") or row["video_id"]), int(row["frame_idx"]))
            if key in records:
                raise RuntimeError(f"Duplicate frame key {key} in {run_root}")
            records[key] = row
    if not records:
        raise RuntimeError(f"No proposal frames found in {run_root}")
    return run_root, records


def associate(
    left: list[dict[str, Any]], right: list[dict[str, Any]], threshold: float
) -> tuple[dict[int, tuple[int, float]], set[int], set[int]]:
    if not left or not right:
        return {}, set(range(len(left))), set(range(len(right)))
    costs = [[1.0 - iou_xyxy(a["bbox_xyxy"], b["bbox_xyxy"]) if a.get("raw_class_id") == b.get("raw_class_id") else 1.0 for b in right] for a in left]
    rows, cols = linear_sum_assignment(costs)
    matched: dict[int, tuple[int, float]] = {}
    used_right: set[int] = set()
    for i, j in zip(rows.tolist(), cols.tolist()):
        score = 1.0 - costs[i][j]
        if score >= threshold:
            matched[i] = (j, score)
            used_right.add(j)
    return matched, set(range(len(left))) - set(matched), set(range(len(right))) - used_right


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scope", choices=["pilot", "full"], required=True)
    parser.add_argument("--detector-run", required=True, help="Path relative to project root")
    parser.add_argument("--botsort-run", required=True, help="Path relative to project root")
    parser.add_argument("--bytetrack-run", required=True, help="Path relative to project root")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.run_id):
        parser.error("--run-id may contain only letters, digits, underscore, and hyphen")
    if not 0 < args.iou_threshold <= 1:
        parser.error("--iou-threshold must be in (0, 1]")

    project_dir = Path(__file__).resolve().parents[1]
    run_roots: dict[str, Path] = {}
    source_records: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for name, path_arg in (
        ("yolo", args.detector_run),
        ("botsort", args.botsort_run),
        ("bytetrack", args.bytetrack_run),
    ):
        run_roots[name], source_records[name] = load_run(project_dir, path_arg, name, args.scope)
    base_keys = set(source_records["yolo"])
    for name in ("botsort", "bytetrack"):
        if set(source_records[name]) != base_keys:
            raise RuntimeError(f"Frame coverage differs between YOLO and {name} proposals")

    output_root = project_dir / "predictions/fused_proposals" / f"{args.run_id}-{args.scope}"
    if output_root.exists():
        raise SystemExit(f"Refusing to overwrite fused proposal run: {output_root}")
    output_root.mkdir(parents=True, exist_ok=False)
    metadata_path = output_root / "run.json"
    metadata: dict[str, Any] = {
        "status": "running",
        "run_id": args.run_id,
        "scope": args.scope,
        "data_role": "external_test_only",
        "purpose": "human-review prioritization only; no automatic proposal is ground truth",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_runs": {
            name: {
                "path": str(path),
                "manifest_sha256": sha256(path / "run.json"),
                "output_sha256": {
                    item.name: sha256(item) for item in sorted(path.glob("*.jsonl"))
                },
            }
            for name, path in run_roots.items()
        },
        "class_aware_iou_match_threshold": args.iou_threshold,
        "frames": len(base_keys),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    issue_counts: Counter[str] = Counter()
    correspondence: dict[tuple[str, str, int], dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    track_classes: dict[tuple[str, str, int], set[int]] = defaultdict(set)
    track_frame_counts: Counter[tuple[str, str, int, int]] = Counter()
    frame_outputs: list[dict[str, Any]] = []
    for key in sorted(base_keys):
        yolo_row = source_records["yolo"][key]
        bot_row = source_records["botsort"][key]
        byte_row = source_records["bytetrack"][key]
        yolo_boxes = yolo_row.get("detections", [])
        bot_boxes = bot_row.get("detections", [])
        byte_boxes = byte_row.get("detections", [])
        bot_match, bot_unmatched, _ = associate(bot_boxes, yolo_boxes, args.iou_threshold)
        byte_match, byte_unmatched, _ = associate(byte_boxes, yolo_boxes, args.iou_threshold)
        bot_byte_match, bot_only, byte_only = associate(bot_boxes, byte_boxes, args.iou_threshold)
        frame_flags: list[str] = []
        if not yolo_boxes:
            frame_flags.append("EMPTY_MODEL_FRAME_REVIEW_SAMPLE")
        if bot_unmatched or byte_unmatched or bot_only or byte_only:
            frame_flags.append("DETECTOR_TRACKER_OR_TRACKER_DISAGREEMENT")

        candidates: list[dict[str, Any]] = []
        for source_name, detections, matches in (
            ("yolo", yolo_boxes, None),
            ("botsort", bot_boxes, bot_match),
            ("bytetrack", byte_boxes, byte_match),
        ):
            for index, detection in enumerate(detections):
                flags: list[str] = []
                track_id = detection.get("track_id")
                if source_name in {"botsort", "bytetrack"} and track_id is not None:
                    track_key = (source_name, key[0], int(track_id))
                    track_classes[track_key].add(int(detection["raw_class_id"]))
                    track_frame_key = (*track_key, int(key[1]))
                    track_frame_counts[track_frame_key] += 1
                    if track_frame_counts[track_frame_key] > 1:
                        flags.append("DUPLICATE_TRACK_ID_FRAME")
                detector_match: tuple[int, float] | None = None
                other_tracker_match: tuple[int, float] | None = None
                if source_name == "yolo":
                    bot_match_for_detection = {right: left for left, (right, _) in bot_match.items()}
                    byte_match_for_detection = {right: left for left, (right, _) in byte_match.items()}
                    bot_idx = bot_match_for_detection.get(index)
                    byte_idx = byte_match_for_detection.get(index)
                    if bot_idx is None and byte_idx is None:
                        flags.append("UNTRACKED_DETECTION")
                else:
                    match = matches.get(index) if matches is not None else None
                    detector_match = (match[0], match[1]) if match else None
                    if not match:
                        flags.append("TRACK_DETECTOR_DISAGREEMENT")
                    if source_name == "botsort":
                        other = bot_byte_match.get(index)
                        if other:
                            other_tracker_match = (other[0], other[1])
                            bot_id = detection.get("track_id")
                            byte_id = byte_boxes[other[0]].get("track_id")
                            if bot_id is not None and byte_id is not None:
                                correspondence[("botsort_to_bytetrack", key[0], int(bot_id))][int(key[1])].add(int(byte_id))
                        else:
                            flags.append("TRACKER_DISAGREEMENT")
                    elif source_name == "bytetrack":
                        reverse = {right: left for left, (right, _) in bot_byte_match.items()}
                        other = reverse.get(index)
                        if other:
                            other_tracker_match = (other[0], other[1])
                            byte_id = detection.get("track_id")
                            bot_id = bot_boxes[other[0]].get("track_id")
                            if bot_id is not None and byte_id is not None:
                                correspondence[("bytetrack_to_botsort", key[0], int(byte_id))][int(key[1])].add(int(bot_id))
                        else:
                            flags.append("TRACKER_DISAGREEMENT")
                if detection.get("out_of_scope_candidate"):
                    flags.append("OUT_OF_SCOPE_CLASS_REVIEW")
                elif detection.get("project_class_id") is None:
                    flags.append("UNMAPPED_CLASS_REVIEW")
                if source_name == "yolo" and detection.get("raw_class_name") == "person":
                    flags.append("PEDESTRIAN_VS_RIDER_REVIEW")
                candidates.append(
                    {
                        "source": source_name,
                        **detection,
                        "detector_match": detector_match,
                        "other_tracker_match": other_tracker_match,
                        "review_flags": sorted(set(flags)),
                        "review_priority": "high_priority_review" if flags else "low_priority_review",
                    }
                )
                issue_counts.update(flags)
        frame_outputs.append({**yolo_row, "frame_flags": frame_flags, "candidates": candidates})
        issue_counts.update(frame_flags)

    switched_tracks: set[tuple[str, str, int]] = set()
    for track_key, per_frame in correspondence.items():
        partner_ids = {partner for partner_set in per_frame.values() for partner in partner_set}
        if len(partner_ids) > 1:
            switched_tracks.add(track_key)
    class_flips = {track_key for track_key, classes_seen in track_classes.items() if len(classes_seen) > 1}
    if switched_tracks:
        metadata["possible_id_switch_track_count"] = len(switched_tracks)
        metadata["possible_id_switch_tracks"] = [list(item) for item in sorted(switched_tracks)]

    for row in frame_outputs:
        frame_key = (str(row.get("segment_id") or row["video_id"]), int(row["frame_idx"]))
        for candidate in row["candidates"]:
            track_id = candidate.get("track_id")
            if track_id is None:
                continue
            source_name = candidate["source"]
            direction = "botsort_to_bytetrack" if source_name == "botsort" else "bytetrack_to_botsort" if source_name == "bytetrack" else ""
            if source_name in {"botsort", "bytetrack"} and (source_name, frame_key[0], int(track_id)) in class_flips:
                candidate["review_flags"].append("CLASS_FLIP")
                candidate["review_priority"] = "high_priority_review"
                issue_counts["CLASS_FLIP"] += 1
            if direction and (direction, frame_key[0], int(track_id)) in switched_tracks:
                candidate["review_flags"].append("POSSIBLE_ID_SWITCH")
                candidate["review_priority"] = "high_priority_review"
                issue_counts["POSSIBLE_ID_SWITCH"] += 1

    try:
        by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in frame_outputs:
            name = str(row.get("segment_id") or row["video_id"])
            by_file[name].append(row)
        for name, rows in by_file.items():
            path = output_root / f"{name}.jsonl"
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        metadata["issue_counts"] = dict(sorted(issue_counts.items()))
        metadata["status"] = "complete"
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        raise
    metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote fused review proposals to {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

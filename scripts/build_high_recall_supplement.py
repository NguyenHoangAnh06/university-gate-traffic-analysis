#!/usr/bin/env python3
"""Build additive, human-review-only candidates missed by the conservative layer."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


# Fixed per-box thresholds for the supplemental layer. The original conservative
# layer remains available; this layer trades additional false positives for
# better recall and is always imported additively with needs_review status.
SUPPLEMENT_CONFIDENCE = {
    "person": 0.45,
    "motorcycle": 0.25,
    "car": 0.30,
    "bus": 0.35,
    "truck": 0.35,
    "bicycle": 0.45,
}
CVAT_LABEL = {
    "person": "person_candidate",
    "motorcycle": "motorcycle",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "bicycle": "bicycle_out_of_scope",
}
PROJECT_CLASS_ID = {"person": None, "motorcycle": 1, "car": 2, "bus": 3, "truck": 4, "bicycle": None}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-9)


def build_supplement(
    raw_rows: list[dict[str, Any]],
    primary_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(raw_rows) != len(primary_rows):
        raise RuntimeError(f"Raw/primary frame counts differ: {len(raw_rows)} != {len(primary_rows)}")

    output: list[dict[str, Any]] = []
    kept_counts: Counter[str] = Counter()
    kept_frames: Counter[str] = Counter()
    dropped_duplicate_counts: Counter[str] = Counter()
    for frame_index, (raw, primary) in enumerate(zip(raw_rows, primary_rows)):
        if int(raw["frame_idx"]) != int(primary["frame_idx"]) or int(raw["source_frame_idx"]) != int(primary["source_frame_idx"]):
            raise RuntimeError(f"Source frame map differs at row {frame_index}")
        existing = list(primary.get("detections", []))
        candidates: list[dict[str, Any]] = []
        for detection in raw.get("detections", []):
            name = str(detection.get("raw_class_name", ""))
            confidence = float(detection.get("confidence", 0.0))
            if name not in CVAT_LABEL or confidence < SUPPLEMENT_CONFIDENCE.get(name, 1.0):
                continue
            if any(
                other.get("raw_class_name") == name
                and box_iou(detection["bbox_xyxy"], other["bbox_xyxy"]) >= 0.50
                for other in existing
            ):
                dropped_duplicate_counts[name] += 1
                continue
            if any(
                other.get("raw_class_name") == name
                and box_iou(detection["bbox_xyxy"], other["bbox_xyxy"]) >= 0.60
                for other in candidates
            ):
                dropped_duplicate_counts[name] += 1
                continue

            candidate = dict(detection)
            candidate["review_label"] = CVAT_LABEL[name]
            candidate["project_class_id"] = PROJECT_CLASS_ID[name]
            candidate["annotation_status"] = "high_recall_candidate_needs_review"
            candidate["high_recall_supplement"] = True
            candidate["human_class_review_required"] = name in {"person", "bicycle"}
            candidate["quality_flags"] = list(candidate.get("quality_flags", []))
            candidate["quality_flags"].append("high_recall_supplement_review_for_false_positive_and_box_quality")
            if name == "person":
                candidate["quality_flags"].append("decide_pedestrian_vs_rider")
            elif name == "bicycle":
                candidate["quality_flags"].append("out_of_scope_candidate_review_or_ignore")
            candidates.append(candidate)
            kept_counts[name] += 1
            kept_frames[name] += 1

        output.append({**raw, "detections": candidates, "proposal_status": "unverified_high_recall_supplement"})

    summary = {
        "status": "unverified_high_recall_supplement",
        "ground_truth": False,
        "purpose": "Add candidates below the conservative filter for human inspection; preserve existing CVAT labels and do not use as model evaluation data.",
        "confidence_floors": SUPPLEMENT_CONFIDENCE,
        "same_class_duplicate_iou_against_primary": 0.50,
        "same_class_duplicate_iou_within_supplement": 0.60,
        "boxes_added_by_class": dict(sorted(kept_counts.items())),
        "boxes_suppressed_as_duplicates_by_class": dict(sorted(dropped_duplicate_counts.items())),
        "candidate_boxes_total": sum(kept_counts.values()),
    }
    return output, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--video-id", action="append", help="Process selected videos; repeatable")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    run_root = project_dir / "predictions/draft_full_video_methods" / args.run_id
    raw_root = run_root / "tracktrack"
    primary_root = run_root / "tracktrack_review_ready"
    output_root = run_root / "tracktrack_high_recall_supplement"
    with (project_dir / "data/manifest.csv").open("r", newline="", encoding="utf-8-sig") as stream:
        video_ids = [row["video_id"] for row in csv.DictReader(stream)]
    selected_ids = args.video_id or video_ids
    if not set(selected_ids) <= set(video_ids):
        parser.error(f"Unknown video ids: {sorted(set(selected_ids) - set(video_ids))}")

    output_root.mkdir(parents=True, exist_ok=True)
    for video_id in selected_ids:
        raw_rows = read_jsonl(raw_root / f"{video_id}.jsonl")
        primary_rows = read_jsonl(primary_root / f"{video_id}.jsonl")
        supplement, summary = build_supplement(raw_rows, primary_rows)
        (output_root / f"{video_id}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in supplement),
            encoding="utf-8",
        )
        (output_root / f"{video_id}_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"{video_id}: added {summary['candidate_boxes_total']} high-recall candidates; {summary['boxes_suppressed_as_duplicates_by_class']} duplicates suppressed")

    print(f"High-recall supplement: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

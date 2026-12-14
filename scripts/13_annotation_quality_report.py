#!/usr/bin/env python3
"""Summarize completed, blind independent frame audits without scoring models."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


COUNT_FIELDS = (
    "independent_object_count",
    "matched_object_count",
    "missed_object_count",
    "false_positive_count",
    "wrong_class_count",
    "identity_mismatch_count",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def number(row: dict[str, str], field: str, context: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, ValueError) as exc:
        raise RuntimeError(f"{context}: {field} must be numeric") from exc
    if not math.isfinite(value):
        raise RuntimeError(f"{context}: {field} must be finite")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-sample", type=Path, default=Path("review/audit_sample_plan.csv"))
    parser.add_argument("--key", type=Path, default=Path("review/audit_sample_key.csv"), help="Private Gold-side audit key; do not share with the blind reviewer")
    parser.add_argument("--issues", type=Path, default=Path("review/review_issues.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/annotation_quality_report.md"))
    parser.add_argument("--allow-pending", action="store_true", help="Write a clearly marked progress report")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    sample_rows = read_csv(project_dir / args.audit_sample)
    if not sample_rows:
        raise SystemExit("The independent audit sample is empty; import Gold annotations and generate the sample first")
    key_rows = read_csv(project_dir / args.key)
    key_by_frame = {
        (row.get("segment_id", ""), row.get("frame_idx", "")): row
        for row in key_rows
    }
    sample_keys = {(row.get("segment_id", ""), row.get("frame_idx", "")) for row in sample_rows}
    if len(key_by_frame) != len(key_rows) or set(key_by_frame) != sample_keys:
        raise RuntimeError("Blind audit sample and private Gold key do not have identical unique frame coverage")
    reason_counts: Counter[str] = Counter(
        token for row in key_rows for token in row.get("reason", "").split(";") if token
    )

    complete_rows: list[dict[str, str]] = []
    pending = []
    counts_by_segment: dict[str, Counter[str]] = defaultdict(Counter)
    iou_medians: list[float] = []
    iou_p10s: list[float] = []
    for index, row in enumerate(sample_rows, start=2):
        context = f"audit sample row {index}"
        status = row.get("blind_reannotation_status", "").strip().lower()
        if status != "verified":
            pending.append((row.get("segment_id", ""), row.get("frame_idx", ""), status or "blank"))
            continue
        if not row.get("reviewer", "").strip():
            raise RuntimeError(f"{context}: verified audit frame has no reviewer")
        sample_key = (row.get("segment_id", ""), row.get("frame_idx", ""))
        gold_count = number(key_by_frame[sample_key], "gold_object_count", context)
        if gold_count < 0 or not gold_count.is_integer():
            raise RuntimeError(f"{context}: private Gold object count must be a nonnegative integer")
        values: dict[str, int] = {}
        for field in COUNT_FIELDS:
            value = number(row, field, context)
            if value < 0 or not value.is_integer():
                raise RuntimeError(f"{context}: {field} must be a nonnegative integer")
            values[field] = int(value)
        values["gold_object_count"] = int(gold_count)
        if values["missed_object_count"] > values["gold_object_count"]:
            raise RuntimeError(f"{context}: missed_object_count exceeds gold_object_count")
        if values["independent_object_count"] < values["false_positive_count"]:
            raise RuntimeError(f"{context}: false_positive_count exceeds independent_object_count")
        if values["matched_object_count"] > min(values["gold_object_count"], values["independent_object_count"]):
            raise RuntimeError(f"{context}: matched_object_count exceeds one of the annotation counts")
        if values["matched_object_count"]:
            median_iou = number(row, "box_iou_median", context)
            p10_iou = number(row, "box_iou_p10", context)
            if not 0 <= p10_iou <= median_iou <= 1:
                raise RuntimeError(f"{context}: expected 0 <= box_iou_p10 <= box_iou_median <= 1")
            iou_medians.append(median_iou)
            iou_p10s.append(p10_iou)
        elif row.get("box_iou_median", "").strip() or row.get("box_iou_p10", "").strip():
            raise RuntimeError(f"{context}: IoU summaries must be blank when no objects were matched")
        segment_id = row["segment_id"]
        for field, value in values.items():
            counts_by_segment[segment_id][field] += value
        counts_by_segment[segment_id]["frames"] += 1
        complete_rows.append(row)

    if pending and not args.allow_pending:
        preview = ", ".join(f"{segment}:{frame}={status}" for segment, frame, status in pending[:10])
        raise SystemExit(f"Independent audit is incomplete ({len(pending)} pending frames). First: {preview}")
    if not complete_rows:
        raise SystemExit("No independently audited frames are marked verified")

    issues = read_csv(project_dir / args.issues)
    severe_open = sum(
        1
        for row in issues
        if row.get("severity", "").strip().lower() in {"severe", "critical"}
        and row.get("status", "").strip().lower() not in {"closed", "resolved"}
    )
    if severe_open and not args.allow_pending:
        raise SystemExit(f"Cannot publish a complete annotation quality report with {severe_open} open severe/critical issues")
    gold_objects = sum(counts_by_segment[sid]["gold_object_count"] for sid in counts_by_segment)
    independently_annotated = sum(counts_by_segment[sid]["independent_object_count"] for sid in counts_by_segment)
    missed = sum(counts_by_segment[sid]["missed_object_count"] for sid in counts_by_segment)
    false_positives = sum(counts_by_segment[sid]["false_positive_count"] for sid in counts_by_segment)
    wrong_classes = sum(counts_by_segment[sid]["wrong_class_count"] for sid in counts_by_segment)
    identity_mismatches = sum(counts_by_segment[sid]["identity_mismatch_count"] for sid in counts_by_segment)
    completeness = (gold_objects - missed) / gold_objects if gold_objects else None
    false_positive_rate = false_positives / independently_annotated if independently_annotated else None
    class_error_rate = wrong_classes / gold_objects if gold_objects else None

    status = "DRAFT — audit incomplete or severe issues remain" if pending or severe_open else "COMPLETE"
    lines = [
        "# Independent annotation quality report",
        "",
        f"- Status: **{status}**",
        f"- Created (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"- Gold role: external test only; these statistics must not tune or select research models.",
        f"- Audited frames: {len(complete_rows)} / {len(sample_rows)}",
        f"- Pending frames: {len(pending)}",
        f"- Open severe/critical issues: {severe_open}",
        "",
        "## Aggregate audit measurements",
        "",
        f"- Gold objects in audited frames: {gold_objects}",
        f"- Independently drawn objects: {independently_annotated}",
        f"- Missed objects: {missed}",
        f"- False positives: {false_positives}",
        f"- Wrong classes: {wrong_classes}",
        f"- Identity mismatches: {identity_mismatches}",
        f"- Object completeness: {'n/a' if completeness is None else f'{completeness:.4%}'}",
        f"- False-positive fraction of independent boxes: {'n/a' if false_positive_rate is None else f'{false_positive_rate:.4%}'}",
        f"- Wrong-class fraction of Gold objects: {'n/a' if class_error_rate is None else f'{class_error_rate:.4%}'}",
        f"- Matched objects with box IoU measurements: {sum(counts_by_segment[sid]['matched_object_count'] for sid in counts_by_segment)}",
        f"- Median of per-frame median IoUs: {'n/a' if not iou_medians else f'{statistics.median(iou_medians):.4f}'}",
        f"- Median of per-frame p10 IoUs: {'n/a' if not iou_p10s else f'{statistics.median(iou_p10s):.4f}'}",
        "",
        "## By segment",
        "",
        "| Segment | Frames | Gold objects | Independent objects | Matched | Missed | False positives | Wrong class | ID mismatch |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for segment_id, counts in sorted(counts_by_segment.items()):
        lines.append(
            f"| {segment_id} | {counts['frames']} | {counts['gold_object_count']} | "
            f"{counts['independent_object_count']} | {counts['matched_object_count']} | "
            f"{counts['missed_object_count']} | {counts['false_positive_count']} | "
            f"{counts['wrong_class_count']} | {counts['identity_mismatch_count']} |"
        )
    lines.extend(
        [
            "",
            "## Sample strata represented",
            "",
            "| Stratum | Audited frames |",
            "|---|---:|",
        ]
    )
    for reason, count in sorted(reason_counts.items()):
        lines.append(f"| {reason} | {count} |")
    lines.extend(
        [
            "",
            "IoU summaries aggregate frame-level statistics entered by the independent reviewer; they are not object-level pooled IoU metrics.",
            "No quality threshold is declared passed by this report. Compare these measurements with the project’s prespecified audit criteria and close all severe issues before release.",
            "",
        ]
    )
    output_path = (project_dir / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {status} annotation QA report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

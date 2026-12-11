#!/usr/bin/env python3
"""Validate full-video flow GT and score event/count predictions."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scipy.optimize import linear_sum_assignment


DIRECTIONS = {"A_to_B", "B_to_A"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def parse_bool(value: str, context: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false", "1", "0"}:
        raise RuntimeError(f"{context}: expected a boolean, got {value!r}")
    return normalized in {"true", "1"}


def parse_polygon(value: str, context: str, width: int, height: int) -> list[tuple[float, float]]:
    try:
        raw_points = json.loads(value)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{context}: roi_polygon_json must be a JSON array of [x,y] points") from exc
    if not isinstance(raw_points, list) or len(raw_points) < 3:
        raise RuntimeError(f"{context}: ROI polygon needs at least three [x,y] points")

    points: list[tuple[float, float]] = []
    for index, point in enumerate(raw_points):
        if not isinstance(point, list) or len(point) != 2:
            raise RuntimeError(f"{context}: ROI point {index} must be [x,y]")
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"{context}: ROI point {index} has invalid coordinates") from exc
        if not math.isfinite(x) or not math.isfinite(y) or not (0 <= x <= width and 0 <= y <= height):
            raise RuntimeError(f"{context}: ROI point {index} is non-finite or outside {width}x{height}")
        points.append((x, y))

    if len(set(points)) < 3:
        raise RuntimeError(f"{context}: ROI polygon needs at least three distinct points")
    area_twice = sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
    )
    if abs(area_twice) <= 1e-6:
        raise RuntimeError(f"{context}: ROI polygon has zero area")
    return points


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Return true for points inside the polygon or on its boundary."""
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) <= 1e-6 and min(x1, x2) - 1e-6 <= x <= max(x1, x2) + 1e-6 and min(y1, y2) - 1e-6 <= y <= max(y1, y2) + 1e-6:
            return True
        if (y1 > y) != (y2 > y):
            crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < crossing_x:
                inside = not inside
    return inside


def validate_rois(
    rows: list[dict[str, str]], video_ids: set[str], video_sizes: dict[str, tuple[int, int]]
) -> dict[str, list[dict[str, str]]]:
    rois: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_line_ids: set[tuple[str, str]] = set()
    for row in rows:
        rois[row.get("video_id", "")].append(row)
    if set(rois) != video_ids:
        raise RuntimeError(f"ROI table coverage mismatch: missing={sorted(video_ids - set(rois))}, extra={sorted(set(rois) - video_ids)}")
    for video_id, video_rows in rois.items():
        for row in video_rows:
            line_id = row.get("line_id", "").strip()
            if not line_id:
                raise RuntimeError(f"{video_id}: every ROI row must identify its count line")
            line_key = (video_id, line_id)
            if line_key in seen_line_ids:
                raise RuntimeError(f"{video_id}: duplicate line_id {line_id!r}")
            seen_line_ids.add(line_key)
            if row.get("status", "").strip().lower() != "verified" or not row.get("reviewer", "").strip():
                raise RuntimeError(f"{video_id}/{line_id}: ROI/line configuration is not reviewer-verified")
            if not row.get("direction_a_to_b_definition", "").strip():
                raise RuntimeError(f"{video_id}/{line_id}: missing A-to-B direction definition")
            if not row.get("anchor_point", "").strip():
                raise RuntimeError(f"{video_id}/{line_id}: missing anchor_point policy")
            width, height = video_sizes[video_id]
            polygon_json = row.get("roi_polygon_json", "").strip()
            polygon = parse_polygon(polygon_json, f"{video_id}/{line_id}", width, height) if polygon_json else None
            try:
                x1, y1, x2, y2 = (
                    float(row[field])
                    for field in ("line_start_x", "line_start_y", "line_end_x", "line_end_y")
                )
            except (KeyError, ValueError) as exc:
                raise RuntimeError(f"{video_id}/{line_id}: invalid count-line coordinates") from exc
            if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
                raise RuntimeError(f"{video_id}/{line_id}: non-finite count-line coordinate")
            if (x1, y1) == (x2, y2) or not (
                0 <= x1 < width and 0 <= x2 < width and 0 <= y1 < height and 0 <= y2 < height
            ):
                raise RuntimeError(f"{video_id}/{line_id}: count line is degenerate or outside {width}x{height}")
            if polygon and (not point_in_polygon((x1, y1), polygon) or not point_in_polygon((x2, y2), polygon)):
                raise RuntimeError(f"{video_id}/{line_id}: both count-line endpoints must lie inside or on the verified ROI")
    anchors = {row["anchor_point"].strip() for video_rows in rois.values() for row in video_rows}
    if len(anchors) != 1:
        raise RuntimeError(f"Anchor-point policy must be consistent across the benchmark: {sorted(anchors)}")
    return rois


def validate_events(
    events: list[dict[str, str]],
    video_ids: set[str],
    durations_ms: dict[str, float],
    rois: dict[str, list[dict[str, str]]],
    require_verified: bool,
) -> list[dict[str, Any]]:
    seen_ids: set[tuple[str, str]] = set()
    output: list[dict[str, Any]] = []
    for line_no, row in enumerate(events, start=2):
        context = f"event CSV row {line_no}"
        video_id = row.get("video_id", "")
        if video_id not in video_ids:
            raise RuntimeError(f"{context}: undeclared video_id {video_id!r}")
        event_id = row.get("event_id", "").strip()
        if not event_id:
            raise RuntimeError(f"{context}: event_id is blank")
        unique_key = (video_id, event_id)
        if unique_key in seen_ids:
            raise RuntimeError(f"{context}: duplicate event_id {unique_key}")
        seen_ids.add(unique_key)
        try:
            timestamp = float(row["event_time_ms"])
            class_id = int(row["class_id"])
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f"{context}: invalid event_time_ms or class_id") from exc
        if not math.isfinite(timestamp) or not 0 <= timestamp <= durations_ms[video_id]:
            raise RuntimeError(f"{context}: event time {timestamp!r} is outside video duration")
        if class_id not in range(5):
            raise RuntimeError(f"{context}: class_id must be 0..4")
        direction = row.get("direction", "")
        if direction not in DIRECTIONS:
            raise RuntimeError(f"{context}: direction must be one of {sorted(DIRECTIONS)}")
        if row.get("line_id", "") not in {item["line_id"] for item in rois[video_id]}:
            raise RuntimeError(f"{context}: line_id does not match a verified line for this video")
        if require_verified:
            if not parse_bool(row.get("verified", ""), context):
                raise RuntimeError(f"{context}: reference event is not verified")
            if not row.get("reviewer", "").strip():
                raise RuntimeError(f"{context}: verified event has no reviewer")
        output.append(
            {
                "video_id": video_id,
                "event_id": event_id,
                "event_time_ms": timestamp,
                "class_id": class_id,
                "direction": direction,
                "line_id": row["line_id"],
            }
        )
    return output


def validate_flow_review_log(
    rows: list[dict[str, str]],
    rois: dict[str, list[dict[str, str]]],
    durations_ms: dict[str, float],
    gold_events: list[dict[str, Any]],
) -> None:
    reviewed: dict[tuple[str, str], dict[str, str]] = {}
    for line_no, row in enumerate(rows, start=2):
        context = f"flow review log row {line_no}"
        key = (row.get("video_id", ""), row.get("line_id", ""))
        if key in reviewed:
            raise RuntimeError(f"{context}: duplicate video_id/line_id {key}")
        if key[0] not in rois or key[1] not in {line["line_id"] for line in rois.get(key[0], [])}:
            raise RuntimeError(f"{context}: review log references an unverified count line {key}")
        if row.get("review_status", "").strip().lower() != "verified" or not row.get("reviewer", "").strip():
            raise RuntimeError(f"{context}: full-video review is not verified or has no reviewer")
        if not row.get("review_method", "").strip():
            raise RuntimeError(f"{context}: review_method is required")
        try:
            start_ms = float(row["reviewed_start_ms"])
            end_ms = float(row["reviewed_end_ms"])
            event_count = int(row["event_count"])
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f"{context}: invalid review range or event_count") from exc
        if not math.isfinite(start_ms) or not math.isfinite(end_ms) or event_count < 0:
            raise RuntimeError(f"{context}: invalid review range or negative event_count")
        if abs(start_ms) > 1.0 or abs(end_ms - durations_ms[key[0]]) > 1.0:
            raise RuntimeError(f"{context}: review coverage must include the full video duration")
        try:
            no_events_confirmed = parse_bool(row.get("no_events_confirmed", ""), context)
        except RuntimeError as exc:
            raise RuntimeError(f"{context}: invalid no_events_confirmed") from exc
        actual_count = sum(
            1
            for event in gold_events
            if event["video_id"] == key[0] and event["line_id"] == key[1]
        )
        if event_count != actual_count:
            raise RuntimeError(f"{context}: event_count={event_count}, but the verified event ledger contains {actual_count}")
        if no_events_confirmed != (event_count == 0):
            raise RuntimeError(f"{context}: no_events_confirmed must be true exactly when event_count is zero")
        reviewed[key] = row

    expected_keys = {
        (video_id, line["line_id"])
        for video_id, lines in rois.items()
        for line in lines
    }
    if set(reviewed) != expected_keys:
        raise RuntimeError(
            f"Flow review log coverage mismatch: missing={sorted(expected_keys - set(reviewed))}, "
            f"extra={sorted(set(reviewed) - expected_keys)}"
        )


def matching_pairs(
    gt: list[dict[str, Any]],
    pred: list[dict[str, Any]],
    tolerance_ms: float,
    require_direction: bool,
) -> list[tuple[int, int]]:
    if not gt or not pred:
        return []
    # Penalize disallowed pairs inside the assignment so a nearby wrong-direction
    # event cannot steal a prediction from a valid same-direction match.
    max_matches = min(len(gt), len(pred))
    invalid_cost = (max_matches + 1) * (tolerance_ms + 1.0)
    costs = []
    for gold_event in gt:
        row_costs = []
        for predicted_event in pred:
            delta = abs(gold_event["event_time_ms"] - predicted_event["event_time_ms"])
            direction_ok = not require_direction or gold_event["direction"] == predicted_event["direction"]
            row_costs.append(delta if delta <= tolerance_ms and direction_ok else invalid_cost)
        costs.append(row_costs)
    rows, cols = linear_sum_assignment(costs)
    pairs: list[tuple[int, int]] = []
    for i, j in zip(rows.tolist(), cols.tolist()):
        if costs[i][j] != invalid_cost:
            pairs.append((i, j))
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="Predicted crossing events CSV")
    parser.add_argument("--validate-only", action="store_true", help="Validate human reference coverage without scoring predictions")
    parser.add_argument("--gold", type=Path, default=Path("gt/flow_events.csv"))
    parser.add_argument("--rois", type=Path, default=Path("review/flow_rois.csv"))
    parser.add_argument("--review-log", type=Path, default=Path("review/flow_review_log.csv"))
    parser.add_argument("--tolerance-ms", type=float, default=1000)
    parser.add_argument("--time-bin-sec", type=int, default=60)
    parser.add_argument("--output-prefix", type=Path, default=Path("reports/flow_evaluation"))
    args = parser.parse_args()
    if not math.isfinite(args.tolerance_ms) or args.tolerance_ms < 0 or args.time_bin_sec < 1:
        parser.error("--tolerance-ms must be nonnegative and --time-bin-sec positive")

    project_dir = Path(__file__).resolve().parents[1]
    manifest = read_csv(project_dir / "data/manifest.csv")
    video_ids = {row["video_id"] for row in manifest}
    durations_ms = {row["video_id"]: float(row["duration_sec"]) * 1000 for row in manifest}
    video_sizes = {row["video_id"]: (int(row["width"]), int(row["height"])) for row in manifest}
    rois = validate_rois(read_csv(project_dir / args.rois), video_ids, video_sizes)
    gold = validate_events(read_csv(project_dir / args.gold), video_ids, durations_ms, rois, require_verified=True)
    validate_flow_review_log(read_csv(project_dir / args.review_log), rois, durations_ms, gold)
    if args.validate_only:
        print(
            f"Flow reference validation passed: {len(rois)} videos, "
            f"{sum(len(lines) for lines in rois.values())} verified lines, {len(gold)} verified events"
        )
        return 0
    if args.predictions is None:
        parser.error("--predictions is required unless --validate-only is used")
    predictions = validate_events(read_csv(project_dir / args.predictions), video_ids, durations_ms, rois, require_verified=False)

    count_bin_ms = args.time_bin_sec * 1000
    bins_by_video = {
        video_id: max(1, math.ceil(duration_ms / count_bin_ms))
        for video_id, duration_ms in durations_ms.items()
    }

    def event_bin(event: dict[str, Any]) -> int:
        # Keep an event timestamp equal to the video duration in the final bin.
        return min(
            int(event["event_time_ms"] // count_bin_ms),
            bins_by_video[event["video_id"]] - 1,
        )

    gt_counts: Counter[tuple[str, int, str, int, str]] = Counter()
    pred_counts: Counter[tuple[str, int, str, int, str]] = Counter()
    for event in gold:
        time_bin = event_bin(event)
        gt_counts[(event["video_id"], event["class_id"], event["direction"], time_bin, event["line_id"])] += 1
    for event in predictions:
        time_bin = event_bin(event)
        pred_counts[(event["video_id"], event["class_id"], event["direction"], time_bin, event["line_id"])] += 1

    count_rows: list[dict[str, Any]] = []
    absolute_errors: list[int] = []
    sum_absolute_error = 0
    # Include zero-zero bins so MAE is over the complete reviewed duration,
    # rather than only the bins where either side recorded an event.
    all_keys = {
        (video_id, class_id, direction, time_bin, line["line_id"])
        for video_id, lines in rois.items()
        for line in lines
        for class_id in range(5)
        for direction in sorted(DIRECTIONS)
        for time_bin in range(bins_by_video[video_id])
    }
    all_keys.update(gt_counts)
    all_keys.update(pred_counts)
    for key in all_keys:
        gt_count, pred_count = gt_counts[key], pred_counts[key]
        error = abs(gt_count - pred_count)
        sum_absolute_error += error
        absolute_errors.append(error)
        count_rows.append(
            {
                "video_id": key[0],
                "class_id": key[1],
                "direction": key[2],
                "time_bin_start_ms": key[3] * count_bin_ms,
                "line_id": key[4],
                "gt_count": gt_count,
                "predicted_count": pred_count,
                "absolute_error": error,
            }
        )

    direction_groups: dict[tuple[str, int, str], tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for event in gold:
        direction_groups.setdefault((event["video_id"], event["class_id"], event["line_id"]), ([], []))[0].append(event)
    for event in predictions:
        direction_groups.setdefault((event["video_id"], event["class_id"], event["line_id"]), ([], []))[1].append(event)
    direction_matches = 0
    correct_directions = 0
    directional_tp = 0
    for gt_group, pred_group in direction_groups.values():
        time_pairs = matching_pairs(gt_group, pred_group, args.tolerance_ms, require_direction=False)
        direction_matches += len(time_pairs)
        correct_directions += sum(gt_group[i]["direction"] == pred_group[j]["direction"] for i, j in time_pairs)
        directional_tp += len(matching_pairs(gt_group, pred_group, args.tolerance_ms, require_direction=True))

    precision = directional_tp / len(predictions) if predictions else (1.0 if not gold else 0.0)
    recall = directional_tp / len(gold) if gold else (1.0 if not predictions else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_role": "external_test_only",
        "gold_events": len(gold),
        "predicted_events": len(predictions),
        "verified_count_lines": sum(len(lines) for lines in rois.values()),
        "full_video_review_log": str(args.review_log),
        "matching_tolerance_ms": args.tolerance_ms,
        "count_bin_seconds": args.time_bin_sec,
        "count_groups": len(count_rows),
        "count_groups_with_events": sum(
            1 for row in count_rows if row["gt_count"] or row["predicted_count"]
        ),
        "count_mae_definition": (
            "Mean absolute count error over every video x verified line x class_id(0..4) "
            "x direction(A_to_B/B_to_A) x time bin, including zero-zero bins; "
            "the final bin may be partial and events exactly at video duration use that final bin."
        ),
        "count_mae": (sum(absolute_errors) / len(count_rows)) if count_rows else 0.0,
        "relative_count_error": sum_absolute_error / len(gold) if gold else None,
        "direction_accuracy_on_time_matched_events": correct_directions / direction_matches if direction_matches else None,
        "direction_matched_events": direction_matches,
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
        "prediction_input": str(args.predictions),
        "gold_input": str(args.gold),
    }
    prefix = (project_dir / args.output_prefix).resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with Path(f"{prefix}_counts.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(count_rows[0]) if count_rows else [
            "video_id", "class_id", "direction", "time_bin_start_ms", "line_id", "gt_count", "predicted_count", "absolute_error"
        ])
        writer.writeheader()
        writer.writerows(count_rows)
    Path(f"{prefix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

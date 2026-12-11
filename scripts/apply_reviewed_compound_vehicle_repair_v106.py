"""Remove a verified two-motorcycle compound box on exact VUTM_002 frames."""

import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v105"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v106"
STAGING = ROOT / "botsort_by_class_60_repaired_v106.partial"
VIDEO = "vutm_002"
DROP_ID = 34687
KEEP_IDS = (33487, 1669)
FRAMES = [1068, 1069, 1070, 1071, 1072, 1073, 1074, 1075, 1076, 1077, 1117, 1118, 1120]


def intersection(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def coverage(box, enclosing):
    return intersection(box, enclosing) / max(area(box), 1.0)


def iou(a, b):
    overlap = intersection(a, b)
    return overlap / max(area(a) + area(b) - overlap, 1.0)


def validate_source_frame(video, frame_index, rows):
    if video != VIDEO or frame_index not in FRAMES:
        return None
    by_id = {}
    for row in rows:
        track_id = row.get("track_id")
        if track_id in {DROP_ID, *KEEP_IDS}:
            if track_id in by_id:
                raise AssertionError(f"Repeated track ID {track_id} at {video}:{frame_index}")
            by_id[track_id] = row
    if set(by_id) != {DROP_ID, *KEEP_IDS}:
        raise AssertionError(f"Missing compound constituent at {video}:{frame_index}: {sorted(by_id)}")
    if any(by_id[t]["class"] != "motorcycle" for t in by_id):
        raise AssertionError(f"Unexpected class at {video}:{frame_index}")
    composite = by_id[DROP_ID]
    upper, lower = (by_id[t] for t in KEEP_IDS)
    linked_ids = {
        row.get(field)
        for row in rows
        for field in ("rider_vehicle_track_id", "bicycle_rider_track_id")
    }
    if DROP_ID in linked_ids:
        raise AssertionError(f"Compound track is linked to a rider at {video}:{frame_index}")
    upper_coverage = coverage(upper["xyxy"], composite["xyxy"])
    lower_coverage = coverage(lower["xyxy"], composite["xyxy"])
    constituent_iou = iou(upper["xyxy"], lower["xyxy"])
    if upper_coverage < 0.95 or lower_coverage < 0.48 or constituent_iou >= 0.05:
        raise AssertionError(
            f"Source geometry changed at {video}:{frame_index}: "
            f"upper coverage={upper_coverage:.3f}, lower coverage={lower_coverage:.3f}, "
            f"constituent IoU={constituent_iou:.3f}"
        )
    return {
        "frame": frame_index,
        "removed_track_id": DROP_ID,
        "retained_track_ids": list(KEEP_IDS),
        "removed_box": composite,
        "upper_constituent_coverage": round(upper_coverage, 4),
        "lower_constituent_coverage": round(lower_coverage, 4),
        "constituent_iou": round(constituent_iou, 4),
    }


def expected_rows(video, frame_index, rows):
    if video != VIDEO or frame_index not in FRAMES:
        return rows
    return [row for row in rows if row.get("track_id") != DROP_ID]


def main():
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT} or {STAGING}")
    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 source videos, got {len(source_files)}")

    STAGING.mkdir()
    edits = []
    track_counts = Counter()
    videos = frames = input_boxes = output_boxes = 0
    for source_path in source_files:
        video = source_path.stem
        target_path = STAGING / source_path.name
        videos += 1
        with source_path.open(encoding="utf-8") as src, target_path.open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record["canonical_frame_index"]) != frame_index:
                    raise AssertionError(f"Noncanonical frame at {video}:{frame_index}")
                rows = record["detections"]
                input_boxes += len(rows)
                track_counts.update(
                    row["track_id"] for row in rows
                    if video == VIDEO and row.get("track_id") == DROP_ID
                )
                edit = validate_source_frame(video, frame_index, rows)
                if edit:
                    edits.append(edit)
                kept = expected_rows(video, frame_index, rows)
                if len(kept) != len(rows) and not edit:
                    raise AssertionError(f"Unexpected row removal at {video}:{frame_index}")
                record["detections"] = kept
                output_boxes += len(kept)
                frames += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if len(edits) != len(FRAMES) or [row["frame"] for row in edits] != FRAMES:
        raise AssertionError(f"Unexpected edit frames: {[row['frame'] for row in edits]}")
    if (videos, frames, input_boxes, output_boxes) != (13, 26667, 2174230, 2174217):
        raise AssertionError(
            f"Unexpected totals: {videos=} {frames=} {input_boxes=} {output_boxes=}"
        )
    if track_counts[DROP_ID] != 36:
        raise AssertionError(f"Expected 36 source observations for {DROP_ID}, got {track_counts[DROP_ID]}")

    # Independently compare every produced JSONL row against the sole approved edit.
    changed_rows = 0
    for source_path in source_files:
        video = source_path.stem
        target_path = STAGING / source_path.name
        with source_path.open(encoding="utf-8") as src, target_path.open(encoding="utf-8") as dst:
            for frame_index, (source_line, target_line) in enumerate(zip(src, dst)):
                before, after = json.loads(source_line), json.loads(target_line)
                expected = expected_rows(video, frame_index, before["detections"])
                if before.get("canonical_frame_index") != after.get("canonical_frame_index"):
                    raise AssertionError(f"Frame map changed at {video}:{frame_index}")
                if after["detections"] != expected:
                    raise AssertionError(f"Unexpected annotation change at {video}:{frame_index}")
                if expected != before["detections"]:
                    changed_rows += len(before["detections"]) - len(expected)
                ids = [row.get("track_id") for row in after["detections"] if row.get("track_id") is not None]
                if len(ids) != len(set(ids)):
                    raise AssertionError(f"Duplicate track ID within frame at {video}:{frame_index}")
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if changed_rows != len(FRAMES):
        raise AssertionError(f"Expected exactly {len(FRAMES)} removed rows, got {changed_rows}")

    audit = {
        "status": "passed",
        "version": 106,
        "parent_version": 105,
        "videos": videos,
        "frames": frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_compound_box_observations": changed_rows,
        "edit": {
            "video": VIDEO,
            "class": "motorcycle",
            "removed_track_id": DROP_ID,
            "retained_constituent_track_ids": list(KEEP_IDS),
            "frames": FRAMES,
            "source_review": "gap_redetection_review/nested_v105_33487_34687_context/detail.jpg",
            "evidence": edits,
        },
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only the listed 13 compound motorcycle rows were removed",
            "both distinct motorcycle constituent tracks remain in every edited frame",
            "all other classes, boxes, confidence values, IDs, ordering, and frame records are unchanged",
            "no tracked ID is duplicated within a frame after the repair",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.replace(OUTPUT)
    print(json.dumps({k: audit[k] for k in (
        "status", "videos", "frames", "input_boxes", "output_boxes", "removed_compound_box_observations"
    )}, indent=2))


if __name__ == "__main__":
    main()

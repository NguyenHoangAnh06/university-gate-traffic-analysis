"""Prepare the visually reviewed NEU001 motorcycle fragment correction V127."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v126"
OUTPUT = GAP / "neu001_track_fragment_decision_v127.json"
VIDEO = "neu_001"
KEEP = 67105
DROP = 65749
CLASS = "motorcycle"
REMAP_FRAMES = list(range(1462, 1496)) + list(range(1499, 1521))
SUPPRESS_FRAMES = [1496, 1497]


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def coverage(inner, outer):
    width = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return width * height / max(area(inner), 1.0)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    path = SOURCE / f"{VIDEO}.jsonl"
    observed_drop, observed_keep = [], []
    co_present, rows_by_frame = [], {}
    association_remaps = []
    with path.open(encoding="utf-8") as stream:
        for frame, line in enumerate(stream):
            record = json.loads(line)
            if int(record.get("canonical_frame_index", -1)) != frame:
                raise AssertionError(f"Noncanonical frame at {VIDEO}:{frame}")
            rows = record["detections"]
            keep_rows = [(i, r) for i, r in enumerate(rows) if r.get("track_id") == KEEP]
            drop_rows = [(i, r) for i, r in enumerate(rows) if r.get("track_id") == DROP]
            if keep_rows:
                observed_keep.append(frame)
            if drop_rows:
                observed_drop.append(frame)
            if keep_rows and drop_rows:
                co_present.append(frame)
            if frame in set(REMAP_FRAMES + SUPPRESS_FRAMES):
                rows_by_frame[frame] = rows
                for row_index, row in enumerate(rows):
                    for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                        if row.get(field) == DROP:
                            association_remaps.append({
                                "video": VIDEO, "frame": frame, "row_index": row_index,
                                "track_id": row.get("track_id"), "field": field,
                                "from_track_id": DROP, "to_track_id": KEEP,
                            })

    expected_drop = sorted(REMAP_FRAMES + SUPPRESS_FRAMES)
    if observed_drop != expected_drop:
        raise AssertionError(f"Unexpected ID {DROP} lifetime: {observed_drop}")
    if co_present != SUPPRESS_FRAMES:
        raise AssertionError(f"Unexpected co-presence frames for {KEEP}/{DROP}: {co_present}")
    if not set(REMAP_FRAMES + SUPPRESS_FRAMES) <= set(rows_by_frame):
        raise AssertionError("Missing reviewed fragment frames")

    for frame in REMAP_FRAMES:
        rows = rows_by_frame[frame]
        source_rows = [r for r in rows if r.get("track_id") == DROP]
        if len(source_rows) != 1 or source_rows[0].get("class") != CLASS:
            raise AssertionError(f"Alternate missing/class mismatch at {VIDEO}:{frame}")
        if any(r.get("track_id") == KEEP for r in rows):
            raise AssertionError(f"Keeper unexpectedly co-present at remap frame {VIDEO}:{frame}")

    suppression_records = []
    for frame in SUPPRESS_FRAMES:
        rows = rows_by_frame[frame]
        keep_rows = [r for r in rows if r.get("track_id") == KEEP]
        drop_rows = [r for r in rows if r.get("track_id") == DROP]
        if len(keep_rows) != 1 or len(drop_rows) != 1:
            raise AssertionError(f"Expected one nested pair at {VIDEO}:{frame}")
        keeper, duplicate = keep_rows[0], drop_rows[0]
        if keeper.get("class") != CLASS or duplicate.get("class") != CLASS:
            raise AssertionError(f"Class mismatch at {VIDEO}:{frame}")
        ratio = area(keeper["xyxy"]) / max(area(duplicate["xyxy"]), 1.0)
        cover = coverage(duplicate["xyxy"], keeper["xyxy"])
        if cover < 0.90 or ratio < 1.20:
            raise AssertionError(f"Nested duplicate geometry not confirmed at {VIDEO}:{frame}")
        suppression_records.append({
            "video": VIDEO, "frame": frame,
            "keep_track_id": KEEP, "drop_track_id": DROP,
            "coverage_of_dropped_box": round(cover, 4),
            "keeper_to_duplicate_area_ratio": round(ratio, 4),
        })

    operation = {
        "video": VIDEO, "class": CLASS,
        "from_track_id": DROP, "to_track_id": KEEP,
        "frames": REMAP_FRAMES,
        "expected_observations": len(REMAP_FRAMES),
        "visual_review_status": "high_confidence_same_object_fragment",
        "operation_type": "local_same_object_fragment_and_gap_reacquisition",
        "reason": (
            "ID 65749 follows the same red/black motorcycle from f1462 through f1520; "
            "ID 67105 is observed on the same object at f1496-f1498 and reacquires it at f1521+. "
            "The only co-present boxes are f1496-f1497, where the smaller 65749 box is a nested partial duplicate."
        ),
    }
    suppressions = [{
        "video": VIDEO, "class": CLASS,
        "keep_track_id": KEEP, "drop_track_id": DROP,
        "frames": SUPPRESS_FRAMES, "expected_removed_rows": len(SUPPRESS_FRAMES),
        "visual_review_status": "high_confidence_nested_partial_duplicate",
        "reason": "At f1496-f1497 the smaller 65749 box is fully nested inside the larger 67105 box on the same motorcycle.",
        "geometry_preflight": suppression_records,
    }]
    changed_frames = len(set(REMAP_FRAMES) | set(SUPPRESS_FRAMES))
    decision = {
        "source_version": 126, "target_version": 127,
        "reviewed_bridges": [operation],
        "reviewed_suppressions": suppressions,
        "association_remaps": sorted(association_remaps, key=lambda r: (r["frame"], r["row_index"], r["field"])),
        "expected_remapped_observations": len(REMAP_FRAMES),
        "expected_removed_rows": len(SUPPRESS_FRAMES),
        "expected_changed_video_frame_pairs": changed_frames,
        "not_applied": [
            {"video": "vutm_001", "from_track_id": 71437, "to_track_id": 63553,
             "reason": "Independent reviewers found these are two adjacent motorcycles; broad boxes overlap."},
            {"video": "vutm_002", "from_track_id": 55801, "to_track_id": 55327,
             "reason": "Four-frame prefix box spans neighboring parked bikes; keep separate pending human review."},
            {"video": "ptit_001", "from_track_id": 3914, "to_track_id": 4028,
             "reason": "IDs co-occur at the boundary with offset boxes; identity/duplicate status unresolved."},
        ],
        "evidence": [
            "gap_redetection_review/internal_gap_visual_review_v126_round3/neu001_67105_65749_context.jpg",
            "gap_redetection_review/internal_gap_visual_review_v126_round3/page_03.jpg",
            "gap_redetection_review/internal_gap_visual_review_v126_round3/summary.json",
        ],
    }
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision_file": str(OUTPUT), "remapped_observations": len(REMAP_FRAMES),
        "removed_partial_boxes": len(SUPPRESS_FRAMES), "changed_frames": changed_frames,
        "association_remaps": len(association_remaps), "co_present_frames": co_present,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

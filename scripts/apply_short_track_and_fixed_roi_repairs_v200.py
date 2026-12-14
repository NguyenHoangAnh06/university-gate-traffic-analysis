"""Apply high-consensus V201 short-track and recurring fixed-ROI repairs."""

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v199"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v200"
STAGING = ROOT / "botsort_by_class_60_repaired_v200.partial"

# Exact short tracklets confirmed as duplicates / wrong-class rider boxes.
SHORT_DELETE_IDS = {
    ("vutm_001", 1787, 91692),
    ("neu_003", 765, 46692), ("neu_003", 766, 46692),
    ("vutm_002", 1295, 48768), ("vutm_002", 1296, 48768),
    ("vutm_002", 2497, 2990),
    ("hust_001", 636, 833),
}

FASCIA = (1470.0, 340.0, 1520.0, 375.0)
EDGE_FIXTURE = (1904.0, 828.0, 1920.0, 872.0)


def intersects(box, roi):
    return min(box[2], roi[2]) > max(box[0], roi[0]) and min(box[3], roi[3]) > max(box[1], roi[1])


def removal_reason(video, frame, row):
    if video == "hust_003" and 817 <= frame <= 860 and row.get("class") == "person" and intersects(row["xyxy"], FASCIA):
        return "fixed_gatehouse_fascia_person_fp"
    if video == "hust_001" and 1455 <= frame <= 1480 and row.get("class") in {"person", "bicycle", "motorcycle"} and intersects(row["xyxy"], EDGE_FIXTURE):
        return "fixed_edge_fixture_class_flicker"
    if (video, frame, row.get("track_id")) in SHORT_DELETE_IDS:
        return "reviewed_short_duplicate_or_rider_box"
    return None


def make_audit(input_frames, input_boxes, output_boxes, removed_rows, tracked_removed, reasons, changed_pairs, per_video):
    return {
        "status": "passed",
        "version": 200,
        "parent_version": 199,
        "videos": 13,
        "frames": input_frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_rows": removed_rows,
        "removed_tracked_rows": tracked_removed,
        "removed_untracked_rows": removed_rows - tracked_removed,
        "changed_video_frame_pairs": len(changed_pairs),
        "changes_by_video": per_video,
        "removed_rows_by_reason": dict(reasons),
        "fixed_roi_repairs": [
            {
                "video": "hust_003", "frames": [817, 860], "class": "person",
                "roi_xyxy": list(FASCIA), "removed_rows": reasons["fixed_gatehouse_fascia_person_fp"],
                "basis": "Three independent visual passes confirmed all 55 boxes hit fixed dark gatehouse fascia marks; no real walker enters this narrow roof strip.",
            },
            {
                "video": "hust_001", "frames": [1455, 1480], "classes": ["person", "bicycle", "motorcycle"],
                "roi_xyxy": list(EDGE_FIXTURE), "removed_rows": reasons["fixed_edge_fixture_class_flicker"],
                "basis": "Three visual passes confirmed the same pixel-stationary wall fixture; detector flips class among bicycle, motorcycle, and person while real road users move outside the ROI.",
            },
        ],
        "short_track_repairs": [
            {"video": "vutm_001", "class": "person", "track_id": 91692, "frames": [1787], "reason": "nested duplicate person box on rider already covered by ID90732 and motorcycle ID19; rider is not a separate pedestrian under project policy"},
            {"video": "neu_003", "class": "person", "track_id": 46692, "frames": [765, 766], "reason": "person-class rider duplicate; f766 exactly coincides with a motorcycle detection and no distinct walking person is visible"},
            {"video": "vutm_002", "class": "person", "track_id": 48768, "frames": [1295, 1296], "reason": "nested head/upper-body duplicate on a rider already covered by longer person track ID48420; no distinct walking person"},
            {"video": "vutm_002", "class": "car", "track_id": 2990, "frames": [2497], "reason": "partial duplicate box of the same white car tracked by ID2948 across f2495-f2499"},
            {"video": "hust_001", "class": "bicycle", "track_id": 833, "frames": [636], "reason": "out-of-scope bicycle-class duplicate of continuing motorcycle ID10837; same-frame boxes have IoU 0.938"},
        ],
        "checks": [
            "only the two visually confirmed fixed ROIs and seven exact short-track duplicate rows were removed",
            "no real moving person, car, or motorcycle outside the reviewed ROIs was changed",
            "all 13 videos and 26,667 canonical frames were retained",
            "all remaining detections, IDs, classes, confidences, coordinates, and metadata reconstruct from V199",
            "independent frame-by-frame reconstruction passed",
        ],
    }


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V200 output/staging already exists; refusing to overwrite")
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 199:
        raise AssertionError("V199 source integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, found {len(files)}")

    input_frames = input_boxes = output_boxes = removed = tracked_removed = 0
    reasons = Counter()
    changed_pairs = set()
    per_video = defaultdict(Counter)
    seen_short_deletes = set()
    STAGING.mkdir()
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                input_frames += 1
                input_boxes += len(record["detections"])
                kept = []
                changed = False
                for row in record["detections"]:
                    reason = removal_reason(video, frame, row)
                    if reason is None:
                        kept.append(row)
                        continue
                    if reason == "reviewed_short_duplicate_or_rider_box":
                        key = (video, frame, row.get("track_id"))
                        if key in seen_short_deletes:
                            raise AssertionError(f"Duplicate short-delete key: {key}")
                        seen_short_deletes.add(key)
                    reasons[reason] += 1
                    per_video[video][reason] += 1
                    removed += 1
                    if row.get("track_id") is not None:
                        tracked_removed += 1
                    changed = True
                if changed:
                    record["detections"] = kept
                    changed_pairs.add((video, frame))
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                output_boxes += len(kept)

    if seen_short_deletes != SHORT_DELETE_IDS:
        raise AssertionError(f"Short track deletions not all found: expected {SHORT_DELETE_IDS}, got {seen_short_deletes}")
    expected = {
        "input_frames": 26667,
        "input_boxes": 2163075,
        "output_boxes": 2162981,
        "removed_rows": 94,
        "tracked_removed": 23,
        "changed_frame_pairs": 62,
        "fascia_rows": 55,
        "edge_fixture_rows": 32,
        "short_rows": 7,
    }
    actual = {
        "input_frames": input_frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_rows": removed,
        "tracked_removed": tracked_removed,
        "changed_frame_pairs": len(changed_pairs),
        "fascia_rows": reasons["fixed_gatehouse_fascia_person_fp"],
        "edge_fixture_rows": reasons["fixed_edge_fixture_class_flicker"],
        "short_rows": reasons["reviewed_short_duplicate_or_rider_box"],
    }
    if actual != expected:
        raise AssertionError(f"Unexpected V200 totals: {actual}")

    # Independent reconstruction using only the declared removal predicate.
    checked_frames = checked_boxes = 0
    for source_path in files:
        video = source_path.stem
        with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                before = json.loads(before_line)
                expected_rows = [row for row in before["detections"] if removal_reason(video, frame, row) is None]
                after = json.loads(after_line)
                if expected_rows != after["detections"]:
                    raise AssertionError(f"Independent reconstruction failed at {video}:{frame}")
                checked_frames += 1
                checked_boxes += len(after["detections"])
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed for {video}")
    if (checked_frames, checked_boxes) != (26667, output_boxes):
        raise AssertionError("Independent reconstruction totals differ")

    audit = make_audit(input_frames, input_boxes, output_boxes, removed, tracked_removed, reasons, changed_pairs, per_video)
    audit["changed_frame_pairs"] = [
        {"video": video, "frame": frame}
        for video, frame in sorted(changed_pairs)
    ]
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)

    decision = {
        "source_label_version": 199,
        "target_label_version": 200,
        "review_batch": "short_track_noise_review_v201_batch1",
        "independent_reviewers": ["cross_video_fixed_patterns", "hust001_fixed_roi_audit", "v200_sparse_track_review", "root_adjudication"],
        "final_verdicts": {"KEEP": 9, "HOLD": 4, "DELETE": 7},
        "removed_short_track_candidates": [
            {"video": "vutm_001", "class": "person", "track_id": 91692, "frames": [1787]},
            {"video": "neu_003", "class": "person", "track_id": 46692, "frames": [765, 766]},
            {"video": "vutm_002", "class": "person", "track_id": 48768, "frames": [1295, 1296]},
            {"video": "vutm_002", "class": "car", "track_id": 2990, "frames": [2497]},
            {"video": "hust_001", "class": "bicycle", "track_id": 833, "frames": [636]},
            {"video": "hust_003", "class": "person", "track_id": 25404, "frames": [830]},
            {"video": "hust_001", "class": "bicycle", "track_id": 1799, "frames": [1464, 1465, 1466, 1467]},
        ],
        "held_candidates": [
            {"video": "ptit_001", "class": "person", "track_id": 6942, "frames": [568], "reason": "rider versus nearby pedestrian is unresolved; neighboring person detections make deletion unsafe"},
            {"video": "neu_003", "class": "motorcycle", "track_id": 51433, "frames": [1130, 1131], "reason": "real edge-clipped motorcycle is plausible"},
            {"video": "hust_003", "class": "motorcycle", "track_id": 14839, "frames": [1269, 1270], "reason": "reviewers disagree whether this is a true motorcycle partly behind the tree or a tree-texture false positive; preserve pending clearer evidence"},
            {"video": "ptit_001", "class": "car", "track_id": 2462, "frames": [581, 582], "reason": "right-edge vehicle is plausible but exact class/extent remains uncertain"},
        ],
        "scope_note": "V201 bicycle candidates #18-20 are real bicycles and remain marked out_of_scope_candidate per the five-class plan; they are not deletion noise.",
        "integrity_audit": audit,
    }
    (GAP / "sparse_noise_decision_v200.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    (GAP / "fixed_roi_decision_v200.json").write_text(json.dumps({
        "target_label_version": 200,
        "source_label_version": 199,
        "method": "Exact time-limited class-and-ROI suppression after three independent visual reviews and adjacent-frame checks.",
        "fixed_rois": audit["fixed_roi_repairs"],
        "removed_rows_by_reason": dict(reasons),
        "integrity_audit": audit,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: actual[key] for key in expected}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

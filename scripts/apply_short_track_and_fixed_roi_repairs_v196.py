"""Apply V196 reviewed short-track deletions and fixed-background ROI suppressions."""

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v196_batch1"
SOURCE = ROOT / "botsort_by_class_60_repaired_v195"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v196"
STAGING = ROOT / "botsort_by_class_60_repaired_v196.partial"

ROI_RULES = [
    {
        "name": "hust001_rooftop_tank",
        "video": "hust_001",
        "class": "car",
        "track_id": None,
        "xyxy": [389.2, 483.5, 477.8, 534.5],
        "min_iou": 0.20,
        "expected_rows": 194,
        "evidence": "hust001_fixed_rooftop_car_review_v195/tank_page_01.jpg; tank_page_02.jpg",
    },
    {
        "name": "hust001_rooftop_fixture",
        "video": "hust_001",
        "class": "car",
        "track_id": None,
        "xyxy": [210.0, 538.0, 281.5, 606.0],
        "min_iou": 0.20,
        "expected_rows": 23,
        "evidence": "hust001_fixed_rooftop_car_review_v195/roof_fixture_page_01.jpg; page_02.jpg; page_03.jpg",
    },
    {
        "name": "hust003_rooftop_tank",
        "video": "hust_003",
        "class": "car",
        "track_id": None,
        "xyxy": [125.9, 389.2, 224.5, 447.5],
        "min_iou": 0.20,
        "expected_rows": 298,
        "evidence": "hust_003_rooftop_tank_car_roi_review_v195/page_01.jpg; page_02.jpg",
    },
    {
        "name": "hust002_red_awning",
        "video": "hust_002",
        "class": "car",
        "track_id": None,
        "xyxy": [1864.0, 251.0, 1920.0, 300.0],
        "min_iou": 0.20,
        "expected_rows": 190,
        "evidence": "hust_002_red_awning_car_roi_review_v195/page_01.jpg; page_02.jpg",
    },
]

TRACK_VOTES = {
    1: {"cross_class": "not_explicit_in_summary", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    2: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    3: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    4: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    5: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    6: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    7: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    8: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    9: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    10: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    11: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    12: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    13: {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_review": "DELETE"},
    14: {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_review": "DELETE"},
    15: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    16: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    17: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    18: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    19: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    20: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
}

TRACK_DELETE_INDICES = {13, 14}
TRACK_DELETE_REASONS = {
    13: "All three reviewers confirmed car ID2522 is the fixed rooftop tank and roof edge in HUST003, matching the rooftop car false-positive pattern already found in HUST001.",
    14: "All three reviewers confirmed car ID1130 is the fixed red awning/sign behind foliage at HUST002's right edge; its three boxes stay on the same structure while road traffic changes.",
}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = ix * iy
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-9)


def row_matches(row, spec):
    return (
        row.get("class") == spec["class"]
        and row.get("track_id") == spec["track_id"]
        and row.get("xyxy") == spec["xyxy"]
        and row.get("conf") == spec["conf"]
    )


def track_verdict(index):
    if index in TRACK_DELETE_INDICES:
        return "DELETE"
    votes = list(TRACK_VOTES[index].values())
    if votes.count("KEEP") >= 2:
        return "KEEP"
    return "HOLD"


def roi_rule_for(video, row):
    for rule in ROI_RULES:
        if (
            video == rule["video"]
            and row.get("class") == rule["class"]
            and row.get("track_id") is rule["track_id"]
            and iou(row["xyxy"], rule["xyxy"]) >= rule["min_iou"]
        ):
            return rule
    return None


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V196 output/staging exists; refusing to overwrite")
    source_integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_integrity.get("status") != "passed" or source_integrity.get("version") != 195:
        raise AssertionError("V195 source integrity did not pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 input videos, found {len(files)}")

    candidates = json.loads((BATCH / "review_candidates.json").read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(range(1, 21)):
        raise AssertionError("V196 candidate list is incomplete or duplicated")

    track_specs = []
    outcomes = []
    for index, row in sorted(by_index.items()):
        verdict = track_verdict(index)
        reason = TRACK_DELETE_REASONS.get(
            index,
            "No deletion-safe consensus. Plausible moving/parked objects are retained; unresolved sparse tracks remain held.",
        )
        votes = TRACK_VOTES[index]
        row.update({"verdict": verdict, "evidence": reason, "reviewer_votes": votes})
        outcomes.append({
            "review_index": index,
            "video": row["video"],
            "class": row["class"],
            "track_id": row["track_id"],
            "frames": row["frames"],
            "verdict": verdict,
            "evidence": reason,
            "reviewer_votes": votes,
        })
        if verdict != "DELETE":
            continue
        if index not in TRACK_DELETE_INDICES:
            raise AssertionError(f"Unexpected reviewed deletion at candidate #{index}")
        for frame, detection in zip(row["frames"], row["detections"]):
            spec = {
                "video": row["video"],
                "frame": int(frame),
                "class": detection["class"],
                "track_id": detection["track_id"],
                "xyxy": detection["xyxy"],
                "conf": detection["conf"],
                "review_index": index,
                "reason": reason,
            }
            track_specs.append(spec)

    if len(track_specs) != 5:
        raise AssertionError(f"Expected five exact rows in two confirmed tracks, got {len(track_specs)}")
    track_ops = defaultdict(list)
    for spec in track_specs:
        track_ops[(spec["video"], spec["frame"])].append(spec)

    STAGING.mkdir()
    input_frames = input_boxes = output_boxes = tracked_removed = 0
    changed_frames = set()
    roi_counts = Counter()
    roi_specs = []
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical source frame {video}:{frame}")
                input_frames += 1
                input_boxes += len(record["detections"])
                remove_indices = set()
                for spec in track_ops.get((video, frame), []):
                    matches = [i for i, row in enumerate(record["detections"]) if row_matches(row, spec)]
                    if len(matches) != 1:
                        raise AssertionError(f"Missing or ambiguous reviewed row: {spec}")
                    remove_indices.add(matches[0])
                    tracked_removed += 1
                for i, row in enumerate(record["detections"]):
                    rule = roi_rule_for(video, row)
                    if rule is None:
                        continue
                    if i in remove_indices:
                        raise AssertionError("ROI rule must not overlap a tracked-ID deletion")
                    remove_indices.add(i)
                    roi_counts[rule["name"]] += 1
                    roi_specs.append({
                        "video": video,
                        "frame": frame,
                        "class": row["class"],
                        "track_id": row.get("track_id"),
                        "xyxy": row["xyxy"],
                        "conf": row["conf"],
                        "roi_rule": rule["name"],
                        "iou": round(iou(row["xyxy"], rule["xyxy"]), 6),
                    })
                if remove_indices:
                    record["detections"] = [
                        row for i, row in enumerate(record["detections"]) if i not in remove_indices
                    ]
                    changed_frames.add((video, frame))
                output_boxes += len(record["detections"])
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    expected_roi_counts = {rule["name"]: rule["expected_rows"] for rule in ROI_RULES}
    actual_roi_counts = {rule["name"]: roi_counts[rule["name"]] for rule in ROI_RULES}
    if actual_roi_counts != expected_roi_counts:
        raise AssertionError(f"ROI suppression counts changed: expected {expected_roi_counts}, got {actual_roi_counts}")
    removed_total = tracked_removed + len(roi_specs)
    if (input_frames, tracked_removed, len(roi_specs), output_boxes) != (
        26667, 5, sum(expected_roi_counts.values()), input_boxes - 5 - sum(expected_roi_counts.values())
    ):
        raise AssertionError("V196 totals differ from the exact reviewed manifest")

    # Reconstruct every output record independently from V195 plus the reviewed manifest and exact ROI rules.
    checked_frames = checked_boxes = 0
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                expected = copy.deepcopy(json.loads(before_line))
                remove_indices = set()
                for spec in track_ops.get((video, frame), []):
                    matches = [i for i, row in enumerate(expected["detections"]) if row_matches(row, spec)]
                    if len(matches) != 1:
                        raise AssertionError(f"Cannot reconstruct reviewed deletion: {spec}")
                    remove_indices.add(matches[0])
                for i, row in enumerate(expected["detections"]):
                    if roi_rule_for(video, row) is not None:
                        remove_indices.add(i)
                expected["detections"] = [
                    row for i, row in enumerate(expected["detections"]) if i not in remove_indices
                ]
                actual = json.loads(after_line)
                if expected != actual:
                    raise AssertionError(f"Unapproved change at {video}:{frame}")
                checked_frames += 1
                checked_boxes += len(actual["detections"])
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed for {video}")
    if (checked_frames, checked_boxes) != (26667, output_boxes):
        raise AssertionError("Independent reconstruction totals differ")

    audit = {
        "status": "passed",
        "version": 196,
        "parent_version": 195,
        "videos": len(files),
        "frames": input_frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_boxes": removed_total,
        "removed_tracked_reviewed_rows": tracked_removed,
        "removed_untracked_roi_rows": len(roi_specs),
        "roi_rows_by_rule": actual_roi_counts,
        "changed_video_frame_pairs": len(changed_frames),
        "checks": [
            "only five exact rows from two unanimously confirmed V196 short tracks were removed",
            "only untracked car rows in four unanimously reviewed fixed-background ROIs were suppressed",
            "all other classes and tracked rows inside the ROIs were preserved",
            "all 13 videos and 26,667 canonical frames were retained",
            "all remaining detections and metadata match V195",
            "independent frame-by-frame reconstruction from V195 passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)

    (BATCH / "review_candidates.json").write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    (BATCH / "review_outcomes.json").write_text(
        json.dumps({"source_version": 195, "outcomes": outcomes}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    roi_decisions = [
        {
            **rule,
            "reviewer_votes": {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_review": "DELETE"},
            "decision": "SUPPRESS_ONLY_UNTRACKED_CAR",
            "reason": "All three independent reviewers confirmed the sampled boxes repeatedly cover a fixed rooftop/sign structure across the full frame span.",
        }
        for rule in ROI_RULES
    ]
    (GAP / "static_car_roi_decision_v196.json").write_text(
        json.dumps({"source_version": 195, "target_version": 196, "method": "Exact HUST camera-space ROIs reviewed on stratified temporal crops. Suppress only class=car, track_id=null, IoU>=0.20; retain every tracked row and all other classes.", "roi_decisions": roi_decisions, "removed_rows": roi_specs, "integrity_audit": audit}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (BATCH / "review_notes.md").write_text(
        "# V196 sparse-track and recurring fixed-background review\n\n"
        "Three independent reviewers unanimously confirmed two short car tracks on fixed backgrounds: HUST003 ID2522 on the rooftop tank and HUST002 ID1130 on the red awning. Both exact tracks were removed.\n\n"
        "A temporal spatial sweep then found four repeated untracked-car false-positive ROIs across HUST001, HUST002 and HUST003. All three reviewers confirmed the stratified samples. Suppression is limited to class=car, track_id=null, and IoU>=0.20 against the exact reviewed ROI; every tracked row and other class remains untouched. Other uncertain sparse candidates were retained or held.\n",
        encoding="utf-8",
    )
    decision = {
        "source_version": 195,
        "target_version": 196,
        "review_batch": "short_track_noise_review_v196_batch1",
        "method": "Three independent visual reviews of 20 new 1-5-box tracks and three independent reviews of temporal ROI samples. Removed two unanimously confirmed fixed-background short tracks and suppressed only untracked car rows matching four exact, unanimously reviewed HUST rooftop/awning ROIs.",
        "reviewed_short_tracks_count": 20,
        "reviewed_outcomes": outcomes,
        "reviewed_track_suppressions": track_specs,
        "spatial_roi_decisions": roi_decisions,
        "spatial_roi_suppressions": roi_specs,
        "integrity_audit": audit,
        "expected_removed_rows": removed_total,
        "expected_output_box_count": output_boxes,
    }
    (GAP / "sparse_noise_decision_v196.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": OUTPUT.name, **audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

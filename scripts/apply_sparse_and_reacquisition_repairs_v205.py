"""Apply root-adjudicated sparse-track and tree-bark repairs from V204."""
import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v205_batch1"
SOURCE = ROOT / "botsort_by_class_60_repaired_v204"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v205"
STAGING = ROOT / "botsort_by_class_60_repaired_v205.partial"

EXTRA_UNTRACKED = {
    ("vutm_001", 2800, "motorcycle", (0.0, 400.0, 23.9, 447.5)): {
        "reason": "Low-confidence (0.1277) motorcycle-class box exactly overlaps the fixed parked-bicycle edge clutter at the same ROI as the reviewed false person hit; no moving motorcycle is present.",
        "review_index": 7,
    }
}
EXTRA_TRACKED = {
    ("hust_001", 102, 2502): {
        "class": "person", "xyxy": [1344.0, 610.0, 1368.0, 662.0],
        "reason": "Only the final f102 box lies on tree bark after the real pedestrian disappears behind the trunk; retain the real person boxes through f101.",
        "review_source": "long-gap audit pair #17",
    },
    ("hust_001", 244, 9516): {
        "class": "person", "xyxy": [1360.0, 596.0, 1380.0, 648.0],
        "reason": "Bark-only hit on tree trunk; the visible red-clothed pedestrian is left of the box.",
        "review_source": "long-gap audit pair #17",
    },
    ("hust_001", 245, 9516): {
        "class": "person", "xyxy": [1366.0, 593.0, 1382.0, 645.0],
        "reason": "Bark-only hit on tree trunk; no person appears inside the box.",
        "review_source": "long-gap audit pair #17",
    },
}
EXPECTED = (26667, 2162947, 2162926, 20, 21)


def box_matches(a, b):
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= 1e-3 for x, y in zip(a, b))


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V205 output/staging exists; refusing to overwrite")
    parent = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if parent.get("status") != "passed" or parent.get("version") != 204:
        raise AssertionError("V204 integrity must pass")
    candidates = json.loads((BATCH / "review_candidates.json").read_text(encoding="utf-8"))
    outcomes = json.loads((BATCH / "review_outcomes.json").read_text(encoding="utf-8"))
    selected = {int(x["review_index"]): x for x in candidates}
    tracked_remove = {}
    for outcome in outcomes["reviewed_outcomes"]:
        if outcome["root_verdict"] != "DELETE":
            continue
        c = selected[int(outcome["review_index"])]
        for frame, xyxy in zip(c["frames"], c["boxes"]):
            key = (c["video"], int(frame), int(c["track_id"]))
            if key in tracked_remove:
                raise AssertionError(f"Duplicate removal key: {key}")
            tracked_remove[key] = {
                "class": c["class"], "xyxy": xyxy,
                "reason": outcome["root_evidence"], "review_index": int(c["review_index"]),
            }
    tracked_remove.update(EXTRA_TRACKED)
    if len(tracked_remove) != 20 or len(EXTRA_UNTRACKED) != 1:
        raise AssertionError(f"Unexpected target counts: tracked={len(tracked_remove)} untracked={len(EXTRA_UNTRACKED)}")

    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(paths)}")
    STAGING.mkdir()
    seen_tracked, seen_untracked = set(), set()
    changed_pairs, removed_details = [], []
    frames = input_boxes = output_boxes = 0
    removed_by_video = Counter()
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open("w", encoding="utf-8", newline="\n") as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                frames += 1
                input_boxes += len(record["detections"])
                kept, changed = [], False
                for row in record["detections"]:
                    tid = row.get("track_id")
                    tracked_key = (video, frame, int(tid)) if tid is not None else None
                    if tracked_key in tracked_remove:
                        spec = tracked_remove[tracked_key]
                        if row.get("class") != spec["class"] or not box_matches(row["xyxy"], spec["xyxy"]):
                            raise AssertionError(f"Tracked target mismatch at {tracked_key}: {row}")
                        if tracked_key in seen_tracked:
                            raise AssertionError(f"Duplicate tracked target: {tracked_key}")
                        seen_tracked.add(tracked_key)
                        removed_details.append({"video":video,"frame":frame,"class":row["class"],"track_id":tid,"xyxy":row["xyxy"],**spec})
                        removed_by_video[video] += 1
                        changed = True
                        continue
                    if tid is None:
                        untracked_key = (video, frame, row.get("class"), tuple(float(x) for x in row["xyxy"]))
                        if untracked_key in EXTRA_UNTRACKED:
                            if untracked_key in seen_untracked:
                                raise AssertionError(f"Duplicate untracked target: {untracked_key}")
                            seen_untracked.add(untracked_key)
                            spec = EXTRA_UNTRACKED[untracked_key]
                            removed_details.append({"video":video,"frame":frame,"class":row["class"],"track_id":None,"xyxy":row["xyxy"],**spec})
                            removed_by_video[video] += 1
                            changed = True
                            continue
                    kept.append(row)
                if changed:
                    record["detections"] = kept
                    changed_pairs.append({"video": video, "frame": frame})
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                output_boxes += len(kept)

    if seen_tracked != set(tracked_remove):
        raise AssertionError(f"Tracked target key mismatch: missing={set(tracked_remove)-seen_tracked}, extra={seen_tracked-set(tracked_remove)}")
    if seen_untracked != set(EXTRA_UNTRACKED):
        raise AssertionError(f"Untracked target key mismatch: missing={set(EXTRA_UNTRACKED)-seen_untracked}, extra={seen_untracked-set(EXTRA_UNTRACKED)}")
    if (frames, input_boxes, output_boxes, len(changed_pairs), len(removed_details)) != EXPECTED:
        raise AssertionError(f"Unexpected totals: {frames=} {input_boxes=} {output_boxes=} changed={len(changed_pairs)} removed={len(removed_details)}")

    checked = checked_boxes = 0
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                before, after = json.loads(before_line), json.loads(after_line)
                expected_rows = []
                for row in before["detections"]:
                    tid = row.get("track_id")
                    key = (video, frame, int(tid)) if tid is not None else None
                    untracked_key = (video, frame, row.get("class"), tuple(float(x) for x in row["xyxy"])) if tid is None else None
                    if key in tracked_remove or untracked_key in EXTRA_UNTRACKED:
                        continue
                    expected_rows.append(row)
                if expected_rows != after["detections"]:
                    raise AssertionError(f"Frame reconstruction mismatch {video}:{frame}")
                checked += 1
                checked_boxes += len(expected_rows)
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (checked, checked_boxes) != (frames, output_boxes):
        raise AssertionError("Independent reconstruction totals differ")

    audit = {
        "status":"passed","version":205,"parent_version":204,"videos":13,
        "frames":frames,"input_boxes":input_boxes,"output_boxes":output_boxes,
        "removed_rows":len(removed_details),"changed_video_frame_pairs":changed_pairs,
        "removed_rows_by_video":dict(removed_by_video),"removed_details":removed_details,
        "checks":[
            "only root-adjudicated exact tracked rows and one reviewed untracked class-flip row were removed",
            "all untouched detections and frame metadata reconstruct exactly from V204",
            "independent frame-by-frame reconstruction passed",
        ],
    }
    (STAGING/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    (STAGING/"integrity_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    STAGING.rename(OUTPUT)
    decision={
        "source_version":204,"target_version":205,
        "review_batch":"short_track_noise_review_v205_batch1",
        "review_outcomes":"short_track_noise_review_v205_batch1/review_outcomes.json",
        "long_gap_followup":"long_gap_reacquisition_decision_v204_top20.json",
        "integrity_audit":audit,
        "sparse_track_candidate_verdicts":outcomes["root_verdict_counts"],
        "no_id_merges":True,
    }
    (GAP/"short_track_sparse_noise_decision_v205.json").write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"frames":frames,"input_boxes":input_boxes,"output_boxes":output_boxes,"removed_rows":len(removed_details),"changed_frame_pairs":len(changed_pairs),"status":audit["status"]},indent=2))

if __name__ == "__main__":
    main()

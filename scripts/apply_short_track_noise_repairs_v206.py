"""Apply root-adjudicated sparse-track repairs from V205 to create V206."""
import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v206_batch1"
SOURCE = ROOT / "botsort_by_class_60_repaired_v205"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v206"
STAGING = ROOT / "botsort_by_class_60_repaired_v206.partial"


def box_matches(a, b):
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= 1e-3 for x, y in zip(a, b))


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V206 output/staging exists; refusing to overwrite")
    parent = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if parent.get("status") != "passed" or parent.get("version") != 205:
        raise AssertionError("V205 integrity must pass")

    candidates = json.loads((BATCH / "review_candidates.json").read_text(encoding="utf-8"))
    outcomes = json.loads((BATCH / "review_outcomes.json").read_text(encoding="utf-8"))
    if outcomes.get("source_label_version") != 205 or outcomes.get("reviewed_tracks") != 60:
        raise AssertionError("Unexpected V206 review outcomes metadata")
    if outcomes.get("root_verdict_counts") != {"HOLD": 17, "KEEP": 24, "DELETE": 19}:
        raise AssertionError("Unexpected root verdict counts")

    candidate_by_index = {int(x["review_index"]): x for x in candidates}
    tracked_remove = {}
    for outcome in outcomes["reviewed_outcomes"]:
        if outcome["root_verdict"] != "DELETE":
            continue
        c = candidate_by_index[int(outcome["review_index"])]
        if c["video"] != outcome["video"] or int(c["track_id"]) != int(outcome["track_id"]):
            raise AssertionError(f"Outcome/candidate identity mismatch at {outcome['review_index']}")
        for frame, xyxy in zip(c["frames"], c["boxes"]):
            key = (c["video"], int(frame), int(c["track_id"]))
            if key in tracked_remove:
                raise AssertionError(f"Duplicate removal key: {key}")
            tracked_remove[key] = {
                "class": c["class"],
                "xyxy": xyxy,
                "reason": outcome["root_evidence"],
                "review_index": int(c["review_index"]),
            }

    if len(tracked_remove) != 43:
        raise AssertionError(f"Expected 43 exact rows from 19 deleted tracklets, got {len(tracked_remove)}")
    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(paths)}")

    STAGING.mkdir()
    seen = set()
    changed_pairs = []
    removed_details = []
    removed_by_video = Counter()
    frames = input_boxes = output_boxes = 0
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open("w", encoding="utf-8", newline="\n") as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                frames += 1
                input_boxes += len(record["detections"])
                kept = []
                changed = False
                for row in record["detections"]:
                    tid = row.get("track_id")
                    key = (video, frame, int(tid)) if tid is not None else None
                    if key in tracked_remove:
                        spec = tracked_remove[key]
                        if row.get("class") != spec["class"] or not box_matches(row["xyxy"], spec["xyxy"]):
                            raise AssertionError(f"Tracked target mismatch at {key}: {row}")
                        if key in seen:
                            raise AssertionError(f"Duplicate tracked target: {key}")
                        seen.add(key)
                        removed_details.append({
                            "video": video, "frame": frame, "class": row["class"],
                            "track_id": tid, "xyxy": row["xyxy"], **spec,
                        })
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

    if seen != set(tracked_remove):
        raise AssertionError(f"Exact removal mismatch: missing={set(tracked_remove) - seen}, extra={seen - set(tracked_remove)}")
    if frames != 26667 or input_boxes != 2162926 or output_boxes != 2162883:
        raise AssertionError(f"Unexpected totals: {frames=} {input_boxes=} {output_boxes=}")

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
                    if key not in tracked_remove:
                        expected_rows.append(row)
                if expected_rows != after["detections"]:
                    raise AssertionError(f"Frame reconstruction mismatch {video}:{frame}")
                before_meta = {k: v for k, v in before.items() if k != "detections"}
                after_meta = {k: v for k, v in after.items() if k != "detections"}
                if before_meta != after_meta:
                    raise AssertionError(f"Frame metadata changed {video}:{frame}")
                checked += 1
                checked_boxes += len(expected_rows)
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (checked, checked_boxes) != (frames, output_boxes):
        raise AssertionError("Independent frame-by-frame reconstruction totals differ")

    audit = {
        "status": "passed", "version": 206, "parent_version": 205, "videos": 13,
        "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_rows": len(removed_details), "changed_video_frame_pairs": changed_pairs,
        "removed_rows_by_video": dict(removed_by_video), "removed_details": removed_details,
        "checks": [
            "only exact rows from the 19 root-adjudicated DELETE tracklets were removed",
            "all untouched detections and frame metadata reconstruct exactly from V205",
            "independent frame-by-frame reconstruction passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)
    decision = {
        "source_version": 205, "target_version": 206,
        "review_batch": "short_track_noise_review_v206_batch1",
        "review_outcomes": "short_track_noise_review_v206_batch1/review_outcomes.json",
        "integrity_audit": audit,
        "root_verdict_counts": outcomes["root_verdict_counts"],
        "independent_delete_crosscheck": "19 DELETE proposals cross-checked SAFE; uncertain cases retained HOLD",
        "no_id_merges": True,
    }
    (GAP / "short_track_sparse_noise_decision_v206.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_rows": len(removed_details), "changed_frame_pairs": len(changed_pairs),
        "deleted_tracks": 19, "status": audit["status"],
    }, indent=2))


if __name__ == "__main__":
    main()

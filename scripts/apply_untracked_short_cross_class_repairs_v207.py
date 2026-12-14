"""Apply root-adjudicated exact cross-class repairs from V206 to create V207."""
import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "untracked_short_cross_class_review_v207_batch1"
SOURCE = ROOT / "botsort_by_class_60_repaired_v206"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v207"
STAGING = ROOT / "botsort_by_class_60_repaired_v207.partial"


def box_matches(a, b):
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= 1e-3 for x, y in zip(a, b))


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V207 output/staging exists; refusing to overwrite")
    parent = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if parent.get("status") != "passed" or parent.get("version") != 206:
        raise AssertionError("V206 integrity must pass")

    candidates = json.loads((BATCH / "review_candidates.json").read_text(encoding="utf-8"))
    outcomes = json.loads((BATCH / "review_outcomes.json").read_text(encoding="utf-8"))
    if outcomes.get("adjudication_source_version") != 206 or outcomes.get("target_label_version") != 207:
        raise AssertionError("Unexpected V207 review outcomes metadata")
    candidate_by_index = {int(x["review_index"]): x for x in candidates}
    outcome_by_index = {int(x["review_index"]): x for x in outcomes["reviewed_outcomes"]}
    if len(outcome_by_index) != 60:
        raise AssertionError(f"Expected 60 adjudicated pairs, got {len(outcome_by_index)}")

    # Collect exact tracked keys from the reviewed short-track histories. The
    # same track may be present in more than one pair; deduplicate its rows.
    tracked_remove = {}
    untracked_remove = {}
    for idx, outcome in outcome_by_index.items():
        if outcome["root_verdict"] == "RESOLVED_BY_V206":
            continue
        candidate = candidate_by_index[idx]
        if outcome["root_remove_tracked_frames"]:
            for frame in outcome["root_remove_tracked_frames"]:
                key = (outcome["video"], int(frame), int(outcome["tracked_id"]))
                spec = {
                    "class": outcome["tracked_class"],
                    "review_index": idx,
                    "reason": outcome["root_evidence"],
                }
                if key in tracked_remove:
                    old = tracked_remove[key]
                    if old["class"] != spec["class"]:
                        raise AssertionError(f"Conflicting classes for tracked removal {key}")
                    old["review_indices"].append(idx)
                    continue
                tracked_remove[key] = {**spec, "review_indices": [idx]}
        if outcome["root_remove_untracked_row"]:
            key = (
                outcome["video"], int(outcome["frame"]), outcome["untracked_class"],
                tuple(float(x) for x in outcome["untracked_xyxy"]),
            )
            if key in untracked_remove:
                raise AssertionError(f"Duplicate untracked removal key: {key}")
            untracked_remove[key] = {
                "reason": outcome["root_evidence"], "review_index": idx,
            }

    if len(untracked_remove) != 20 or len(tracked_remove) != 44:
        raise AssertionError(
            f"Unexpected exact target counts: tracked={len(tracked_remove)}, untracked={len(untracked_remove)}"
        )

    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(paths)}")
    STAGING.mkdir()
    seen_tracked, seen_untracked = set(), set()
    changed_pairs, removed_details = [], []
    removed_by_video = Counter()
    frames = input_boxes = output_boxes = 0

    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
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
                        if row.get("class") != spec["class"]:
                            raise AssertionError(f"Tracked target class mismatch at {tracked_key}: {row}")
                        if tracked_key in seen_tracked:
                            raise AssertionError(f"Duplicate tracked target: {tracked_key}")
                        seen_tracked.add(tracked_key)
                        removed_details.append({
                            "video": video, "frame": frame, "class": row["class"],
                            "track_id": tid, "xyxy": row["xyxy"], **spec,
                        })
                        removed_by_video[video] += 1
                        changed = True
                        continue

                    if tid is None:
                        untracked_key = (
                            video, frame, row.get("class"), tuple(float(x) for x in row["xyxy"])
                        )
                        if untracked_key in untracked_remove:
                            if untracked_key in seen_untracked:
                                raise AssertionError(f"Duplicate untracked target: {untracked_key}")
                            seen_untracked.add(untracked_key)
                            spec = untracked_remove[untracked_key]
                            removed_details.append({
                                "video": video, "frame": frame, "class": row["class"],
                                "track_id": None, "xyxy": row["xyxy"], **spec,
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

    if seen_tracked != set(tracked_remove):
        raise AssertionError(
            f"Tracked removal mismatch: missing={set(tracked_remove) - seen_tracked}, extra={seen_tracked - set(tracked_remove)}"
        )
    if seen_untracked != set(untracked_remove):
        raise AssertionError(
            f"Untracked removal mismatch: missing={set(untracked_remove) - seen_untracked}, extra={seen_untracked - set(untracked_remove)}"
        )
    if frames != 26667 or input_boxes != 2162883 or output_boxes != 2162819:
        raise AssertionError(f"Unexpected totals: {frames=} {input_boxes=} {output_boxes=}")

    # Reconstruct each frame independently: only the adjudicated keys may be absent.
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
                    untracked_key = (
                        video, frame, row.get("class"), tuple(float(x) for x in row["xyxy"])
                    ) if tid is None else None
                    if key in tracked_remove or untracked_key in untracked_remove:
                        continue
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
        "status": "passed", "version": 207, "parent_version": 206, "videos": 13,
        "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_rows": len(removed_details), "changed_video_frame_pairs": changed_pairs,
        "removed_rows_by_video": dict(removed_by_video), "removed_details": removed_details,
        "checks": [
            "only root-adjudicated exact tracked rows and cross-class hypotheses were removed",
            "all untouched detections and frame metadata reconstruct exactly from V206",
            "independent frame-by-frame reconstruction passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)
    decision = {
        "selection_source_version": 205, "source_version": 206, "target_version": 207,
        "review_batch": "untracked_short_cross_class_review_v207_batch1",
        "review_outcomes": "untracked_short_cross_class_review_v207_batch1/review_outcomes.json",
        "root_verdict_counts": outcomes["root_verdict_counts"],
        "resolved_by_prior_v206": [59],
        "integrity_audit": audit,
        "no_id_merges": True,
    }
    (GAP / "untracked_short_cross_class_decision_v207.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_rows": len(removed_details), "tracked_rows": len(seen_tracked),
        "untracked_rows": len(seen_untracked), "changed_frame_pairs": len(changed_pairs),
        "status": audit["status"],
    }, indent=2))


if __name__ == "__main__":
    main()

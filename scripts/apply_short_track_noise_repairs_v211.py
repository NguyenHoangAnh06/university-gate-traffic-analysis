"""Apply only the exact rows adjudicated for V210's short-track review."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v210"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v211"
STAGING = ROOT / "botsort_by_class_60_repaired_v211.partial"
BATCH = GAP / "short_track_noise_review_v211_batch1"
DECISION = GAP / "short_track_sparse_noise_decision_v211.json"


def main():
    if OUTPUT.exists() or STAGING.exists() or DECISION.exists():
        raise FileExistsError("V210 output/staging/decision exists; refusing to overwrite")
    parent = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if parent.get("status") != "passed" or parent.get("version") != 210:
        raise AssertionError("V210 integrity must pass before applying V210")
    outcomes = json.loads((BATCH / "review_outcomes.json").read_text(encoding="utf-8"))
    if outcomes.get("adjudication_source_version") != 210 or outcomes.get("target_label_version") != 211:
        raise AssertionError("Unexpected V210 outcome versions")
    if len(outcomes.get("reviewed_outcomes", [])) != 60:
        raise AssertionError("Expected exactly 60 adjudicated short tracklets")

    tracked_remove = {}
    untracked_remove = {}
    for outcome in outcomes["reviewed_outcomes"]:
        video = outcome["video"]
        index = int(outcome["review_index"])
        candidate_frames = {int(frame) for frame in outcome["candidate_frames"]}
        for frame in outcome.get("root_remove_tracked_frames", []):
            frame = int(frame)
            if frame not in candidate_frames:
                raise AssertionError(f"Removal outside reviewed tracklet #{index}: {video}:{frame}")
            key = (video, frame, int(outcome["track_id"]))
            if key in tracked_remove:
                raise AssertionError(f"Duplicate tracked removal key: {key}")
            tracked_remove[key] = {
                "class": outcome["class"],
                "review_index": index,
                "reason": outcome["root_evidence"],
            }
        for row in outcome.get("root_remove_untracked_rows", []):
            key = (video, int(row["frame"]), row["class"], tuple(float(x) for x in row["xyxy"]))
            if key in untracked_remove:
                raise AssertionError(f"Duplicate untracked removal key: {key}")
            untracked_remove[key] = {"review_index": index, "reason": row["reason"]}
    if len(tracked_remove) != 12 or untracked_remove:
        raise AssertionError(f"Unexpected V210 removal targets: {len(tracked_remove)} tracked, {len(untracked_remove)} untracked")

    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(paths)}")
    STAGING.mkdir()
    seen_tracked = set()
    removed_details = []
    removed_by_video = Counter()
    changed_pairs = []
    frames = input_boxes = output_boxes = 0
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as source, (STAGING / path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as target:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                frames += 1
                input_boxes += len(record["detections"])
                kept = []
                changed = False
                for row in record["detections"]:
                    track_id = row.get("track_id")
                    key = (video, frame, int(track_id)) if track_id is not None else None
                    if key in tracked_remove:
                        spec = tracked_remove[key]
                        if row.get("class") != spec["class"]:
                            raise AssertionError(f"Tracked class mismatch at {key}: {row}")
                        if key in seen_tracked:
                            raise AssertionError(f"Duplicate tracked row at {key}")
                        seen_tracked.add(key)
                        removed_details.append({
                            "video": video, "frame": frame, "class": row["class"],
                            "track_id": track_id, "xyxy": row["xyxy"], **spec,
                        })
                        removed_by_video[video] += 1
                        changed = True
                    else:
                        kept.append(row)
                if changed:
                    record["detections"] = kept
                    changed_pairs.append({"video": video, "frame": frame})
                    target.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    target.write(line)
                output_boxes += len(kept)

    if seen_tracked != set(tracked_remove):
        raise AssertionError(f"Missing tracked targets: {set(tracked_remove) - seen_tracked}")
    if (frames, input_boxes) != (26667, 2162706):
        raise AssertionError(f"Unexpected V210 totals: {frames=} {input_boxes=}")
    if output_boxes != input_boxes - len(tracked_remove):
        raise AssertionError(f"Unexpected V210 output total: {output_boxes}")

    # Independent frame-by-frame reconstruction from V210, including metadata.
    checked = checked_boxes = 0
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as source, (STAGING / path.name).open(encoding="utf-8") as target:
            for frame, (before_line, after_line) in enumerate(zip(source, target)):
                before = json.loads(before_line)
                after = json.loads(after_line)
                # Preserve original row order while applying the exact-key filter.
                expected = [
                    row for row in before["detections"]
                    if row.get("track_id") is None
                    or (video, frame, int(row["track_id"])) not in tracked_remove
                ]
                if expected != after["detections"]:
                    raise AssertionError(f"Frame reconstruction mismatch at {video}:{frame}")
                before_meta = {key: value for key, value in before.items() if key != "detections"}
                after_meta = {key: value for key, value in after.items() if key != "detections"}
                if before_meta != after_meta:
                    raise AssertionError(f"Frame metadata changed at {video}:{frame}")
                checked += 1
                checked_boxes += len(expected)
            if source.readline() or target.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (checked, checked_boxes) != (frames, output_boxes):
        raise AssertionError("Independent reconstruction totals differ")

    audit = {
        "status": "passed", "version": 211, "parent_version": 210,
        "videos": 13, "frames": frames, "input_boxes": input_boxes,
        "output_boxes": output_boxes, "removed_rows": len(removed_details),
        "removed_tracked_rows": len(seen_tracked), "removed_untracked_rows": 0,
        "changed_video_frame_pairs": changed_pairs,
        "removed_rows_by_video": dict(removed_by_video),
        "removed_details": removed_details,
        "checks": [
            "only exact root-adjudicated V210 tracked rows were removed",
            "all untouched detections and frame metadata reconstruct exactly from V210",
            "independent frame-by-frame reconstruction passed",
        ],
    }
    audit_text = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    (STAGING / "audit.json").write_text(audit_text, encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(audit_text, encoding="utf-8")
    STAGING.rename(OUTPUT)
    decision = {
        "source_version": 210, "target_version": 211,
        "review_batch": "short_track_noise_review_v211_batch1",
        "root_verdict_counts": outcomes["root_verdict_counts"],
        "integrity_audit": audit,
        "track_length_alone_never_used_as_deletion_rule": True,
        "mounted_rider_is_not_separate_pedestrian": True,
    }
    DECISION.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": audit["status"], "videos": 13, "frames": frames,
        "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_rows": len(removed_details), "tracked_rows": len(seen_tracked),
        "untracked_rows": 0, "changed_video_frame_pairs": len(changed_pairs),
        "output": str(OUTPUT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

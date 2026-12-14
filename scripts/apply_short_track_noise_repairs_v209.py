"""Apply exact root-adjudicated V209 short-track repairs to V208."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v208"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v209"
STAGING = ROOT / "botsort_by_class_60_repaired_v209.partial"
BATCH = GAP / "short_track_noise_review_v209_batch1"
DECISION = GAP / "short_track_sparse_noise_decision_v209.json"


def same_box(a, b, tol=1e-3):
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def main():
    if OUTPUT.exists() or STAGING.exists() or DECISION.exists():
        raise FileExistsError("V209 output/staging/decision exists; refusing to overwrite")
    parent = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if parent.get("status") != "passed" or parent.get("version") != 208:
        raise AssertionError("V208 integrity must pass before applying V209")
    outcomes = json.loads((BATCH / "review_outcomes.json").read_text(encoding="utf-8"))
    if outcomes.get("adjudication_source_version") != 208 or outcomes.get("target_label_version") != 209:
        raise AssertionError("Unexpected V209 outcome versions")
    if len(outcomes.get("reviewed_outcomes", [])) != 60:
        raise AssertionError("Expected 60 adjudicated short tracklets")

    tracked_remove, untracked_remove = {}, {}
    for outcome in outcomes["reviewed_outcomes"]:
        video = outcome["video"]
        idx = int(outcome["review_index"])
        candidate_frames = {int(f) for f in outcome["candidate_frames"]}
        for frame in outcome.get("root_remove_tracked_frames", []):
            frame = int(frame)
            if frame not in candidate_frames:
                raise AssertionError(f"Removal outside reviewed tracklet #{idx}: {video}:{frame}")
            key = (video, frame, int(outcome["track_id"]))
            if key in tracked_remove:
                raise AssertionError(f"Duplicate tracked removal key: {key}")
            tracked_remove[key] = {
                "class": outcome["class"], "review_index": idx,
                "reason": outcome["root_evidence"],
            }
        for row in outcome.get("root_remove_untracked_rows", []):
            key = (
                video, int(row["frame"]), row["class"],
                tuple(float(x) for x in row["xyxy"]),
            )
            if key in untracked_remove:
                raise AssertionError(f"Duplicate untracked removal key: {key}")
            untracked_remove[key] = {
                "review_index": idx, "reason": row["reason"],
            }
    if len(tracked_remove) != 38 or len(untracked_remove) != 1:
        raise AssertionError(f"Unexpected repair target counts: {len(tracked_remove)} tracked, {len(untracked_remove)} untracked")

    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(paths)}")
    STAGING.mkdir()
    seen_tracked, seen_untracked = set(), set()
    removed_details, removed_by_video = [], Counter()
    changed_pairs = []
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
                    key = (video, frame, int(tid)) if tid is not None else None
                    if key in tracked_remove:
                        spec = tracked_remove[key]
                        if row.get("class") != spec["class"]:
                            raise AssertionError(f"Tracked class mismatch at {key}: {row}")
                        if key in seen_tracked:
                            raise AssertionError(f"Duplicate tracked row at {key}")
                        seen_tracked.add(key)
                        removed_details.append({
                            "video": video, "frame": frame, "class": row["class"],
                            "track_id": tid, "xyxy": row["xyxy"], **spec,
                        })
                        removed_by_video[video] += 1
                        changed = True
                        continue
                    if tid is None:
                        matches = [
                            k for k in untracked_remove
                            if k[0] == video and k[1] == frame and k[2] == row.get("class")
                            and same_box(k[3], row["xyxy"])
                        ]
                        if len(matches) > 1:
                            raise AssertionError(f"Ambiguous untracked match at {video}:{frame}: {row}")
                        if matches:
                            k = matches[0]
                            if k in seen_untracked:
                                raise AssertionError(f"Duplicate untracked row at {k}")
                            seen_untracked.add(k)
                            spec = untracked_remove[k]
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
        raise AssertionError(f"Missing tracked targets: {set(tracked_remove) - seen_tracked}")
    if seen_untracked != set(untracked_remove):
        raise AssertionError(f"Missing untracked targets: {set(untracked_remove) - seen_untracked}")
    if (frames, input_boxes) != (26667, 2162764):
        raise AssertionError(f"Unexpected V208 totals: {frames=} {input_boxes=}")
    if output_boxes != input_boxes - len(tracked_remove) - len(untracked_remove):
        raise AssertionError(f"Unexpected V209 output total: {output_boxes}")

    # Reconstruct all frames from V208, deleting only the reviewed exact rows.
    checked = checked_boxes = 0
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                before, after = json.loads(before_line), json.loads(after_line)
                expected = []
                for row in before["detections"]:
                    tid = row.get("track_id")
                    key = (video, frame, int(tid)) if tid is not None else None
                    if key in tracked_remove:
                        continue
                    if tid is None and any(
                        k[0] == video and k[1] == frame and k[2] == row.get("class")
                        and same_box(k[3], row["xyxy"]) for k in untracked_remove
                    ):
                        continue
                    expected.append(row)
                if expected != after["detections"]:
                    raise AssertionError(f"Frame reconstruction mismatch at {video}:{frame}")
                before_meta = {k: v for k, v in before.items() if k != "detections"}
                after_meta = {k: v for k, v in after.items() if k != "detections"}
                if before_meta != after_meta:
                    raise AssertionError(f"Frame metadata changed at {video}:{frame}")
                checked += 1
                checked_boxes += len(expected)
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (checked, checked_boxes) != (frames, output_boxes):
        raise AssertionError("Independent reconstruction totals differ")

    audit = {
        "status": "passed", "version": 209, "parent_version": 208,
        "videos": 13, "frames": frames, "input_boxes": input_boxes,
        "output_boxes": output_boxes, "removed_rows": len(removed_details),
        "removed_tracked_rows": len(seen_tracked), "removed_untracked_rows": len(seen_untracked),
        "changed_video_frame_pairs": changed_pairs,
        "removed_rows_by_video": dict(removed_by_video),
        "removed_details": removed_details,
        "checks": [
            "only root-adjudicated exact V209 tracked rows and one untracked hypothesis were removed",
            "all untouched detections and frame metadata reconstruct exactly from V208",
            "independent frame-by-frame reconstruction passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    STAGING.rename(OUTPUT)
    decision = {
        "source_version": 208, "target_version": 209,
        "review_batch": "short_track_noise_review_v209_batch1",
        "root_verdict_counts": outcomes["root_verdict_counts"],
        "integrity_audit": audit,
        "track_length_alone_never_used_as_deletion_rule": True,
        "bicycles_visually_real_preserved_as_out_of_scope": True,
    }
    DECISION.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": audit["status"], "videos": 13, "frames": frames,
        "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_rows": len(removed_details), "tracked_rows": len(seen_tracked),
        "untracked_rows": len(seen_untracked),
        "changed_video_frame_pairs": len(changed_pairs), "output": str(OUTPUT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

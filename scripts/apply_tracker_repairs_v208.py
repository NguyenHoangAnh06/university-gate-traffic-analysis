"""Apply adjudicated V208 sparse-track and cross-class repairs to V207."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v207"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v208"
STAGING = ROOT / "botsort_by_class_60_repaired_v208.partial"
CROSS_BATCH = GAP / "untracked_short_cross_class_review_v208_batch1"
SPARSE_BATCH = GAP / "short_track_noise_review_v208_batch1"
DECISION = GAP / "combined_sparse_cross_class_decision_v208.json"


def same_box(a, b, tol=1e-3):
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def add_unique(target, key, spec, *, merge=False):
    if key not in target:
        target[key] = spec
        return
    if not merge:
        raise AssertionError(f"Duplicate target key: {key}")
    old = target[key]
    if old.get("class") != spec.get("class"):
        raise AssertionError(f"Conflicting target classes for {key}")
    old.setdefault("reasons", []).append(spec.get("reason", ""))
    old.setdefault("sources", []).extend(spec.get("sources", []))


def main():
    if OUTPUT.exists() or STAGING.exists() or DECISION.exists():
        raise FileExistsError("V208 output/staging/decision exists; refusing to overwrite")
    parent = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if parent.get("status") != "passed" or parent.get("version") != 207:
        raise AssertionError("V207 integrity must pass before applying V208")

    cross = json.loads((CROSS_BATCH / "review_outcomes.json").read_text(encoding="utf-8"))
    sparse = json.loads((SPARSE_BATCH / "review_outcomes.json").read_text(encoding="utf-8"))
    if cross.get("adjudication_source_version") != 207 or cross.get("target_label_version") != 208:
        raise AssertionError("Unexpected cross-class outcome versions")
    if sparse.get("adjudication_source_version") != 207 or sparse.get("target_label_version") != 208:
        raise AssertionError("Unexpected sparse outcome versions")
    cross_outcomes = cross["reviewed_outcomes"]
    sparse_outcomes = sparse["reviewed_outcomes"]
    if len(cross_outcomes) != 23 or len(sparse_outcomes) != 60:
        raise AssertionError("V208 batch outcome count mismatch")

    tracked_remove = {}
    untracked_remove = {}
    relinks = {}

    for outcome in cross_outcomes:
        video = outcome["video"]
        idx = int(outcome["review_index"])
        for frame in outcome.get("root_remove_tracked_frames", []):
            key = (video, int(frame), int(outcome["tracked_id"]))
            add_unique(tracked_remove, key, {
                "class": outcome["tracked_class"],
                "reason": outcome["root_evidence"],
                "sources": [f"cross-class review #{idx}"],
                "repair_type": "cross_class_tracked_row",
            }, merge=True)
        if outcome.get("root_remove_untracked_row"):
            key = (
                video, int(outcome["frame"]), outcome["untracked_class"],
                tuple(float(x) for x in outcome["untracked_xyxy"]),
            )
            add_unique(untracked_remove, key, {
                "reason": outcome["root_evidence"],
                "sources": [f"cross-class review #{idx}"],
                "repair_type": "cross_class_untracked_row",
            })

    for outcome in sparse_outcomes:
        video = outcome["video"]
        idx = int(outcome["review_index"])
        for frame in outcome.get("root_remove_tracked_frames", []):
            key = (video, int(frame), int(outcome["track_id"]))
            add_unique(tracked_remove, key, {
                "class": outcome["class"],
                "reason": outcome["root_evidence"],
                "sources": [f"sparse review #{idx}"],
                "repair_type": "sparse_tracked_row",
            }, merge=True)
        for row in outcome.get("root_remove_untracked_rows", []):
            key = (
                video, int(row["frame"]), row["class"],
                tuple(float(x) for x in row["xyxy"]),
            )
            add_unique(untracked_remove, key, {
                "reason": row["reason"],
                "sources": [f"sparse review #{idx}"],
                "repair_type": "sparse_untracked_row",
            })
        for row in outcome.get("root_relinks", []):
            key = (video, int(row["frame"]), int(row["old_track_id"]))
            add_unique(relinks, key, {
                "class": row["class"],
                "new_track_id": int(row["new_track_id"]),
                "xyxy": [float(x) for x in row["xyxy"]],
                "reason": row["reason"],
                "sources": [f"sparse review #{idx}"],
            })

    if len(tracked_remove) != 44 or len(untracked_remove) != 11 or len(relinks) != 1:
        raise AssertionError(
            f"Unexpected unique repair counts: tracked={len(tracked_remove)}, "
            f"untracked={len(untracked_remove)}, relinks={len(relinks)}"
        )
    if set(tracked_remove).intersection(relinks):
        raise AssertionError("A row is both removed and relinked")

    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(paths)}")
    STAGING.mkdir()

    seen_tracked, seen_untracked, seen_relinks = set(), set(), set()
    removed_details, relink_details = [], []
    removed_by_video = Counter()
    changed_pairs = []
    frames = input_boxes = output_boxes = 0
    ids_by_video = {path.stem: set() for path in paths}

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
                original_ids = {int(d["track_id"]) for d in record["detections"] if d.get("track_id") is not None}
                ids_by_video[video].update(original_ids)
                kept = []
                changed = False
                for row in record["detections"]:
                    tid = row.get("track_id")
                    tracked_key = (video, frame, int(tid)) if tid is not None else None
                    if tracked_key in tracked_remove:
                        spec = tracked_remove[tracked_key]
                        if row.get("class") != spec["class"]:
                            raise AssertionError(f"Tracked target class mismatch at {tracked_key}: {row}")
                        if tracked_key in seen_tracked:
                            raise AssertionError(f"Duplicate tracked target row: {tracked_key}")
                        seen_tracked.add(tracked_key)
                        removed_details.append({
                            "video": video, "frame": frame, "class": row["class"],
                            "track_id": tid, "xyxy": row["xyxy"], **spec,
                        })
                        removed_by_video[video] += 1
                        changed = True
                        continue

                    if tid is None:
                        matches = []
                        for key in untracked_remove:
                            if key[0] == video and key[1] == frame and key[2] == row.get("class") and same_box(key[3], row["xyxy"]):
                                matches.append(key)
                        if len(matches) > 1:
                            raise AssertionError(f"Ambiguous untracked removal key at {video}:{frame}: {row}")
                        if matches:
                            key = matches[0]
                            if key in seen_untracked:
                                raise AssertionError(f"Duplicate untracked target row: {key}")
                            seen_untracked.add(key)
                            spec = untracked_remove[key]
                            removed_details.append({
                                "video": video, "frame": frame, "class": row["class"],
                                "track_id": None, "xyxy": row["xyxy"], **spec,
                            })
                            removed_by_video[video] += 1
                            changed = True
                            continue

                    if tracked_key in relinks:
                        spec = relinks[tracked_key]
                        if tid is None or row.get("class") != spec["class"] or not same_box(row["xyxy"], spec["xyxy"]):
                            raise AssertionError(f"Relink row mismatch at {tracked_key}: {row}")
                        if spec["new_track_id"] in original_ids:
                            raise AssertionError(f"Relink target ID already has a row in {video}:{frame}")
                        updated = dict(row)
                        updated["track_id"] = spec["new_track_id"]
                        kept.append(updated)
                        seen_relinks.add(tracked_key)
                        relink_details.append({
                            "video": video, "frame": frame, "old_track_id": tid,
                            "new_track_id": spec["new_track_id"], "class": row["class"],
                            "xyxy": row["xyxy"], "reason": spec["reason"], "sources": spec["sources"],
                        })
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
        raise AssertionError(f"Tracked targets not found: {set(tracked_remove) - seen_tracked}")
    if seen_untracked != set(untracked_remove):
        raise AssertionError(f"Untracked targets not found: {set(untracked_remove) - seen_untracked}")
    if seen_relinks != set(relinks):
        raise AssertionError(f"Relink targets not found: {set(relinks) - seen_relinks}")
    for key, spec in relinks.items():
        if spec["new_track_id"] not in ids_by_video[key[0]]:
            raise AssertionError(f"Relink target track does not exist elsewhere in video: {key}")
    if frames != 26667 or input_boxes != 2162819:
        raise AssertionError(f"Unexpected V207 totals: {frames=} {input_boxes=}")
    expected_output_boxes = input_boxes - len(tracked_remove) - len(untracked_remove)
    if output_boxes != expected_output_boxes:
        raise AssertionError(f"Unexpected output rows: {output_boxes=} {expected_output_boxes=}")

    # Independent frame-by-frame reconstruction: only adjudicated rows may be
    # absent, and the single approved short ID handoff is the only ID change.
    checked = checked_boxes = 0
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                before, after = json.loads(before_line), json.loads(after_line)
                expected = []
                for row in before["detections"]:
                    tid = row.get("track_id")
                    tracked_key = (video, frame, int(tid)) if tid is not None else None
                    if tracked_key in tracked_remove:
                        continue
                    if tid is None:
                        if any(k[0] == video and k[1] == frame and k[2] == row.get("class") and same_box(k[3], row["xyxy"]) for k in untracked_remove):
                            continue
                    expected_row = dict(row)
                    if tracked_key in relinks:
                        expected_row["track_id"] = relinks[tracked_key]["new_track_id"]
                    expected.append(expected_row)
                if expected != after["detections"]:
                    raise AssertionError(f"Frame reconstruction mismatch {video}:{frame}")
                before_meta = {k: v for k, v in before.items() if k != "detections"}
                after_meta = {k: v for k, v in after.items() if k != "detections"}
                if before_meta != after_meta:
                    raise AssertionError(f"Frame metadata changed {video}:{frame}")
                checked += 1
                checked_boxes += len(expected)
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (checked, checked_boxes) != (frames, output_boxes):
        raise AssertionError("Independent frame reconstruction totals differ")

    audit = {
        "status": "passed", "version": 208, "parent_version": 207,
        "videos": 13, "frames": frames, "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_rows": len(removed_details),
        "removed_tracked_rows": len(seen_tracked),
        "removed_untracked_rows": len(seen_untracked),
        "relinked_rows": len(relink_details),
        "changed_video_frame_pairs": changed_pairs,
        "removed_rows_by_video": dict(removed_by_video),
        "removed_details": removed_details,
        "relinked_details": relink_details,
        "checks": [
            "only exact root-adjudicated V208 tracked and untracked rows were removed",
            "the single documented PTIT002 person ID handoff was applied after exact row validation",
            "all other detections and frame metadata reconstruct exactly from V207",
            "independent frame-by-frame reconstruction passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    STAGING.rename(OUTPUT)

    decision = {
        "selection_source_version": 207, "source_version": 207, "target_version": 208,
        "sparse_review_batch": "short_track_noise_review_v208_batch1",
        "cross_class_review_batch": "untracked_short_cross_class_review_v208_batch1",
        "sparse_root_verdict_counts": sparse["root_verdict_counts"],
        "cross_class_root_verdict_counts": cross["root_verdict_counts"],
        "integrity_audit": audit,
        "no_automatic_deletion_by_track_length": True,
        "bicycles_kept_as_out_of_scope_when_visually_real": True,
    }
    DECISION.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": audit["status"], "videos": 13, "frames": frames,
        "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_rows": len(removed_details), "tracked_rows": len(seen_tracked),
        "untracked_rows": len(seen_untracked), "relinked_rows": len(relink_details),
        "changed_video_frame_pairs": len(changed_pairs),
        "output": str(OUTPUT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

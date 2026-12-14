"""Apply only unanimous V197 short-track false-positive removals."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v197_batch1"
SOURCE = ROOT / "botsort_by_class_60_repaired_v196"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v197"
STAGING = ROOT / "botsort_by_class_60_repaired_v197.partial"

DELETE_INDICES = {12, 13}

REVIEWER_VOTES = {
    1: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    2: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    3: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    4: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    5: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    6: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    7: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    8: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    9: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    10: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    11: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    12: {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_error": "DELETE"},
    13: {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_error": "DELETE"},
    14: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_error": "HOLD"},
    15: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    16: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    17: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    18: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    19: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    20: {"cross_class": "KEEP", "fixed_background": "DELETE", "repeat_error": "KEEP"},
}

REASONS = {
    12: (
        "All three reviewers confirmed HUST003 car ID206 is repeatedly boxed on the "
        "fixed rooftop tank/roof fixture across frames 160-162."
    ),
    13: (
        "All three reviewers confirmed HUST002 car ID5474 is repeatedly boxed on the "
        "fixed red awning/sign across frames 1779-1780."
    ),
}


def row_matches(row, spec):
    return (
        row.get("class") == spec["class"]
        and row.get("track_id") == spec["track_id"]
        and row.get("xyxy") == spec["xyxy"]
        and row.get("conf") == spec["conf"]
    )


def verdict(index):
    votes = list(REVIEWER_VOTES[index].values())
    if votes.count("DELETE") == 3:
        return "DELETE"
    if votes.count("KEEP") >= 2:
        return "KEEP"
    return "HOLD"


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V197 output/staging exists; refusing to overwrite")
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 196:
        raise AssertionError("V196 source integrity did not pass")

    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(files)}")
    candidates_path = BATCH / "review_candidates.json"
    candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(range(1, 21)):
        raise AssertionError("V197 candidate list is incomplete or duplicated")

    outcomes = []
    track_specs = []
    for index, row in sorted(by_index.items()):
        votes = REVIEWER_VOTES[index]
        decision = verdict(index)
        reason = REASONS.get(
            index,
            "Retained: visual review did not establish a deletion-safe false-positive consensus.",
        )
        row["verdict"] = decision
        row["reviewer_votes"] = votes
        row["evidence"] = reason
        outcomes.append({
            "review_index": index,
            "video": row["video"],
            "class": row["class"],
            "track_id": row["track_id"],
            "frames": row["frames"],
            "verdict": decision,
            "evidence": reason,
            "reviewer_votes": votes,
        })
        if decision != "DELETE":
            continue
        if index not in DELETE_INDICES:
            raise AssertionError(f"Unexpected deletion candidate #{index}")
        if len(row["frames"]) != len(row["detections"]):
            raise AssertionError(f"Frame/detection mismatch at candidate #{index}")
        for frame, detection in zip(row["frames"], row["detections"]):
            track_specs.append({
                "video": row["video"],
                "frame": int(frame),
                "class": detection["class"],
                "track_id": detection["track_id"],
                "xyxy": detection["xyxy"],
                "conf": detection["conf"],
                "review_index": index,
                "reason": reason,
            })

    if len(track_specs) != 5 or {s["review_index"] for s in track_specs} != DELETE_INDICES:
        raise AssertionError("V197 must remove exactly the five rows in two unanimous tracks")

    ops = {}
    for spec in track_specs:
        key = (spec["video"], spec["frame"])
        ops.setdefault(key, []).append(spec)

    STAGING.mkdir()
    input_frames = input_boxes = output_boxes = removed_rows = 0
    changed_pairs = set()
    for source_path in files:
        video = source_path.stem
        with source_path.open(encoding="utf-8") as source, (STAGING / source_path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as destination:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical source frame {video}:{frame}")
                input_frames += 1
                input_boxes += len(record["detections"])
                remove_indices = set()
                for spec in ops.get((video, frame), []):
                    matches = [i for i, row in enumerate(record["detections"]) if row_matches(row, spec)]
                    if len(matches) != 1:
                        raise AssertionError(f"Missing or ambiguous reviewed row: {spec}")
                    remove_indices.add(matches[0])
                if remove_indices:
                    removed_rows += len(remove_indices)
                    changed_pairs.add((video, frame))
                    record["detections"] = [
                        row for i, row in enumerate(record["detections"]) if i not in remove_indices
                    ]
                output_boxes += len(record["detections"])
                destination.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if (input_frames, removed_rows, output_boxes) != (26667, 5, input_boxes - 5):
        raise AssertionError("V197 totals differ from the reviewed exact-row manifest")

    checked_frames = checked_boxes = 0
    for source_path in files:
        video = source_path.stem
        with source_path.open(encoding="utf-8") as source, (STAGING / source_path.name).open(
            encoding="utf-8"
        ) as destination:
            for frame, (before_line, after_line) in enumerate(zip(source, destination)):
                expected = copy.deepcopy(json.loads(before_line))
                remove_indices = set()
                for spec in ops.get((video, frame), []):
                    matches = [i for i, row in enumerate(expected["detections"]) if row_matches(row, spec)]
                    if len(matches) != 1:
                        raise AssertionError(f"Cannot reconstruct reviewed deletion: {spec}")
                    remove_indices.add(matches[0])
                if remove_indices:
                    expected["detections"] = [
                        row for i, row in enumerate(expected["detections"]) if i not in remove_indices
                    ]
                actual = json.loads(after_line)
                if expected != actual:
                    raise AssertionError(f"Unapproved change at {video}:{frame}")
                checked_frames += 1
                checked_boxes += len(actual["detections"])
            if source.readline() or destination.readline():
                raise AssertionError(f"Frame count changed for {video}")
    if (checked_frames, checked_boxes) != (26667, output_boxes):
        raise AssertionError("Independent frame reconstruction totals differ")

    audit = {
        "status": "passed",
        "version": 197,
        "parent_version": 196,
        "videos": len(files),
        "frames": input_frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_boxes": removed_rows,
        "removed_reviewed_tracks": [
            {"video": "hust_003", "class": "car", "track_id": 206, "frames": [160, 161, 162]},
            {"video": "hust_002", "class": "car", "track_id": 5474, "frames": [1779, 1780]},
        ],
        "changed_video_frame_pairs": len(changed_pairs),
        "checks": [
            "only five exact rows from two unanimously confirmed fixed-background tracks were removed",
            "all 13 videos and 26,667 canonical frames were retained",
            "all other detections and frame metadata match V196",
            "independent frame-by-frame reconstruction from V196 passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)

    candidates_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    (BATCH / "review_outcomes.json").write_text(
        json.dumps({"source_version": 196, "outcomes": outcomes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    notes = (
        "# V197 sparse-track visual review\n\n"
        "Three independent visual passes covered 20 new tracks with 1-5 boxes. "
        "All three reviewers confirmed HUST003 car ID206 (frames 160-162) and HUST002 car ID5474 "
        "(frames 1779-1780) as detections on fixed rooftop/awning structures; only those five exact "
        "rows were removed. Other candidates were kept or held. HUST002 bicycle ID77 by the gate "
        "was disputed and retained.\n"
    )
    (BATCH / "review_notes.md").write_text(notes, encoding="utf-8")
    decision = {
        "source_version": 196,
        "target_version": 197,
        "review_batch": BATCH.name,
        "method": "Three independent visual reviews of 20 new 1-5-box tracks using source frames, enlarged crops, and adjacent temporal context. Only unanimous fixed-background false positives were removed.",
        "reviewed_short_tracks_count": 20,
        "reviewed_outcomes": outcomes,
        "reviewed_track_suppressions": track_specs,
        "integrity_audit": audit,
        "expected_removed_rows": 5,
        "expected_output_box_count": output_boxes,
    }
    (GAP / "sparse_noise_decision_v197.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": OUTPUT.name, **audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

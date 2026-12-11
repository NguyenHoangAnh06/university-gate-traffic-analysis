"""Apply only unanimous V198 short-track false-positive removals."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v198_batch1"
SOURCE = ROOT / "botsort_by_class_60_repaired_v197"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v198"
STAGING = ROOT / "botsort_by_class_60_repaired_v198.partial"

DELETE_INDICES = {15}

REVIEWER_VOTES = {
    1: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    2: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    3: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    4: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    5: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    6: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    7: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    8: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    9: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    10: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_error": "HOLD"},
    11: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    12: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    13: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    14: {"cross_class": "KEEP", "fixed_background": "HOLD", "repeat_error": "HOLD"},
    15: {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_error": "DELETE"},
    16: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    17: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    18: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    19: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    20: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
}

REASONS = {
    15: (
        "All three reviewers confirmed HUST002 car ID3200 boxes cover the fixed sloped "
        "kiosk roof/trim at frames 835-836; the separate white SUV stays above the box."
    ),
}
ROOT_ADJUDICATIONS = {
    2: (
        "KEEP after reviewing frames 2213-2217: the red-clothed pedestrian moves through "
        "the gap and is progressively occluded by successive bridge supports."
    ),
}
REVIEW_REASONS = {
    10: "HOLD: the motorcycle-class box is partly hidden by a tree; an object is present, but class and extent are uncertain.",
    11: "HOLD: the distant road object is only a few pixels wide, so vehicle class and box extent cannot be confirmed.",
    13: "HOLD: the two boxes cover a red/gray vehicle-like shape behind a tree and fence; it could be a partially occluded vehicle or fixed background.",
    14: "HOLD: the car candidate is clipped at the right image edge; there is not enough visible extent to verify it.",
    16: "HOLD: the bicycle boxes cover mostly a flowering planter, but parked bicycle parts overlap the area and could be occluded by the shrub.",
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
    if index in ROOT_ADJUDICATIONS:
        return "KEEP"
    if votes.count("KEEP") >= 2:
        return "KEEP"
    return "HOLD"


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V198 output/staging exists; refusing to overwrite")
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 197:
        raise AssertionError("V197 source integrity did not pass")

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
        reason = REASONS.get(index) or ROOT_ADJUDICATIONS.get(index) or REVIEW_REASONS.get(
            index, "KEEP: visual reviewers found a plausible road user or vehicle; no deletion-safe false-positive evidence."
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

    if len(track_specs) != 2 or {s["review_index"] for s in track_specs} != DELETE_INDICES:
        raise AssertionError("V198 must remove exactly two rows in the unanimous track")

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

    if (input_frames, removed_rows, output_boxes) != (26667, 2, input_boxes - 2):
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
        "version": 198,
        "parent_version": 197,
        "videos": len(files),
        "frames": input_frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_boxes": removed_rows,
        "removed_reviewed_tracks": [
            {"video": "hust_002", "class": "car", "track_id": 3200, "frames": [835, 836]},
        ],
        "changed_video_frame_pairs": len(changed_pairs),
        "checks": [
            "only the two exact rows from unanimously confirmed fixed-background car ID3200 were removed",
            "all 13 videos and 26,667 canonical frames were retained",
            "all other detections and frame metadata match V197",
            "independent frame-by-frame reconstruction from V197 passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)

    candidates_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    (BATCH / "review_outcomes.json").write_text(
        json.dumps({"source_version": 197, "outcomes": outcomes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    notes = (
        "# V198 sparse-track visual review\n\n"
        "Three independent visual passes covered 20 new tracks with 1-5 boxes. "
        "All three reviewers confirmed HUST002 car ID3200 (frames 835-836) is a false detection on a fixed sloped kiosk roof below a separate white SUV; only its two exact rows were removed. "
        "The singleton VUTM001 person ID113088 was kept after adjacent frames showed a red-clothed pedestrian moving through and behind bridge supports. Other disputed candidates were preserved or held.\n"
    )
    (BATCH / "review_notes.md").write_text(notes, encoding="utf-8")
    decision = {
        "source_version": 197,
        "target_version": 198,
        "review_batch": BATCH.name,
        "method": "Three independent visual reviews of 20 new 1-5-box tracks using source frames, enlarged crops, and adjacent temporal context. Only unanimous fixed-background false positives were removed.",
        "reviewed_short_tracks_count": 20,
        "reviewed_outcomes": outcomes,
        "reviewed_track_suppressions": track_specs,
        "integrity_audit": audit,
        "root_adjudications": ROOT_ADJUDICATIONS,
        "expected_removed_rows": 2,
        "expected_output_box_count": output_boxes,
    }
    (GAP / "sparse_noise_decision_v198.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": OUTPUT.name, **audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Apply the two consensus fixed-background deletions from the V195 review batch."""

import copy
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v195_batch1"
SOURCE = ROOT / "botsort_by_class_60_repaired_v194"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v195"
STAGING = ROOT / "botsort_by_class_60_repaired_v195.partial"

VOTES = {
    1: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    2: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    3: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    4: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    5: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    6: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    7: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    8: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    9: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    10: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    11: {"cross_class": "KEEP", "fixed_background": "HOLD", "repeat_review": "KEEP"},
    12: {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_review": "DELETE"},
    13: {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_review": "DELETE"},
    14: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    15: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    16: {"cross_class": "HOLD", "fixed_background": "DELETE", "repeat_review": "KEEP"},
    17: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    18: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "DELETE"},
    19: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    20: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "HOLD"},
}

DELETE_INDICES = {12, 13}
REASONS = {
    12: (
        "Two of three independent reviews and direct temporal crop inspection identify this as a "
        "fixed silver rooftop tank/fixture on the HUST001 guard kiosk, not a car. The object is "
        "unchanged in frames 97-101 while traffic moves nearby."
    ),
    13: (
        "Two of three independent reviews identify both boxes as a fixed pale rooftop/kiosk "
        "feature, not a vehicle. The object and surrounding roof/window geometry stay fixed in "
        "frames 1218-1223 while nearby traffic changes."
    ),
}


def row_matches(row, spec):
    return (
        row.get("class") == spec["class"]
        and row.get("track_id") == spec["track_id"]
        and row.get("xyxy") == spec["xyxy"]
        and row.get("conf") == spec["conf"]
    )


def verdict_for(index):
    votes = list(VOTES[index].values())
    if votes.count("DELETE") >= 2:
        return "DELETE"
    if votes.count("KEEP") >= 2:
        return "KEEP"
    return "HOLD"


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V195 output/staging exists; refusing to overwrite")
    source_integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_integrity.get("status") != "passed" or source_integrity.get("version") != 194:
        raise AssertionError("V194 source integrity did not pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 input videos, found {len(files)}")

    candidates = json.loads((BATCH / "review_candidates.json").read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(range(1, 21)):
        raise AssertionError("V195 candidate list is incomplete or duplicated")

    specs = []
    outcomes = []
    for index, row in sorted(by_index.items()):
        votes = VOTES[index]
        verdict = verdict_for(index)
        reason = REASONS.get(
            index,
            "No deletion consensus. Plausible moving, parked, occluded or edge-clipped objects are retained; unresolved sparse tracks remain held.",
        )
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
        if index not in DELETE_INDICES or verdict != "DELETE":
            continue
        for frame, detection in zip(row["frames"], row["detections"]):
            spec = {
                "video": row["video"],
                "frame": int(frame),
                "class": detection["class"],
                "track_id": detection["track_id"],
                "xyxy": detection["xyxy"],
                "conf": detection["conf"],
                "review_index": index,
                "reason": REASONS[index],
            }
            path = SOURCE / f"{spec['video']}.jsonl"
            with path.open(encoding="utf-8") as stream:
                for current, line in enumerate(stream):
                    if current == spec["frame"]:
                        exact = [d for d in json.loads(line)["detections"] if row_matches(d, spec)]
                        if len(exact) != 1:
                            raise AssertionError(f"Expected one exact reviewed row, got {len(exact)}: {spec}")
                        break
                else:
                    raise AssertionError(f"Missing source frame for reviewed row: {spec}")
            specs.append(spec)

    if len(specs) != 3:
        raise AssertionError(f"Expected 3 exact rows in two confirmed tracks, got {len(specs)}")
    operations = defaultdict(list)
    for spec in specs:
        operations[(spec["video"], spec["frame"])].append(spec)

    STAGING.mkdir()
    input_frames = input_boxes = output_boxes = removed = 0
    changed = set()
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
                remove = []
                for spec in operations.get((video, frame), []):
                    matches = [i for i, row in enumerate(record["detections"]) if row_matches(row, spec)]
                    if len(matches) != 1:
                        raise AssertionError(f"Missing or ambiguous reviewed row: {spec}")
                    remove.append(matches[0])
                if len(remove) != len(set(remove)):
                    raise AssertionError(f"Conflicting delete rows at {video}:{frame}")
                if remove:
                    remove_set = set(remove)
                    record["detections"] = [r for i, r in enumerate(record["detections"]) if i not in remove_set]
                    removed += len(remove)
                    changed.add((video, frame))
                output_boxes += len(record["detections"])
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if (input_frames, removed, output_boxes, len(changed)) != (26667, 3, input_boxes - 3, 3):
        raise AssertionError("V195 totals differ from the exact reviewed deletion manifest")

    checked_frames = checked_boxes = 0
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                expected = copy.deepcopy(json.loads(before_line))
                for spec in operations.get((video, frame), []):
                    matches = [i for i, row in enumerate(expected["detections"]) if row_matches(row, spec)]
                    if len(matches) != 1:
                        raise AssertionError(f"Cannot reconstruct exact deletion: {spec}")
                    expected["detections"].pop(matches[0])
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
        "version": 195,
        "parent_version": 194,
        "videos": len(files),
        "frames": input_frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_boxes": removed,
        "changed_video_frame_pairs": len(changed),
        "checks": [
            "only three exact rows from two unanimously confirmed fixed-background tracks were removed",
            "all 13 videos and 26,667 canonical frames were retained",
            "all other detections and metadata match V194",
            "independent frame-by-frame reconstruction from V194 passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)

    (BATCH / "review_candidates.json").write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    (BATCH / "review_outcomes.json").write_text(
        json.dumps({"source_version": 194, "outcomes": outcomes}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (BATCH / "review_notes.md").write_text(
        "# V195 sparse-track review\n\n"
        "Twenty new 1-5-box tracks were reviewed by three independent passes with enlarged crops and temporal context. "
        "The two HUST001 car tracklets (ID458 at f99 and ID4868 at f1220-1221) were unanimously confirmed as fixed "
        "rooftop/kiosk fixtures and deleted. IDs 1595 (HUST003 bicycle) and 203 "
        "(HUCE001 bicycle) remain HOLD because reviewers could not distinguish static/occluded objects from plausible "
        "road users. No other sparse row was removed.\n",
        encoding="utf-8",
    )
    decision = {
        "source_version": 194,
        "target_version": 195,
        "review_batch": "short_track_noise_review_v195_batch1",
        "method": "Three independent read-only visual reviews of 20 new 1-5-box tracks, enlarged crops, and adjacent frames. Applied only exact rows from two unanimously confirmed fixed-background tracklets; unresolved cases remain held.",
        "reviewed_short_tracks_count": 20,
        "reviewed_outcomes": outcomes,
        "reviewed_suppressions": specs,
        "integrity_audit": audit,
        "expected_removed_rows": 3,
        "expected_output_box_count": output_boxes,
    }
    (GAP / "sparse_noise_decision_v195.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": OUTPUT.name, **audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Restore two underpass vehicle tracks after adjacent-frame re-adjudication.

V191 had removed VUTM001 IDs 52 and 250 as suspected printed backgrounds.
Sequential source frames show both are moving road vehicles passing behind
the support columns. Restore only those nine exact tracked rows from V188.
"""

import copy
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v191"
REFERENCE = ROOT / "botsort_by_class_60_repaired_v188"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v193"
STAGING = ROOT / "botsort_by_class_60_repaired_v193.partial"
SPECS = [
    # VUTM001 truck ID52: a real light-colored vehicle emerges from behind the support.
    (52, 57), (52, 58), (52, 59), (52, 60), (52, 61),
    # VUTM001 truck ID250: a second real vehicle passes through the same opening.
    (250, 938), (250, 939), (250, 940), (250, 941),
]


def load_frames(path, wanted):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for frame, line in enumerate(stream):
            if frame in wanted:
                result[frame] = json.loads(line)
                if len(result) == len(wanted):
                    break
    if set(result) != set(wanted):
        raise AssertionError(f"Missing frames in {path}: {sorted(set(wanted) - set(result))}")
    return result


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V193 output/staging exists; refusing to overwrite")
    for path, version in ((SOURCE / "integrity_audit.json", 191), (REFERENCE / "integrity_audit.json", 188)):
        audit = json.loads(path.read_text(encoding="utf-8"))
        if audit.get("status") != "passed" or audit.get("version") != version:
            raise AssertionError(f"V{version} integrity did not pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(files)}")

    frames_needed = {frame for _, frame in SPECS}
    reference = load_frames(REFERENCE / "vutm_001.jsonl", frames_needed)
    rows_by_frame = defaultdict(list)
    for track_id, frame in SPECS:
        matches = [row for row in reference[frame]["detections"] if row.get("track_id") == track_id]
        if len(matches) != 1:
            raise AssertionError(f"Expected one reference row for ID{track_id} at f{frame}, got {len(matches)}")
        rows_by_frame[frame].append(copy.deepcopy(matches[0]))

    STAGING.mkdir()
    input_frames = input_boxes = output_boxes = restored = 0
    changed = set()
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                input_frames += 1
                input_boxes += len(record["detections"])
                additions = rows_by_frame.get(frame, []) if video == "vutm_001" else []
                for row in additions:
                    if any(existing.get("track_id") == row.get("track_id") for existing in record["detections"]):
                        raise AssertionError(f"ID already exists at {video}:{frame}: {row}")
                    record["detections"].append(copy.deepcopy(row))
                    restored += 1
                    changed.add((video, frame))
                output_boxes += len(record["detections"])
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    if (input_frames, restored, output_boxes, len(changed)) != (26667, 9, input_boxes + 9, 9):
        raise AssertionError("V193 restoration totals differ from the exact track list")

    # Independently reconstruct all 13 files from V191 plus the nine reference rows.
    checked_frames = checked_boxes = 0
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                expected = copy.deepcopy(json.loads(before_line))
                additions = rows_by_frame.get(frame, []) if video == "vutm_001" else []
                expected["detections"].extend(copy.deepcopy(additions))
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
        "status": "passed", "version": 193, "parent_version": 191,
        "reference_version": 188, "videos": len(files), "frames": input_frames,
        "input_boxes": input_boxes, "output_boxes": output_boxes,
        "restored_boxes": restored, "changed_video_frame_pairs": len(changed),
        "restored_tracks": [
            {"video": "vutm_001", "track_id": 52, "class": "truck", "frames": [57, 58, 59, 60, 61]},
            {"video": "vutm_001", "track_id": 250, "class": "truck", "frames": [938, 939, 940, 941]},
        ],
        "reason": "Adjacent-frame source crops show each vehicle emerges from behind a structural support and moves/changes visibility; neither is a fixed printed image.",
        "checks": [
            "only nine exact tracked rows from the verified V188 reference were restored",
            "all 13 videos and 26,667 canonical frames were retained",
            "all V191 detections and metadata remain unchanged",
            "independent frame-by-frame reconstruction from V191 passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)

    decision = {
        "source_version": 191, "target_version": 193, "reference_version": 188,
        "method": "Root re-inspected consecutive source frames for V187 track ID250 and V190 track ID52 after V193 cross-class pair context showed vehicles passing behind the same support. Restored both real moving vehicles; only those exact tracked rows were added.",
        "restored_tracks": audit["restored_tracks"], "integrity_audit": audit,
    }
    (GAP / "sparse_noise_restoration_v193.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for version, indexes, batch_dir in (
        (189, {19}, GAP / "short_track_noise_review_v187_batch1"),
        (191, {19}, GAP / "short_track_noise_review_v190_batch1"),
    ):
        candidates_path = batch_dir / "review_candidates.json"
        candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
        for row in candidates:
            if int(row["review_index"]) in indexes and row.get("track_id") in {52, 250}:
                row["verdict"] = "KEEP_AFTER_TEMPORAL_ADJUDICATION"
                row["evidence"] = "Root reviewed consecutive source frames: this is a real vehicle moving behind the overpass support, not a fixed printed image. The exact track rows were restored in V193."
                row["reviewer_votes"] = row.get("reviewer_votes", {})
                row["reviewer_votes"]["root_adjudication"] = "KEEP"
        candidates_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
        outcomes_path = batch_dir / "review_outcomes.json"
        outcomes = json.loads(outcomes_path.read_text(encoding="utf-8"))
        for row in outcomes.get("outcomes", []):
            if int(row.get("review_index", -1)) in indexes and row.get("track_id") in {52, 250}:
                row["verdict"] = "KEEP_AFTER_TEMPORAL_ADJUDICATION"
                row["evidence"] = "Root reviewed consecutive source frames and confirmed a moving road vehicle behind the support. Restored in V193."
                row.setdefault("reviewer_votes", {})["root_adjudication"] = "KEEP"
        outcomes_path.write_text(json.dumps(outcomes, ensure_ascii=False, indent=2), encoding="utf-8")

    for path, label_version in (
        (GAP / "sparse_noise_decision_v189.json", 189),
        (GAP / "sparse_noise_decision_v191.json", 191),
    ):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["superseded_rows_restored_in_version"] = 193
        payload["superseded_reason"] = "Consecutive source-frame inspection confirmed the underpass detections were moving vehicles, not fixed printed images."
        payload["restored_track_version"] = label_version
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"output": OUTPUT.name, **audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

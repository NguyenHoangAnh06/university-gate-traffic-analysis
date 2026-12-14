"""Correct V194 after a follow-up review changed one edge-case verdict to HOLD."""

import copy
import json
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import apply_reviewed_sparse_cross_class_repairs_v194 as review_data  # noqa: E402


ROOT = SCRIPT_DIR.parent / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v193"
TARGET = ROOT / "botsort_by_class_60_repaired_v194"
TARGET_VIDEO = "vutm_002"
TARGET_FRAME = 933


def row_matches(row, candidate_row):
    return row.get("track_id") is None and all(
        row.get(key) == value for key, value in candidate_row.items()
    )


def load_review_data():
    batches = {}
    operations = {}
    for version in (192, 193):
        batch = GAP / f"untracked_short_cross_class_review_v{version}_batch1"
        candidates = json.loads((batch / "review_candidates.json").read_text(encoding="utf-8"))
        batches[version] = (batch, candidates)
        for index, candidate in enumerate(candidates, 1):
            if index not in review_data.SELECTED[version]:
                continue
            key = (candidate["video"], int(candidate["frame"]))
            if key in operations:
                raise AssertionError(f"Two selected rows share one frame: {key}")
            operations[key] = candidate["untracked"]
    return batches, operations


def restore_held_row_from_reference():
    source_path = SOURCE / f"{TARGET_VIDEO}.jsonl"
    target_path = TARGET / f"{TARGET_VIDEO}.jsonl"
    temp_path = TARGET / f"{TARGET_VIDEO}.jsonl.corrected.tmp"
    if temp_path.exists():
        raise FileExistsError(temp_path)
    candidates = json.loads((GAP / "untracked_short_cross_class_review_v193_batch1" / "review_candidates.json").read_text(encoding="utf-8"))
    candidate = candidates[3]
    if candidate["video"] != TARGET_VIDEO or int(candidate["frame"]) != TARGET_FRAME:
        raise AssertionError("V193 candidate #4 is not the expected VUTM002 f933 row")
    if 4 in review_data.SELECTED[193]:
        raise AssertionError("The final V193 review still selects candidate #4")

    with source_path.open(encoding="utf-8") as source, target_path.open(encoding="utf-8") as target, temp_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as output:
        for frame, (source_line, target_line) in enumerate(zip(source, target)):
            if frame == TARGET_FRAME:
                source_record = json.loads(source_line)
                target_record = json.loads(target_line)
                source_rows = source_record["detections"]
                exact = [row for row in source_rows if row_matches(row, candidate["untracked"])]
                if len(exact) != 1:
                    raise AssertionError(f"Reference row is missing/ambiguous: {exact}")
                # V194 only differed at this frame by deleting the candidate;
                # all other selected rows are at different video-frame pairs.
                if (TARGET_VIDEO, TARGET_FRAME) in load_review_data()[1]:
                    raise AssertionError("Another selected row shares the restoration frame")
                if len(source_rows) != len(target_record["detections"]) + 1:
                    raise AssertionError("V194 f933 does not have exactly the reviewed row missing")
                target_record = copy.deepcopy(source_record)
                output.write(json.dumps(target_record, ensure_ascii=False, separators=(",", ":")) + "\n")
            else:
                output.write(target_line)
        if source.readline() or target.readline():
            raise AssertionError("Frame count changed while restoring the held row")
    temp_path.replace(target_path)


def refresh_review_artifacts(batches, operations, audit):
    outcomes = []
    suppressions = []
    for version, (batch, candidates) in batches.items():
        batch_outcomes = []
        for index, candidate in enumerate(candidates, 1):
            votes = review_data.VOTES[version][index]
            verdict = "DELETE_UNTRACKED" if index in review_data.SELECTED[version] else "HOLD"
            reason = review_data.REASONS[version][index]
            root_adjudication = (version, index) in review_data.ROOT_TEMPORAL_ADJUDICATIONS
            candidate.update({
                "review_index": index,
                "verdict": verdict,
                "evidence": reason,
                "reviewer_votes": votes,
                "root_temporal_adjudication": root_adjudication,
            })
            outcome = {
                "batch_version": version,
                "review_index": index,
                "video": candidate["video"],
                "frame": int(candidate["frame"]),
                "untracked": candidate["untracked"],
                "tracked": candidate["tracked"],
                "tracked_length": candidate["tracked_length"],
                "iou": candidate["iou"],
                "verdict": verdict,
                "evidence": reason,
                "reviewer_votes": votes,
                "root_temporal_adjudication": root_adjudication,
            }
            batch_outcomes.append(outcome)
            outcomes.append(outcome)
            if verdict == "DELETE_UNTRACKED":
                suppressions.append({
                    "batch_version": version,
                    "review_index": index,
                    "video": candidate["video"],
                    "frame": int(candidate["frame"]),
                    "class": candidate["untracked"]["class"],
                    "track_id": None,
                    "exact_row": candidate["untracked"],
                    "reason": reason,
                    "reviewer_votes": votes,
                    "root_temporal_adjudication": root_adjudication,
                })
        (batch / "review_candidates.json").write_text(
            json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (batch / "review_outcomes.json").write_text(json.dumps({
            "source_label_version": 191,
            "target_label_version": 194,
            "outcomes": batch_outcomes,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        count = len(review_data.SELECTED[version])
        (batch / "review_notes.md").write_text(
            f"# V{version} untracked short cross-class review\n\n"
            f"Reviewed all {len(candidates)} candidates with three independent visual passes. "
            f"The final V194 decision removes {count} exact untracked duplicate rows. "
            "Temporal adjudication confirmed the VUTM001 support-region targets are moving vehicles, so only their extra class hypotheses were removed. "
            "Unclear edge crops and subtype disputes without sufficient agreement remain HOLD.\n",
            encoding="utf-8",
        )

    decision_path = GAP / "sparse_cross_class_decision_v194.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision.update({
        "reviewed_outcomes": outcomes,
        "reviewed_suppressions": suppressions,
        "integrity_audit": audit,
        "correction_note": (
            "Initial execution removed 18 rows. A final vote reconciliation changed V193 candidate #4 "
            "(VUTM002 f933 edge-clipped car vs motorcycle ID28735) to HOLD because only one reviewer supported deletion. "
            "That exact row was restored from V193; final V194 removes 17 rows. "
            "VUTM001 IDs 556, 3260, and 1208 were visually adjudicated as moving vehicles; only co-located untracked duplicate hypotheses were removed."
        ),
        "initial_execution_removed_boxes": 18,
        "final_removed_boxes": 17,
        "restored_held_candidate": {
            "batch_version": 193,
            "review_index": 4,
            "video": TARGET_VIDEO,
            "frame": TARGET_FRAME,
            "verdict": "HOLD",
            "reason": review_data.REASONS[193][4],
            "reviewer_votes": review_data.VOTES[193][4],
        },
    })
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    batches, operations = load_review_data()
    restore_held_row_from_reference()

    input_boxes = output_boxes = frames = checked_frames = checked_boxes = 0
    changed = set()
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(files)}")
    for source_path in files:
        video = source_path.stem
        target_path = TARGET / source_path.name
        with source_path.open(encoding="utf-8") as source, target_path.open(encoding="utf-8") as target:
            for frame, (before_line, after_line) in enumerate(zip(source, target)):
                source_record = json.loads(before_line)
                expected = copy.deepcopy(source_record)
                input_boxes += len(source_record["detections"])
                spec = operations.get((video, frame))
                if spec is not None:
                    matches = [i for i, row in enumerate(expected["detections"]) if row_matches(row, spec)]
                    if len(matches) != 1:
                        raise AssertionError(f"Cannot reconstruct reviewed deletion at {video}:{frame}")
                    expected["detections"].pop(matches[0])
                    changed.add((video, frame))
                actual = json.loads(after_line)
                if expected != actual:
                    raise AssertionError(f"V194 differs outside final selected rows at {video}:{frame}")
                frames += 1
                checked_frames += 1
                output_boxes += len(actual["detections"])
                checked_boxes += len(actual["detections"])
            if source.readline() or target.readline():
                raise AssertionError(f"Frame count mismatch for {video}")

    if (frames, checked_frames, len(operations), input_boxes, output_boxes, checked_boxes) != (
        26667, 26667, 17, 2163818, 2163801, 2163801
    ):
        raise AssertionError("Final V194 totals do not match the reconciled review manifest")
    audit = {
        "status": "passed",
        "version": 194,
        "parent_version": 193,
        "videos": 13,
        "frames": frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_boxes": 17,
        "changed_video_frame_pairs": len(changed),
        "checks": [
            "final reviewer-vote reconciliation held V193 candidate #4 and restored its exact source row",
            "only 17 exact reviewed untracked cross-class duplicate rows were removed",
            "all 13 videos and 26,667 canonical frames were retained",
            "all tracked keeper rows and all other detections/metadata match V193",
            "independent reconstruction from V193 and the final selected-row manifest passed",
        ],
    }
    (TARGET / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (TARGET / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    refresh_review_artifacts(batches, operations, audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

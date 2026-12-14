"""Remove exact, reviewed untracked duplicates overlapping 1-5-box tracks."""

import copy
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v193"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v194"
STAGING = ROOT / "botsort_by_class_60_repaired_v194.partial"

# These are review-batch row numbers, not track IDs. Each selected row is an
# untracked hypothesis; its short tracked counterpart is retained.
SELECTED = {
    192: {2, 3, 4, 6, 9, 10, 12, 13},
    193: {7, 9, 11, 13, 15, 16, 18, 20, 21},
}

VOTES = {
    192: {
        1: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
        2: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        3: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        4: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        5: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
        6: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        7: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "HOLD"},
        8: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "HOLD"},
        9: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        10: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        11: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
        12: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        13: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        14: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    },
    193: {
        1: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
        2: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
        3: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
        4: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "HOLD"},
        5: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "HOLD"},
        6: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
        7: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        8: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "HOLD"},
        9: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        10: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
        11: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
        12: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
        13: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
        14: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
        15: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        16: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
        17: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "HOLD"},
        18: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        19: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
        20: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        21: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
        22: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    },
}

REASONS = {
    192: {
        1: "Exact edge overlap, but the clipped object and bicycle/motorcycle class are unresolved; retain both hypotheses.",
        2: "The truck row is a duplicate class hypothesis for the same short tracked car box; remove only the untracked truck row.",
        3: "One parked/leaning two-wheeler is visible; the untracked motorcycle row duplicates bicycle ID1175. Keep the tracked row.",
        4: "Near-exact same-frame bicycle/motorcycle duplicate of short motorcycle ID38425; remove only the untracked bicycle hypothesis.",
        5: "PTIT001 car ID3104 is clipped at the image edge and subtype remains unclear; keep the untracked truck hypothesis pending class review.",
        6: "VUTM001 truck ID706 and the untracked bus row cover the same vehicle in frame 2113. Adjacent boxes shrink and move deeper behind the support, confirming a real moving vehicle; remove only the duplicate bus hypothesis.",
        7: "The edge-clipped VUTM002 car/motorcycle overlap is too uncertain to suppress safely; hold.",
        8: "The HUST001 bicycle/motorcycle overlap has insufficient evidence to decide whether it is a duplicate; hold.",
        9: "The truck row duplicates the same short tracked car box; all three reviewers agreed. Remove only the untracked row.",
        10: "The truck row duplicates car ID1808 with near-identical coordinates; remove only the untracked row.",
        11: "The edge-clipped NEU002 car/motorcycle pair is ambiguous; hold.",
        12: "At frame 794 the truck row duplicates short car ID3104. Remove only this row; the related frame-789 candidate remains held.",
        13: "Near-exact bicycle-class duplicate of short motorcycle ID53881; remove only the untracked row.",
        14: "VUTM002 edge overlap is too ambiguous for deletion; hold.",
    },
    193: {
        1: "Tiny HUST002 edge overlap with car ID290 remains class/object ambiguous; hold.",
        2: "Tiny PTIT001 car/motorcycle overlap has only one reviewer supporting deletion; hold.",
        3: "Tiny VUTM001 edge overlap has only one reviewer supporting deletion; hold.",
        4: "Two reviewers agree the clipped car row duplicates motorcycle ID28735. Remove only the untracked car hypothesis; retain the motorcycle track for any later class check.",
        5: "HUST002 right-edge car/motorcycle overlap has two hold votes and insufficient crop evidence; hold.",
        6: "PTIT001 edge car/truck hypothesis remains ambiguous; hold.",
        7: "The untracked car box duplicates truck ID556. Temporal contact sheet f1596-f1602 shows the vehicle changing position/scale and becoming occluded behind the support; it is moving traffic, not a fixed panel. Remove only the duplicate untracked row and retain ID556.",
        8: "HUST002 right-edge car/motorcycle overlap has two hold votes and insufficient crop evidence; hold.",
        9: "The untracked motorcycle box duplicates car ID3260. Temporal contact sheet f1743-f1748 shows the black car moving and disappearing behind the support; remove only the duplicate row and retain ID3260.",
        10: "The untracked truck row is an exact-box duplicate of car ID2636 at the left edge. The track continues through f676 and f682-f683, confirming the same moving vehicle; subtype remains unclear and two reviewers held, so retain both class hypotheses for now.",
        11: "Two reviewers confirm the bicycle row duplicates motorcycle ID181 in adjacent frames f4-f5. Remove only the untracked bicycle hypotheses; retain ID181.",
        12: "The untracked bus row duplicates car ID2636 and the same moving white vehicle as f677. Vehicle identity is clear, but subtype remains unresolved and two reviewers held; retain both hypotheses for now.",
        13: "Two reviewers confirm the bicycle row duplicates motorcycle ID181 in adjacent frames f4-f5. Remove only the untracked bicycle hypotheses; retain ID181.",
        14: "The HUST002 car/motorcycle overlap remains class ambiguous; hold.",
        15: "The untracked motorcycle row duplicates car ID1208. Temporal contact sheet f691-f697 shows a brown pickup moving behind the support; remove only the extra class row and retain ID1208.",
        16: "Two reviewers confirm the untracked bicycle row duplicates moving motorcycle ID33506; remove only the bicycle hypothesis.",
        17: "VUTM001 clipped car/motorcycle identity and class remain unresolved; hold.",
        18: "The untracked truck row duplicates moving car ID1568. Consecutive boxes shift right across f319-f321; remove only the duplicate untracked row and retain ID1568.",
        19: "VUTM001 bicycle/motorcycle row at f1887 remains class ambiguous; hold.",
        20: "The untracked truck row duplicates moving car ID1568 as it shifts right across f319-f321; remove only the duplicate row.",
        21: "The untracked truck row duplicates moving car ID1568 as it shifts right across f319-f321; remove only the duplicate row.",
        22: "The HUST002 edge car/motorcycle pair remains class ambiguous; hold.",
    },
}

ROOT_TEMPORAL_ADJUDICATIONS = {
    (193, 7), (193, 9), (193, 10), (193, 12), (193, 15),
}


def matches_candidate(row, candidate_row):
    return row.get("track_id") is None and all(
        row.get(key) == value for key, value in candidate_row.items()
    )


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V194 output/staging exists; refusing to overwrite")
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 193:
        raise AssertionError("V193 source integrity did not pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 source videos, found {len(files)}")

    batches = {}
    operations = defaultdict(list)
    outcomes = []
    specs = []
    for batch_version in (192, 193):
        batch = GAP / f"untracked_short_cross_class_review_v{batch_version}_batch1"
        path = batch / "review_candidates.json"
        candidates = json.loads(path.read_text(encoding="utf-8"))
        expected_count = 14 if batch_version == 192 else 22
        if len(candidates) != expected_count:
            raise AssertionError(f"Unexpected V{batch_version} candidate count {len(candidates)}")
        batches[batch_version] = (batch, candidates)
        selected = SELECTED[batch_version]
        if set(VOTES[batch_version]) != set(range(1, expected_count + 1)):
            raise AssertionError(f"V{batch_version} reviewer votes do not cover all candidates")
        for index, candidate in enumerate(candidates, 1):
            votes = VOTES[batch_version][index]
            verdict = "DELETE_UNTRACKED" if index in selected else "HOLD"
            reason = REASONS[batch_version][index]
            candidate.update({
                "review_index": index,
                "verdict": verdict,
                "evidence": reason,
                "reviewer_votes": votes,
                "root_temporal_adjudication": (batch_version, index) in ROOT_TEMPORAL_ADJUDICATIONS,
            })
            outcome = {
                "batch_version": batch_version,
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
                "root_temporal_adjudication": (batch_version, index) in ROOT_TEMPORAL_ADJUDICATIONS,
            }
            outcomes.append(outcome)
            if index not in selected:
                continue
            spec = {
                "batch_version": batch_version,
                "review_index": index,
                "video": candidate["video"],
                "frame": int(candidate["frame"]),
                "class": candidate["untracked"]["class"],
                "track_id": None,
                "candidate_row": candidate["untracked"],
                "reason": reason,
                "reviewer_votes": votes,
                "root_temporal_adjudication": (batch_version, index) in ROOT_TEMPORAL_ADJUDICATIONS,
            }
            source_path = SOURCE / f"{spec['video']}.jsonl"
            with source_path.open(encoding="utf-8") as stream:
                for frame, line in enumerate(stream):
                    if frame == spec["frame"]:
                        rows = json.loads(line)["detections"]
                        matches = [row for row in rows if matches_candidate(row, spec["candidate_row"])]
                        if len(matches) != 1:
                            raise AssertionError(f"Expected one exact untracked row, got {len(matches)}: {spec}")
                        break
                else:
                    raise AssertionError(f"Missing source frame: {spec['video']}:{spec['frame']}")
            specs.append(spec)
            operations[(spec["video"], spec["frame"])].append(spec)

    expected_removed = sum(len(value) for value in SELECTED.values())
    if len(specs) != expected_removed or len(operations) != expected_removed:
        raise AssertionError("Expected one exact reviewed row in each selected frame")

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
                remove_indices = []
                for spec in operations.get((video, frame), []):
                    matches = [i for i, row in enumerate(record["detections"])
                               if matches_candidate(row, spec["candidate_row"])]
                    if len(matches) != 1:
                        raise AssertionError(f"Missing/ambiguous exact row: {spec}")
                    remove_indices.append(matches[0])
                if len(remove_indices) != len(set(remove_indices)):
                    raise AssertionError(f"Conflicting deletions at {video}:{frame}")
                if remove_indices:
                    remove_set = set(remove_indices)
                    record["detections"] = [row for i, row in enumerate(record["detections"])
                                            if i not in remove_set]
                    removed += len(remove_indices)
                    changed.add((video, frame))
                output_boxes += len(record["detections"])
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if input_frames != 26667 or removed != expected_removed or output_boxes != input_boxes - expected_removed:
        raise AssertionError("V194 totals differ from the reviewed exact-row manifest")

    checked_frames = checked_boxes = 0
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                expected = copy.deepcopy(json.loads(before_line))
                for spec in operations.get((video, frame), []):
                    matches = [i for i, row in enumerate(expected["detections"])
                               if matches_candidate(row, spec["candidate_row"])]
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
    if checked_frames != 26667 or checked_boxes != output_boxes:
        raise AssertionError("Independent reconstruction count mismatch")

    audit = {
        "status": "passed",
        "version": 194,
        "parent_version": 193,
        "videos": len(files),
        "frames": input_frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_boxes": removed,
        "changed_video_frame_pairs": len(changed),
        "review_batches": ["untracked_short_cross_class_review_v192_batch1", "untracked_short_cross_class_review_v193_batch1"],
        "checks": [
            "only exact untracked cross-class rows marked DELETE_UNTRACKED in the reviewed manifest were removed",
            "all 13 videos and 26,667 canonical frames were retained",
            "all tracked keeper rows and all nonselected detections/metadata are unchanged",
            "independent frame-by-frame reconstruction from V193 passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)

    all_suppressions = []
    for batch_version, (batch, candidates) in batches.items():
        batch_outcomes = [row for row in outcomes if row["batch_version"] == batch_version]
        suppressions = [spec for spec in specs if spec["batch_version"] == batch_version]
        all_suppressions.extend(suppressions)
        (batch / "review_candidates.json").write_text(
            json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (batch / "review_outcomes.json").write_text(json.dumps({
            "source_label_version": 191 if batch_version == 192 else 191,
            "target_label_version": 194,
            "outcomes": batch_outcomes,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        (batch / "review_notes.md").write_text(
            f"# V{batch_version} untracked short cross-class review\n\n"
            f"Reviewed all {len(candidates)} candidates with three independent visual passes. "
            f"Removed {len(suppressions)} exact untracked rows where reviewers agreed or temporal adjudication confirmed a same-object duplicate. "
            "Tracked rows remain, including real vehicles moving behind the VUTM001 support pillars. "
            "Edge-clipped and class-ambiguous cases without sufficient evidence remain HOLD.\n",
            encoding="utf-8",
        )

    decision = {
        "source_version": 193,
        "target_version": 194,
        "review_batches": ["untracked_short_cross_class_review_v192_batch1", "untracked_short_cross_class_review_v193_batch1"],
        "method": "Three independent read-only visual passes on 36 high-IoU untracked-vs-tracked pairs, followed by temporal adjudication of exact overlaps in consecutive source frames. Only the untracked duplicate row was removed; short tracked counterpart IDs were kept.",
        "reviewed_pair_count": 36,
        "reviewed_outcomes": outcomes,
        "reviewed_suppressions": all_suppressions,
        "integrity_audit": audit,
        "held_cases": "Rows with only one delete vote, uncertain edge crops, or unresolved identity/class evidence remain HOLD.",
        "correction_note": "VUTM001 support-region trucks ID52 and ID250 were already restored in V193. This V194 pass also confirms IDs 556, 3260, and 1208 are moving vehicles in their reviewed frame sequences; only their co-located untracked duplicate hypotheses were removed.",
    }
    (GAP / "sparse_cross_class_decision_v194.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": OUTPUT.name, **audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

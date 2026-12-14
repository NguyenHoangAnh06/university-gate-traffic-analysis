"""Apply exact, visually reviewed sparse-track and duplicate-row cleanups.

V188 removes five reviewed untracked cross-class duplicate hypotheses from
V186. V189 removes two fixed-background short tracks reviewed in V187.
Only exact rows listed by the review manifests are eligible for removal.
"""

import copy
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"

PAIR_BATCH = GAP / "untracked_short_cross_class_review_v186_batch1"
SHORT_BATCH = GAP / "short_track_noise_review_v187_batch1"

PAIR_DELETE = {1, 6, 11, 19, 20}
PAIR_VOTES = {
    1: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
    2: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "HOLD"},
    3: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    4: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    5: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    6: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
    7: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    8: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    9: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    10: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    11: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
    12: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
    13: {"cross_class": "HOLD", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "HOLD"},
    14: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    15: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    16: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    17: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    18: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    19: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "HOLD", "repeat_review": "DELETE_UNTRACKED"},
    20: {"cross_class": "DELETE_UNTRACKED", "fixed_background": "DELETE_UNTRACKED", "repeat_review": "DELETE_UNTRACKED"},
}
PAIR_REASONS = {
    1: "Exact duplicate of HUCE003 bicycle ID677. The same tracked object had an identical untracked duplicate removed at f1777 in the prior reviewed batch; retain the tracked hypothesis.",
    6: "Exact same-frame duplicate of NEU002 motorcycle ID70675; all three reviewers confirmed one two-wheeler, so remove only the untracked bicycle hypothesis.",
    11: "The enlarged crop shows the same edge-clipped bus tracked as VUTM002 bus ID81; remove only the overlapping untracked car hypothesis.",
    19: "The crop shows the bus behind the overpass pillar tracked as VUTM001 bus ID21. Both boxes cover the same vehicle; remove only the duplicate truck hypothesis.",
    20: "Exact same-frame duplicate of VUTM002 motorcycle ID60133 at the left edge; all three reviewers confirmed one road user, so remove only the untracked car hypothesis.",
}

SHORT_VOTES = {
    1: {"cross_class": "KEEP", "fixed_background": "HOLD", "repeat_review": "KEEP"},
    2: {"cross_class": "KEEP", "fixed_background": "DELETE", "repeat_review": "KEEP"},
    3: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    4: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    5: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    6: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    7: {"cross_class": "KEEP", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    8: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    9: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    10: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    11: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    12: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    13: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    14: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    15: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    16: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    17: {"cross_class": "HOLD", "fixed_background": "DELETE", "repeat_review": "DELETE"},
    18: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    19: {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_review": "DELETE"},
    20: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
}
SHORT_FINAL = {
    1: "KEEP", 2: "HOLD", 3: "KEEP", 4: "KEEP", 5: "KEEP", 6: "KEEP",
    7: "HOLD", 8: "KEEP", 9: "KEEP", 10: "HOLD", 11: "KEEP", 12: "KEEP",
    13: "KEEP", 14: "KEEP", 15: "HOLD", 16: "KEEP", 17: "DELETE", 18: "HOLD",
    19: "DELETE", 20: "KEEP",
}
SHORT_REASONS = {
    17: "Direct focus-sheet review across f1118-f1120 shows the box fixed on a blue pictorial roadside panel below the crossing sign while traffic moves. Two reviewers independently confirmed a static-object false positive; remove all three exact bicycle rows.",
    19: "All three reviewers confirmed the box is a printed vehicle image on the fixed overpass pillar/awning, not a road vehicle. Remove all four exact truck rows.",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_map(path):
    rows = read_json(path)
    mapped = {int(row["review_index"]): row for row in rows}
    if len(mapped) != 20 or set(mapped) != set(range(1, 21)):
        raise AssertionError(f"Unexpected review candidate indices in {path}")
    return rows, mapped


def row_matches(row, spec):
    return (
        row.get("class") == spec["class"]
        and row.get("track_id") == spec["track_id"]
        and row.get("xyxy") == spec["xyxy"]
        and row.get("conf") == spec["conf"]
    )


def build_pair_specs(source, pair_candidates):
    specs = []
    for index in sorted(PAIR_DELETE):
        candidate = pair_candidates[index]
        weak = candidate["untracked"]
        spec = {
            "video": candidate["video"], "frame": int(candidate["frame"]),
            "class": weak["class"], "track_id": None,
            "xyxy": weak["xyxy"], "conf": weak["conf"],
            "review_index": index, "reason": PAIR_REASONS[index],
        }
        frame_path = source / f"{spec['video']}.jsonl"
        with frame_path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame == spec["frame"]:
                    matches = [row for row in json.loads(line)["detections"] if row_matches(row, spec)]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected one exact untracked row #{index}, got {len(matches)}")
                    break
            else:
                raise AssertionError(f"Missing frame for untracked pair #{index}")
        specs.append(spec)
    return specs


def build_short_specs(source, short_candidates):
    specs = []
    for index in (17, 19):
        candidate = short_candidates[index]
        if len(candidate["detections"]) != candidate["length"]:
            raise AssertionError(f"Short-track manifest length mismatch #{index}")
        for frame, row in zip(candidate["frames"], candidate["detections"]):
            spec = {
                "video": candidate["video"], "frame": int(frame),
                "class": row["class"], "track_id": row["track_id"],
                "xyxy": row["xyxy"], "conf": row["conf"],
                "review_index": index, "reason": SHORT_REASONS[index],
            }
            frame_path = source / f"{spec['video']}.jsonl"
            with frame_path.open(encoding="utf-8") as stream:
                for current, line in enumerate(stream):
                    if current == spec["frame"]:
                        matches = [d for d in json.loads(line)["detections"] if row_matches(d, spec)]
                        if len(matches) != 1:
                            raise AssertionError(f"Expected one exact tracked row #{index}, got {len(matches)}")
                        break
                else:
                    raise AssertionError(f"Missing frame for short-track row #{index}")
            specs.append(spec)
    return specs


def apply_version(source_version, target_version, specs, expected_total, decision):
    source = ROOT / f"botsort_by_class_60_repaired_v{source_version}"
    output = ROOT / f"botsort_by_class_60_repaired_v{target_version}"
    staging = ROOT / f"botsort_by_class_60_repaired_v{target_version}.partial"
    if output.exists() or staging.exists():
        raise FileExistsError(f"Refusing to overwrite {output} or {staging}")
    source_audit = read_json(source / "integrity_audit.json")
    if source_audit.get("status") != "passed" or source_audit.get("version") != source_version:
        raise AssertionError(f"Source V{source_version} integrity check did not pass")
    files = sorted(source.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 files in V{source_version}, got {len(files)}")

    operations = defaultdict(list)
    for spec in specs:
        operations[(spec["video"], spec["frame"])].append(spec)
    if sum(map(len, operations.values())) != expected_total:
        raise AssertionError("Exact reviewed-row count differs from expected")

    input_frames = input_boxes = output_boxes = removed = 0
    changed = set()
    staging.mkdir()
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (staging / path.name).open(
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
                    matches = [i for i, row in enumerate(record["detections"]) if row_matches(row, spec)]
                    if len(matches) != 1:
                        raise AssertionError(f"Missing or ambiguous exact row: {spec}")
                    remove_indices.append(matches[0])
                if len(set(remove_indices)) != len(remove_indices):
                    raise AssertionError(f"Overlapping deletion specs in {video}:{frame}")
                if remove_indices:
                    record["detections"] = [
                        row for i, row in enumerate(record["detections"]) if i not in set(remove_indices)
                    ]
                    removed += len(remove_indices)
                    changed.add((video, frame))
                output_boxes += len(record["detections"])
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if (input_frames, removed, output_boxes, len(changed)) != (
        26667, expected_total, input_boxes - expected_total, expected_total
    ):
        raise AssertionError("Version totals differ from reviewed exact rows")

    # Independently reconstruct each output frame from its parent and the exact manifest.
    checked_frames = checked_boxes = 0
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (staging / path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                expected = copy.deepcopy(json.loads(before_line))
                for spec in operations.get((video, frame), []):
                    matches = [i for i, row in enumerate(expected["detections"]) if row_matches(row, spec)]
                    if len(matches) != 1:
                        raise AssertionError(f"Reconstruction cannot find exact row: {spec}")
                    expected["detections"].pop(matches[0])
                actual = json.loads(after_line)
                if expected != actual:
                    raise AssertionError(f"Unapproved change at {video}:{frame}")
                checked_frames += 1
                checked_boxes += len(actual["detections"])
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed for {video}")
    if (checked_frames, checked_boxes) != (26667, output_boxes):
        raise AssertionError("Independent reconstruction counts differ")

    audit = {
        "status": "passed", "version": target_version, "parent_version": source_version,
        "videos": len(files), "frames": input_frames, "input_boxes": input_boxes,
        "output_boxes": output_boxes, "removed_boxes": removed,
        "changed_video_frame_pairs": len(changed),
        "checks": [
            f"only {expected_total} exact rows named in the reviewed manifests were removed",
            "all 13 videos and 26,667 canonical frames were retained",
            "all remaining rows and frame metadata match the parent version",
            "independent frame-by-frame reconstruction from the parent passed",
        ],
    }
    (staging / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (staging / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    staging.rename(output)
    decision["integrity_audit"] = audit
    decision["expected_removed_rows"] = expected_total
    decision["expected_output_box_count"] = output_boxes
    (GAP / f"sparse_noise_decision_v{target_version}.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": output.name, **audit}, ensure_ascii=False, indent=2))
    return output_boxes


def update_pair_review(pair_rows, pair_candidates):
    outcomes = []
    suppressions = []
    for index, row in sorted(pair_candidates.items()):
        verdict = "DELETE_UNTRACKED" if index in PAIR_DELETE else "HOLD"
        reason = PAIR_REASONS.get(index, "Reviewers did not reach deletion-safe agreement; preserve both hypotheses for now.")
        votes = PAIR_VOTES[index]
        row.update({"verdict": verdict, "evidence": reason, "reviewer_votes": votes})
        outcomes.append({
            "review_index": index, "video": row["video"], "frame": row["frame"],
            "untracked_class": row["untracked"]["class"], "untracked_xyxy": row["untracked"]["xyxy"],
            "untracked_conf": row["untracked"]["conf"], "tracked_class": row["tracked"]["class"],
            "tracked_id": row["tracked"].get("track_id"), "tracked_length": row["tracked_length"],
            "iou": row["iou"], "verdict": verdict, "evidence": reason, "reviewer_votes": votes,
        })
        if index in PAIR_DELETE:
            suppressions.append({
                "video": row["video"], "frame": row["frame"], "class": row["untracked"]["class"],
                "track_id": None, "exact_xyxy": row["untracked"]["xyxy"],
                "exact_conf": row["untracked"]["conf"], "review_index": index, "reason": reason,
            })
    (PAIR_BATCH / "review_candidates.json").write_text(json.dumps(pair_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (PAIR_BATCH / "review_outcomes.json").write_text(
        json.dumps({"source_version": 186, "outcomes": outcomes}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PAIR_BATCH / "review_notes.md").write_text(
        "# V186 untracked cross-class review\n\n"
        "Three reviewers checked 20 high-IoU pairs. Five exact untracked rows were removed after two or more deletion votes and root visual adjudication where needed. The VUTM001 f1176 pair is treated as one real bus (tracked bus ID21) with a duplicate untracked truck hypothesis. Other disagreements and ambiguous pairs are held.\n",
        encoding="utf-8",
    )
    return outcomes, suppressions


def update_short_review(short_rows, short_candidates):
    outcomes = []
    suppressions = []
    for index, row in sorted(short_candidates.items()):
        verdict = SHORT_FINAL[index]
        evidence = SHORT_REASONS.get(index, "Retained after three visual passes; real-looking tracks are kept and unresolved cases remain on HOLD.")
        votes = SHORT_VOTES[index]
        row.update({"verdict": verdict, "evidence": evidence, "reviewer_votes": votes})
        outcomes.append({
            "review_index": index, "video": row["video"], "class": row["class"],
            "track_id": row["track_id"], "frames": row["frames"], "verdict": verdict,
            "evidence": evidence, "reviewer_votes": votes,
        })
        if index in (17, 19):
            for frame, detection in zip(row["frames"], row["detections"]):
                suppressions.append({
                    "video": row["video"], "frame": frame, "class": detection["class"],
                    "track_id": detection["track_id"], "exact_xyxy": detection["xyxy"],
                    "exact_conf": detection["conf"], "review_index": index, "reason": evidence,
                })
    (SHORT_BATCH / "review_candidates.json").write_text(json.dumps(short_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (SHORT_BATCH / "review_outcomes.json").write_text(
        json.dumps({"source_version": 186, "outcomes": outcomes}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (SHORT_BATCH / "review_notes.md").write_text(
        "# V187 short-track review\n\n"
        "Three reviewers inspected 20 new 1-5-box tracks with temporal context. Removed only HUST003 bicycle ID1139 on a fixed roadside panel (three rows) and VUTM001 truck ID250 on a printed vehicle panel under the overpass (four rows). The remaining 18 candidates are kept or held; edge-clipped, occluded and class-uncertain objects were not removed.\n",
        encoding="utf-8",
    )
    return outcomes, suppressions


def main():
    pair_rows, pair_candidates = candidate_map(PAIR_BATCH / "review_candidates.json")
    short_rows, short_candidates = candidate_map(SHORT_BATCH / "review_candidates.json")

    v186 = ROOT / "botsort_by_class_60_repaired_v186"
    pair_specs = build_pair_specs(v186, pair_candidates)
    pair_outcomes, pair_suppressions = update_pair_review(pair_rows, pair_candidates)
    v188_decision = {
        "source_version": 186, "target_version": 188,
        "review_batch": "untracked_short_cross_class_review_v186_batch1",
        "method": "Three independent visual reviews of 20 untracked-vs-tracked high-IoU pairs with short keeper tracks. Removed only exact duplicate hypotheses with at least two reviewer delete votes; root inspected disputed duplicate crops. Other pairs remain held.",
        "reviewed_pair_count": 20, "reviewed_outcomes": pair_outcomes,
        "reviewed_suppressions": pair_suppressions,
    }
    apply_version(186, 188, pair_specs, 5, v188_decision)

    v188 = ROOT / "botsort_by_class_60_repaired_v188"
    short_specs = build_short_specs(v188, short_candidates)
    short_outcomes, short_suppressions = update_short_review(short_rows, short_candidates)
    v189_decision = {
        "source_version": 188, "target_version": 189,
        "review_batch": "short_track_noise_review_v187_batch1",
        "method": "Three independent visual reviews of 20 newly selected 1-5-box tracks with adjacent-frame context. Removed only two clearly fixed-background false tracks after reviewer agreement and root focus-sheet confirmation; other uncertain or real-looking tracks were kept or held.",
        "reviewed_short_tracks_count": 20, "reviewed_outcomes": short_outcomes,
        "reviewed_suppressions": short_suppressions,
    }
    apply_version(188, 189, short_specs, 7, v189_decision)


if __name__ == "__main__":
    main()

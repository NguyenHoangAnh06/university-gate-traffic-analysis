"""Remove three exact, independently confirmed fixed-image tracklets from V189."""

import copy
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v190_batch1"
SOURCE = ROOT / "botsort_by_class_60_repaired_v189"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v191"
STAGING = ROOT / "botsort_by_class_60_repaired_v191.partial"
DELETE_INDICES = {16, 19, 20}
VOTES = {
    1: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "KEEP"},
    2: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    3: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    4: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    5: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    6: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    7: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "HOLD"},
    8: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    9: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    10: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    11: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    12: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    13: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_review": "KEEP"},
    14: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "KEEP"},
    15: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    16: {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_review": "DELETE"},
    17: {"cross_class": "HOLD", "fixed_background": "DELETE", "repeat_review": "HOLD"},
    18: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_review": "HOLD"},
    19: {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_review": "DELETE"},
    20: {"cross_class": "DELETE", "fixed_background": "DELETE", "repeat_review": "DELETE"},
}
REASONS = {
    16: "The single person box covers a printed headshot on a fixed HUCE001 advertising poster, not a live pedestrian. All three reviewers confirmed the false positive.",
    19: "VUTM001 truck ID52 tracks a printed vehicle image fixed to the overpass support at f57-f61. The same poster ROI produced another false truck track (ID250, f938-f941) already removed in V189. All three reviewers confirmed this recurring static-background error.",
    20: "HUST003 bus ID69 tracks a printed bus advertisement on the fixed roadside kiosk/sign at f1707-f1712 while people and traffic move independently. All three reviewers confirmed the false positive.",
}
FINAL_VERDICTS = {
    1: "HOLD", 2: "KEEP", 3: "KEEP", 4: "HOLD", 5: "KEEP", 6: "KEEP",
    7: "HOLD", 8: "KEEP", 9: "KEEP", 10: "HOLD", 11: "HOLD", 12: "HOLD",
    13: "HOLD", 14: "KEEP", 15: "HOLD", 16: "DELETE", 17: "HOLD", 18: "KEEP",
    19: "DELETE", 20: "DELETE",
}


def row_matches(row, spec):
    return (
        row.get("class") == spec["class"]
        and row.get("track_id") == spec["track_id"]
        and row.get("xyxy") == spec["xyxy"]
        and row.get("conf") == spec["conf"]
    )


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V191 output/staging exists; refusing to overwrite")
    source_integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_integrity.get("status") != "passed" or source_integrity.get("version") != 189:
        raise AssertionError("V189 source integrity did not pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 input videos, found {len(files)}")

    candidate_path = BATCH / "review_candidates.json"
    candidates = json.loads(candidate_path.read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(range(1, 21)):
        raise AssertionError("V190 candidate list is incomplete or duplicated")

    specs = []
    outcomes = []
    for index, row in sorted(by_index.items()):
        verdict = FINAL_VERDICTS[index]
        votes = VOTES.get(index, {})
        reason = REASONS.get(index, "No deletion-safe consensus; real-looking candidates are kept and unresolved candidates remain held.")
        row.update({"verdict": verdict, "evidence": reason, "reviewer_votes": votes})
        outcomes.append({
            "review_index": index, "video": row["video"], "class": row["class"],
            "track_id": row["track_id"], "frames": row["frames"], "verdict": verdict,
            "evidence": reason, "reviewer_votes": votes,
        })
        if index not in DELETE_INDICES:
            continue
        for frame, detection in zip(row["frames"], row["detections"]):
            spec = {
                "video": row["video"], "frame": int(frame), "class": detection["class"],
                "track_id": detection["track_id"], "xyxy": detection["xyxy"],
                "conf": detection["conf"], "review_index": index, "reason": REASONS[index],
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
                    raise AssertionError(f"Missing frame for reviewed row: {spec}")
            specs.append(spec)

    if len(specs) != 11:
        raise AssertionError(f"Expected 11 exact rows in three confirmed tracks, got {len(specs)}")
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

    if (input_frames, removed, output_boxes, len(changed)) != (26667, 11, input_boxes - 11, 11):
        raise AssertionError("V191 totals differ from the exact reviewed manifest")

    # Verify every output frame by reconstructing it from V189 and the exact manifest.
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
        "status": "passed", "version": 191, "parent_version": 189, "videos": len(files),
        "frames": input_frames, "input_boxes": input_boxes, "output_boxes": output_boxes,
        "removed_boxes": removed, "changed_video_frame_pairs": len(changed),
        "checks": [
            "only 11 exact rows from three unanimously confirmed fixed-image tracks were removed",
            "all 13 videos and 26,667 canonical frames were retained",
            "all other detections and metadata match V189",
            "independent frame-by-frame reconstruction from V189 passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)

    (BATCH / "review_candidates.json").write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    (BATCH / "review_outcomes.json").write_text(
        json.dumps({"source_version": 189, "outcomes": outcomes}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (BATCH / "review_notes.md").write_text(
        "# V190 short-track review\n\n"
        "Three independent reviewers agreed on three fixed-image false tracks: a poster headshot in HUCE001, a printed truck image on the VUTM001 overpass support, and a printed bus advertisement on a HUST003 roadside kiosk. The VUTM001 panel is a recurring detector failure also found in V187 under a different track ID. The bicycle-like boxes beside the VUTM002 flower bed remain HOLD because the reviewers did not agree.\n",
        encoding="utf-8",
    )
    decision = {
        "source_version": 189, "target_version": 191,
        "review_batch": "short_track_noise_review_v190_batch1",
        "method": "Three independent read-only visual reviews of 20 new 1-5-box tracks with adjacent frames. Removed only the three unanimous fixed-image false tracks; ambiguous or possibly real objects remain kept or held.",
        "reviewed_short_tracks_count": 20, "reviewed_outcomes": outcomes,
        "reviewed_suppressions": specs, "integrity_audit": audit,
        "expected_removed_rows": 11, "expected_output_box_count": output_boxes,
    }
    (GAP / "sparse_noise_decision_v191.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": OUTPUT.name, **audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

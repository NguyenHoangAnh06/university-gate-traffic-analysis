"""Apply two cross-checked VUTM001 identity links and one NEU001 false positive."""

import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v265"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v266"
SPARSE = GAP / "short_track_noise_review_v263_batch4"
PRIMARY_12 = SPARSE / "review_outcomes_agent01_01_20.json"
PRIMARY_24_35 = SPARSE / "review_outcomes_agent01_21_40.json"
CROSS_02 = SPARSE / "crosscheck_vutm001_chain_agent02.json"
CROSS_03 = SPARSE / "crosscheck_vutm001_chain_agent03.json"
CROSS_35 = SPARSE / "crosscheck_batch4_candidate35_agent02.json"
VUTM_VIDEO, PERSON, CANONICAL_ID = "vutm_001", "person", 92682
NEU_VIDEO, MOTORCYCLE, REMOVE_ID = "neu_001", "motorcycle", 49795
EXPECTED_FRAMES, EXPECTED_BOXES = 26667, 2162045
EXPECTED_REMOVE = [
    {"frame": 1157, "class": "motorcycle", "track_id": 49795, "conf": 0.4131, "xyxy": [415.0, 624.0, 446.0, 658.0]},
    {"frame": 1158, "class": "motorcycle", "track_id": 49795, "conf": 0.2583, "xyxy": [412.5, 623.0, 444.5, 657.0]},
    {"frame": 1159, "class": "motorcycle", "track_id": 49795, "conf": 0.1208, "xyxy": [411.0, 623.5, 444.0, 658.5]},
]
CHAIN_FRAMES = {
    92682: [1807], 92712: [1808], 92766: [1809], 92808: [1810], 92874: [1811],
    92928: [1812], 93048: [1814], 93120: [1815], 93144: [1816], 93204: list(range(1817, 1826)),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def row_key(row, video=None, frame=None):
    return (video if video is not None else row.get("video"),
            frame if frame is not None else int(row["frame"]), row.get("class"),
            int(row.get("track_id", -1)), float(row["conf"]), tuple(row["xyxy"]))


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    primary12, primary2435 = read_json(PRIMARY_12), read_json(PRIMARY_24_35)
    cross02, cross03, cross35 = read_json(CROSS_02), read_json(CROSS_03), read_json(CROSS_35)
    if cross02.get("labels_edited") is not False or cross03.get("labels_edited") is not False or cross35.get("labels_edited") is not False:
        raise AssertionError("Independent visual reviews must be read-only")
    if cross02.get("video") != VUTM_VIDEO or cross02.get("verdict") != "SAME_PERSON_LIKELY" or cross02.get("tracked_ids_same_person") != list(CHAIN_FRAMES):
        raise AssertionError("Agent02 did not confirm the exact VUTM001 chain")
    if cross03.get("video") != VUTM_VIDEO or cross03.get("verdict") != "SAME" or cross03.get("tracked_ids_reviewed") != list(CHAIN_FRAMES):
        raise AssertionError("Agent03 did not confirm the exact VUTM001 chain")
    if cross02.get("merge_performed") is not False or cross03.get("labels_edited") is not False:
        raise AssertionError("Cross-check artifacts must not edit labels")
    co_visible_note = cross03.get("co_visible_tracked_ids", {})
    if "none" not in str(co_visible_note).lower():
        raise AssertionError("Agent03 did not establish no co-visible tracked IDs")

    def candidate(batch, index, video, label, tid, decision):
        item = next((c for c in batch.get("candidates", []) if int(c.get("index", -1)) == index), None)
        if item is None or (item.get("video"), item.get("class"), int(item.get("track_id", -1)), item.get("decision")) != (video, label, tid, decision):
            raise AssertionError(f"Primary review mismatch for candidate {index}")
        return item

    candidate(primary12, 12, VUTM_VIDEO, PERSON, 92874, "KEEP")
    candidate(primary2435, 24, VUTM_VIDEO, PERSON, 92928, "KEEP")
    removal = candidate(primary2435, 35, NEU_VIDEO, MOTORCYCLE, REMOVE_ID, "REMOVE")
    if primary2435.get("labels_edited") is not False:
        raise AssertionError("Primary sparse-track review must be read-only")
    if cross35.get("candidate_index") != 35 or (cross35.get("video"), cross35.get("class"), cross35.get("track_id"), cross35.get("verdict")) != (NEU_VIDEO, MOTORCYCLE, REMOVE_ID, "REMOVE_TRACK_ONLY_ROWS"):
        raise AssertionError("Independent reviewer did not confirm candidate #35")

    primary_rows = removal.get("row_fingerprints", [])
    independent_rows = cross35.get("exact_rows_to_remove", [])
    if len(primary_rows) != len(EXPECTED_REMOVE) or len(independent_rows) != len(EXPECTED_REMOVE):
        raise AssertionError("Reviewers must agree on exactly three deletion rows")
    expected_keys = {row_key(row, video=NEU_VIDEO) for row in EXPECTED_REMOVE}
    if {row_key(row) for row in primary_rows} != expected_keys:
        raise AssertionError("Primary removal fingerprints changed")
    if {row_key(row, video=NEU_VIDEO) for row in independent_rows} != expected_keys:
        raise AssertionError("Independent removal fingerprints changed")

    integrity = read_json(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 265:
        raise AssertionError("V265 source integrity must pass")
    if integrity.get("counts", {}).get("frames") != EXPECTED_FRAMES or integrity.get("counts", {}).get("output_boxes") != EXPECTED_BOXES:
        raise AssertionError("Unexpected V265 source counts")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    chain_rows = {tid: [] for tid in CHAIN_FRAMES}
    target_delete_rows = []
    references = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                for row in record.get("detections", []):
                    if path.stem == VUTM_VIDEO and row.get("track_id") in chain_rows:
                        if row.get("class") != PERSON:
                            raise AssertionError(f"Unexpected class in chain at f{frame}")
                        chain_rows[row["track_id"]].append(frame)
                    if path.stem == NEU_VIDEO and row.get("track_id") == REMOVE_ID:
                        target_delete_rows.append({"frame": frame, **row})
                    if row.get("rider_vehicle_track_id") in chain_rows or row.get("bicycle_rider_track_id") in chain_rows:
                        references.append((path.stem, frame))
    for tid, expected_frames in CHAIN_FRAMES.items():
        if chain_rows[tid] != expected_frames:
            raise AssertionError({"id": tid, "actual_frames": chain_rows[tid], "expected_frames": expected_frames})
    all_chain_frames = [frame for frames in chain_rows.values() for frame in frames]
    if len(all_chain_frames) != len(set(all_chain_frames)):
        raise AssertionError("Multiple tracked chain IDs coexist in at least one frame")
    if len(target_delete_rows) != len(EXPECTED_REMOVE):
        raise AssertionError("The target motorcycle ID has unexpected extra or missing rows")
    actual_remove = {row_key(row, video=NEU_VIDEO) for row in target_delete_rows}
    if actual_remove != expected_keys:
        raise AssertionError("Source false-positive fingerprints do not match both reviewers")
    if references:
        raise AssertionError(f"Unexpected relational references to chain IDs: {references[:5]}")

    OUTPUT.mkdir(parents=True)
    total_frames = total_boxes = remapped = suppressed = 0
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame at {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                if path.stem == VUTM_VIDEO:
                    for row in updated.get("detections", []):
                        if row.get("class") == PERSON and row.get("track_id") in CHAIN_FRAMES and row.get("track_id") != CANONICAL_ID:
                            row["track_id"] = CANONICAL_ID
                            remapped += 1
                if path.stem == NEU_VIDEO:
                    for exact in EXPECTED_REMOVE:
                        if frame == exact["frame"]:
                            matches = [row for row in updated.get("detections", [])
                                       if row_key(row, video=NEU_VIDEO, frame=frame) == row_key(exact, video=NEU_VIDEO)]
                            if len(matches) != 1:
                                raise AssertionError(f"Expected exactly one cross-checked row at f{frame}")
                            updated["detections"].remove(matches[0])
                            suppressed += 1
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                total_frames += 1
                total_boxes += len(updated.get("detections", []))
    if (total_frames, total_boxes, remapped, suppressed) != (EXPECTED_FRAMES, EXPECTED_BOXES - 3, 17, 3):
        raise AssertionError({"frames": total_frames, "boxes": total_boxes, "remapped": remapped, "suppressed": suppressed})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                expected = copy.deepcopy(json.loads(old_line))
                if path.stem == VUTM_VIDEO:
                    for row in expected.get("detections", []):
                        if row.get("class") == PERSON and row.get("track_id") in CHAIN_FRAMES and row.get("track_id") != CANONICAL_ID:
                            row["track_id"] = CANONICAL_ID
                if path.stem == NEU_VIDEO and frame in {x["frame"] for x in EXPECTED_REMOVE}:
                    fingerprint = next(x for x in EXPECTED_REMOVE if x["frame"] == frame)
                    expected["detections"] = [row for row in expected.get("detections", [])
                                               if row_key(row, video=NEU_VIDEO, frame=frame) != row_key(fingerprint, video=NEU_VIDEO)]
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected modification at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = GAP / "combined_cleanup_decision_v266.json"
    decision.write_text(json.dumps({
        "target_version": 266, "source_version": 265,
        "identity_merge": {"video": VUTM_VIDEO, "class": PERSON, "canonical_id": CANONICAL_ID,
                           "fragment_ids": [tid for tid in CHAIN_FRAMES if tid != CANONICAL_ID],
                           "remapped_observations": remapped, "suppressed_rows": 0,
                           "untracked_neighboring_detections": "preserved; two riders may be present"},
        "false_positive_removal": {"video": NEU_VIDEO, "class": MOTORCYCLE, "track_id": REMOVE_ID,
                                   "exact_rows_removed": EXPECTED_REMOVE},
        "review_files": [str(x.relative_to(PROJECT)) for x in (PRIMARY_12, PRIMARY_24_35, CROSS_02, CROSS_03, CROSS_35)],
        "integrity": "All 26,667 frames reconstructed exactly; only 17 identity values remapped and 3 exact false-positive rows removed.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 266, "parent_version": 265,
        "counts": {"videos": len(files), "frames": total_frames, "input_boxes": EXPECTED_BOXES,
                   "output_boxes": total_boxes, "identity_rows_remapped": remapped,
                   "false_positive_rows_removed": suppressed},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "frames_changed": 20, "identity_rows_remapped": remapped,
                                       "rows_removed": suppressed},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V265 integrity passed", "primary KEEP and two independent identity reviews agree",
                   "no co-visible IDs; all target ranges and references verified",
                   "two reviewers confirm exact three-row motorcycle false positive",
                   "all frames reconstructed exactly; untracked passenger boxes preserved"],
        "notes": "Conservative pseudo-label repair; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

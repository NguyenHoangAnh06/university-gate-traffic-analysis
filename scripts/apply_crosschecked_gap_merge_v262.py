"""Merge VUTM002 person-ID fragments after confirming all seven duplicate frames."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v261"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v262"
PRIMARY = GAP / "internal_gap_visual_review_v257_round35" / "review_outcomes_agent03_all20.json"
PRIMARY_ADDENDUM = GAP / "internal_gap_visual_review_v257_round35" / "crosscheck_r35_candidate10_agent03_addendum.json"
INDEPENDENT = GAP / "internal_gap_visual_review_v257_round35" / "crosscheck_agent02_candidates07_10.json"
VIDEO, LABEL = "vutm_002", "person"
OLD_ID, CANONICAL_ID = 24552, 12360
EXPECTED_FRAMES, EXPECTED_BOXES = 26667, 2162053
EXPECTED_OLD_COUNT, EXPECTED_CANONICAL_COUNT = 104, 333
CO_VISIBLE = [672, 673, 674, 687, 689, 690, 691]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fp(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def expected_fp(row):
    return (LABEL, int(row["track_id"]), tuple(row["xyxy"]), row["conf"])


def load_and_verify_reviews():
    primary = read_json(PRIMARY)
    addendum = read_json(PRIMARY_ADDENDUM)
    independent = read_json(INDEPENDENT)
    p = next((item for item in primary.get("candidates", []) if int(item.get("index", -1)) == 10), None)
    c = next((item for item in independent.get("candidates", []) if int(item.get("index", -1)) == 10), None)
    if p is None or c is None:
        raise AssertionError("R35 #10 primary and independent outcomes are required")
    for row, who in ((p, "primary"), (c, "independent")):
        if (row.get("video"), row.get("class"), int(row.get("old_id", -1)), int(row.get("alternate_id", -1)), row.get("verdict")) != (
            VIDEO, LABEL, OLD_ID, CANONICAL_ID, "SAME"
        ):
            raise AssertionError(f"{who} reviewer did not confirm the exact SAME pair")
    if primary.get("labels_edited") is not False or independent.get("labels_edited") is not False or addendum.get("labels_edited") is not False:
        raise AssertionError("Review artifacts must be read-only")
    if (addendum.get("video"), addendum.get("class"), int(addendum.get("old_id", -1)), int(addendum.get("alternate_id", -1))) != (
        VIDEO, LABEL, OLD_ID, CANONICAL_ID
    ):
        raise AssertionError("Primary addendum target IDs changed")
    if addendum.get("hold_frames") != [] or addendum.get("confirmed_same_and_redundant_frames") != CO_VISIBLE:
        raise AssertionError("Primary addendum must confirm all seven co-visible rows")
    decisions = {int(item["frame"]): item for item in addendum.get("row_decisions", [])}
    if set(decisions) != set(CO_VISIBLE):
        raise AssertionError("Primary addendum does not cover exactly seven co-visible frames")
    old_by_frame, alternate_by_frame = {}, {}
    for frame in CO_VISIBLE:
        item = decisions[frame]
        if item.get("verdict") != "SAME_REDUNDANT_OLD_ROW" or item.get("source_inspected") is not True:
            raise AssertionError(f"Primary did not inspect and confirm f{frame}")
        old, alternate = item.get("old", {}), item.get("alternate", {})
        if int(old.get("track_id", -1)) != OLD_ID or int(alternate.get("track_id", -1)) != CANONICAL_ID:
            raise AssertionError(f"Unexpected IDs at f{frame}")
        old_by_frame[frame], alternate_by_frame[frame] = old, alternate

    proposed = {int(item["frame"]): item for item in c.get("proposed_row_suppression", [])}
    if set(proposed) != set(CO_VISIBLE):
        raise AssertionError("Independent reviewer did not propose the same seven exact suppressions")
    for frame in CO_VISIBLE:
        cross_row = {**proposed[frame], "track_id": OLD_ID}
        primary_old = old_by_frame[frame]
        if fp(cross_row) != expected_fp(primary_old):
            raise AssertionError(f"Primary/independent old-row fingerprint mismatch at f{frame}")
    return old_by_frame, alternate_by_frame


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    old_by_frame, alternate_by_frame = load_and_verify_reviews()
    integrity = read_json(SOURCE / "integrity_audit.json")
    counts = integrity.get("counts", {})
    if integrity.get("status") != "passed" or integrity.get("version") != 261:
        raise AssertionError("V261 integrity must pass")
    if counts.get("frames") != EXPECTED_FRAMES or counts.get("output_boxes") != EXPECTED_BOXES:
        raise AssertionError("Unexpected V261 counts")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    old_rows, canonical_rows = [], []
    references = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                for row in record.get("detections", []):
                    if path.stem == VIDEO and row.get("track_id") in (OLD_ID, CANONICAL_ID):
                        if row.get("class") != LABEL:
                            raise AssertionError(f"Unexpected class for target ID at f{frame}")
                        (old_rows if row.get("track_id") == OLD_ID else canonical_rows).append((frame, row))
                    if row.get("rider_vehicle_track_id") == OLD_ID or row.get("bicycle_rider_track_id") == OLD_ID:
                        references.append((path.stem, frame))
    old_frames = [frame for frame, _ in old_rows]
    canonical_frames = [frame for frame, _ in canonical_rows]
    if len(old_rows) != EXPECTED_OLD_COUNT or len(canonical_rows) != EXPECTED_CANONICAL_COUNT:
        raise AssertionError({"old_rows": len(old_rows), "canonical_rows": len(canonical_rows)})
    if sorted(set(old_frames) & set(canonical_frames)) != CO_VISIBLE:
        raise AssertionError("The full-lifetime co-visible frame set changed")
    if references:
        raise AssertionError(f"Unexpected references to the old ID: {references[:5]}")
    for frame in CO_VISIBLE:
        old_at_frame = [row for f, row in old_rows if f == frame]
        alt_at_frame = [row for f, row in canonical_rows if f == frame]
        if len(old_at_frame) != 1 or len(alt_at_frame) != 1:
            raise AssertionError(f"Expected one old and one alternate row at f{frame}")
        if fp(old_at_frame[0]) != expected_fp(old_by_frame[frame]):
            raise AssertionError(f"Old source fingerprint changed at f{frame}")
        if fp(alt_at_frame[0]) != expected_fp(alternate_by_frame[frame]):
            raise AssertionError(f"Alternate source fingerprint changed at f{frame}")

    suppression = {frame: expected_fp(row) for frame, row in old_by_frame.items()}
    OUTPUT.mkdir(parents=True)
    total_frames = output_boxes = remapped = suppressed = 0
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame at {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                if path.stem == VIDEO:
                    if frame in suppression:
                        matches = [row for row in updated["detections"] if fp(row) == suppression[frame]]
                        if len(matches) != 1:
                            raise AssertionError(f"Expected exact redundant old row at f{frame}")
                        updated["detections"].remove(matches[0])
                        suppressed += 1
                    for row in updated["detections"]:
                        if row.get("class") == LABEL and row.get("track_id") == OLD_ID:
                            row["track_id"] = CANONICAL_ID
                            remapped += 1
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                total_frames += 1
                output_boxes += len(updated["detections"])
    if (total_frames, output_boxes, remapped, suppressed) != (EXPECTED_FRAMES, EXPECTED_BOXES - 7, EXPECTED_OLD_COUNT - 7, 7):
        raise AssertionError({"frames": total_frames, "boxes": output_boxes, "remapped": remapped, "suppressed": suppressed})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                expected = copy.deepcopy(json.loads(old_line))
                if path.stem == VIDEO:
                    if frame in suppression:
                        target = suppression[frame]
                        expected["detections"] = [row for row in expected["detections"] if fp(row) != target]
                    for row in expected["detections"]:
                        if row.get("class") == LABEL and row.get("track_id") == OLD_ID:
                            row["track_id"] = CANONICAL_ID
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected modification at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = GAP / "gap_bridge_decision_v262.json"
    decision.write_text(json.dumps({
        "target_version": 262, "source_version": 261,
        "video": VIDEO, "class": LABEL, "old_id": OLD_ID, "canonical_id": CANONICAL_ID,
        "source_old_observations": len(old_rows), "remapped_observations": remapped,
        "suppressed_redundant_old_rows": [
            {"frame": frame, "old_row": old_by_frame[frame], "alternate_full_height_row": alternate_by_frame[frame]}
            for frame in CO_VISIBLE
        ],
        "review_files": [str(PRIMARY.relative_to(PROJECT)), str(PRIMARY_ADDENDUM.relative_to(PROJECT)), str(INDEPENDENT.relative_to(PROJECT))],
        "evidence": "Both reviewers confirmed the same person across the full gap. The seven co-visible frames were all checked in source images; the old ID box is a short upper-body portion nested in the alternate full-height box. Suppress only those seven exact old rows, then remap the remaining old-ID observations.",
        "integrity": "Seven exact duplicate rows removed, 97 surviving old-ID observations remapped, all other data reconstructed unchanged.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 262, "parent_version": 261,
        "counts": {"videos": len(files), "frames": total_frames, "input_boxes": EXPECTED_BOXES,
                   "output_boxes": output_boxes, "old_id_observations": len(old_rows),
                   "remapped_observations": remapped, "suppressed_duplicate_rows": suppressed},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "id_rows_remapped": remapped, "duplicate_rows_suppressed": suppressed},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V261 integrity passed", "two independent reviewers agree on SAME and all seven duplicate rows",
                   "full target lifetimes and all co-visible frames verified", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label identity repair; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

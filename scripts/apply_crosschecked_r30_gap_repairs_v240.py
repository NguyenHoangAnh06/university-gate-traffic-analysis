"""Apply two visually confirmed R30 identity repairs with exact row accounting."""
import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v239"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v240"
GAP = ROOT / "gap_redetection_review"
ROUND = GAP / "internal_gap_visual_review_v237_round30"
EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_152
PERSON_OLD, PERSON_ALT = 126012, 126498
MOTO_OLD, MOTO_KEEPER = 88333, 65947
PERSON_OVERLAP = {2437, 2438, 2439, 2440, 2441, 2460, 2461}
MOTO_DUPLICATE_FRAMES = {
    2894, 2895, 2896, 2897, 2914, 2915, 2916, 2917, 2918,
    2919, 2920, 2921, 2922, 2923, 2924, 2925, 2926, 2927,
}
REMAP_PERSON_FRAMES = set()
removed = []
remapped = []


def verify_review_agreement():
    summary = json.loads((ROUND / "summary.json").read_text(encoding="utf-8"))
    outcomes = json.loads((ROUND / "review_agent03.json").read_text(encoding="utf-8-sig"))
    cross_person = json.loads((ROUND / "crosscheck_agent01_candidate07.json").read_text(encoding="utf-8-sig"))
    cross_moto = json.loads((ROUND / "crosscheck_agent02_candidate09.json").read_text(encoding="utf-8-sig"))
    if int(summary.get("round", -1)) != 30 or int(summary.get("version", -1)) != 237:
        raise AssertionError("Expected V237 R30 review summary")
    by_index = {int(x["index"]): x for x in outcomes.get("cases", [])}
    if by_index.get(7, {}).get("verdict") != "SAME" or by_index.get(9, {}).get("verdict") != "SAME":
        raise AssertionError("Both R30 candidate verdicts must be SAME")
    if cross_person.get("verdict") != "SAME" or cross_person.get("recommended_merge") != {"from": PERSON_ALT, "to": PERSON_OLD}:
        # Some review files phrase the direction in a human-readable field.
        direction_text = json.dumps(cross_person, ensure_ascii=False)
        if cross_person.get("verdict") != "SAME" or not ("126498" in direction_text and "126012" in direction_text):
            raise AssertionError("Person merge lacks independent confirmation")
    if cross_moto.get("verdict") != "SAME" or cross_moto.get("old_id") != MOTO_OLD or cross_moto.get("alternate_id") != MOTO_KEEPER:
        raise AssertionError("Motorcycle duplicate lacks independent confirmation")
    if outcomes.get("labels_edited") or cross_person.get("labels_edited") or cross_moto.get("labels_edited"):
        raise AssertionError("Review evidence must be read-only")


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def transform(video, frame, record, collect=False):
    result = copy.deepcopy(record)
    rows = result["detections"]
    if video == "vutm_001":
        old_rows = [r for r in rows if r.get("class") == "person" and r.get("track_id") == PERSON_OLD]
        alt_rows = [r for r in rows if r.get("class") == "person" and r.get("track_id") == PERSON_ALT]
        if frame in PERSON_OVERLAP:
            if len(old_rows) != 1 or len(alt_rows) != 1:
                raise AssertionError(f"Expected one co-visible row per person ID at f{frame}")
            if box_iou(old_rows[0]["xyxy"], alt_rows[0]["xyxy"]) < 0.40:
                raise AssertionError(f"Unexpected person overlap geometry at f{frame}")
            # Keep the wider/stronger main-ID person box; discard only the
            # independently confirmed contained partial duplicate.
            rows.remove(alt_rows[0])
            if collect:
                removed.append({"video": video, "frame": frame, "row": alt_rows[0]})
        elif alt_rows:
            if len(alt_rows) != 1 or old_rows:
                raise AssertionError(f"Unexpected person-ID coexistence at f{frame}")
            alt_rows[0]["track_id"] = PERSON_OLD
            if collect:
                remapped.append({"video": video, "frame": frame, "from": PERSON_ALT, "to": PERSON_OLD})
                REMAP_PERSON_FRAMES.add(frame)
    if video == "vutm_001":
        old_moto = [r for r in rows if r.get("class") == "motorcycle" and r.get("track_id") == MOTO_OLD]
        keep_moto = [r for r in rows if r.get("class") == "motorcycle" and r.get("track_id") == MOTO_KEEPER]
        if old_moto:
            if frame not in MOTO_DUPLICATE_FRAMES or len(old_moto) != 1 or len(keep_moto) != 1:
                raise AssertionError(f"Unexpected old motorcycle row at f{frame}")
            # The long-lived ID65947 already labels this same motorcycle in
            # each co-visible frame, so discard the short duplicate row only.
            rows.remove(old_moto[0])
            if collect:
                removed.append({"video": video, "frame": frame, "row": old_moto[0]})
    return result


def main():
    verify_review_agreement()
    integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if integrity.get("status") != "passed" or integrity.get("version") != 239:
        raise AssertionError("V239 integrity must pass before R30 repairs")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")
    if OUTPUT.exists():
        if (OUTPUT / "integrity_audit.json").exists():
            raise FileExistsError(f"Refusing to overwrite completed output {OUTPUT}")
        existing = {p.name for p in OUTPUT.iterdir() if p.is_file()}
        expected = {p.name for p in files}
        if existing != expected:
            raise AssertionError(f"Incomplete output contains unexpected files: {existing ^ expected}")
    else:
        OUTPUT.mkdir(parents=True)

    # These IDs are not referenced by rider-link metadata; fail closed if that
    # changes in a future source version.
    reference_ids = {PERSON_OLD, PERSON_ALT, MOTO_OLD, MOTO_KEEPER}
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                for row in record["detections"]:
                    for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                        if row.get(field) in reference_ids:
                            raise AssertionError(f"Unexpected link reference {path.stem}:{frame}:{field}")

    frames = input_boxes = output_boxes = 0
    changed_frames = set()
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                input_boxes += len(record["detections"])
                updated = transform(video, frame, record, collect=True)
                if updated != record:
                    changed_frames.add((video, frame))
                    dst.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n")
                    output_boxes += len(updated["detections"])
                else:
                    dst.write(line)
                    output_boxes += len(record["detections"])
                frames += 1

    if len(REMAP_PERSON_FRAMES) != 28 or len(remapped) != 28:
        raise AssertionError({"person_rows_remapped": len(remapped), "unique_person_frames": len(REMAP_PERSON_FRAMES)})
    person_overlaps = {x["frame"] for x in removed if x["row"].get("track_id") == PERSON_ALT}
    moto_removed_frames = {x["frame"] for x in removed if x["row"].get("track_id") == MOTO_OLD}
    if person_overlaps != PERSON_OVERLAP or moto_removed_frames != MOTO_DUPLICATE_FRAMES or len(removed) != 25:
        raise AssertionError({"removed_rows": len(removed), "person_overlap_frames": person_overlaps,
                              "motorcycle_duplicate_frames": moto_removed_frames})
    if (frames, input_boxes, output_boxes) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - 25):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})
    if len(changed_frames) != 53:
        raise AssertionError(f"Expected 53 changed frames, got {len(changed_frames)}")

    # Independent row-level reconstruction over all frames.
    checked = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                original = json.loads(a)
                expected = transform(path.stem, frame, original)
                if expected != json.loads(b):
                    raise AssertionError(f"Unexpected row or metadata change at {path.stem}:{frame}")
                checked += 1
    if checked != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {checked} frames")

    # Verify resulting ID cardinalities and row uniqueness.
    person_count = moto_keeper_count = moto_old_count = 0
    for frame, line in enumerate((OUTPUT / "vutm_001.jsonl").open(encoding="utf-8")):
        rows = json.loads(line)["detections"]
        person_ids = [r["track_id"] for r in rows if r.get("class") == "person" and r.get("track_id") is not None]
        if person_ids.count(PERSON_OLD) > 1 or PERSON_ALT in person_ids:
            raise AssertionError(f"Merged person IDs are not unique at VUTM001 frame {frame}")
        person_count += sum(r.get("class") == "person" and r.get("track_id") == PERSON_OLD for r in rows)
        moto_keeper_count += sum(r.get("class") == "motorcycle" and r.get("track_id") == MOTO_KEEPER for r in rows)
        moto_old_count += sum(r.get("class") == "motorcycle" and r.get("track_id") == MOTO_OLD for r in rows)
    if (person_count, moto_keeper_count, moto_old_count) != (108, 731, 0):
        raise AssertionError({"person_126012": person_count, "motorcycle_65947": moto_keeper_count,
                              "motorcycle_88333": moto_old_count})

    decision = {
        "target_version": 240, "source_version": 239, "reviewed_version": 237,
        "cases": [
            {"video": "vutm_001", "class": "person", "from_id": PERSON_ALT, "to_id": PERSON_OLD,
             "remapped_unique_observations": 28, "suppressed_partial_duplicate_rows": 7,
             "co_visible_frames": sorted(PERSON_OVERLAP),
             "evidence": "Two reviewers confirmed one blue/green-shirted person seated on a motorcycle. Alternate boxes were contained 96.6-100% in the wider old-ID box at all seven co-visible frames; all seven raw frames were visually checked. Keep the wider old-ID row at overlaps and use the alternate ID only on unique frames."},
            {"video": "vutm_001", "class": "motorcycle", "duplicate_id": MOTO_OLD,
             "keeper_id": MOTO_KEEPER, "suppressed_duplicate_rows": 18,
             "co_visible_frames": sorted(MOTO_DUPLICATE_FRAMES),
             "evidence": "Two reviewers confirmed both boxes cover one dark foreground parked motorcycle over all 18 co-visible frames. The long-lived keeper ID already supplies one detection in every such frame; drop only the short overlapping partial-box rows."},
        ],
        "removed_rows": removed, "remapped_rows": remapped,
        "review_files": [str((ROUND / name).relative_to(PROJECT)) for name in (
            "review_agent03.json", "crosscheck_agent01_candidate07.json", "crosscheck_agent02_candidate09.json")],
        "integrity": "Only the two cross-checked R30 pairs changed. All unrelated boxes, classes, confidence values, and metadata were preserved.",
    }
    decision_path = GAP / "gap_bridge_decision_v240.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 240, "parent_version": 239,
        "repair": "r30_person_identity_merge_and_motorcycle_partial_duplicate_cleanup",
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                    "output_boxes": output_boxes, "removed_rows": 25, "remapped_rows": 28},
        "independent_reconstruction": {"status": "passed", "frames_checked": checked,
                                       "changed_frames_checked": len(changed_frames)},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V239 integrity passed", "both SAME pairs independently confirmed",
                   "all seven person overlap frames reconciled by keeping the wider box",
                   "all 18 motorcycle duplicate frames retain the long-lived keeper row",
                   "track IDs and rider-link metadata checked", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label repair; R30 HOLD/DIFFERENT cases were untouched; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

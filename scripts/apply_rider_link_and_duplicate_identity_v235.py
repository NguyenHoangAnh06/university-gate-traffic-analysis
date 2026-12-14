"""Repair a stale rider-to-motorcycle link and one fully cross-checked split rider ID."""

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v234"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v235"
GAP = ROOT / "gap_redetection_review"
RIDER_AUDIT = GAP / "rider_role_audit_v232" / "rider_role_audit_v232.json"
R28_CROSSCHECK = GAP / "internal_gap_visual_review_v232_round28" / "crosscheck_r28_candidate10_agent01.json"

EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_173
STALE_VIDEO = "neu_002"
STALE_PERSON_ID = 69546
STALE_OLD_VEHICLE_ID = 48931
STALE_NEW_VEHICLE_ID = 47821
STALE_FRAMES = set(range(1277, 1290))

RIDER_VIDEO = "vutm_002"
RIDER_OLD_ID = 90828
RIDER_KEEPER_ID = 77160
RIDER_VEHICLE_ID = 55
OVERLAP_FRAMES = {2325, 2326, 2327, 2329, 2331, 2332, 2333, 2335}


def main():
    if OUTPUT.exists():
        if (OUTPUT / "integrity_audit.json").exists():
            raise FileExistsError(f"Refusing to overwrite completed output {OUTPUT}")
        expected_names = {p.name for p in SOURCE.glob("*.jsonl")}
        existing_names = {p.name for p in OUTPUT.iterdir()}
        if existing_names != expected_names or any(not p.is_file() for p in OUTPUT.iterdir()):
            raise FileExistsError(f"Refusing to reuse unexpected incomplete output contents: {existing_names}")
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 234:
        raise AssertionError("V234 integrity must pass before applying metadata/ID repairs")
    role_audit = json.loads(RIDER_AUDIT.read_text(encoding="utf-8"))
    if role_audit.get("source") != "botsort_by_class_60_repaired_v232":
        raise AssertionError("Unexpected rider-role audit source")
    crosscheck = json.loads(R28_CROSSCHECK.read_text(encoding="utf-8"))
    if (crosscheck.get("video"), crosscheck.get("old_id"), crosscheck.get("alternate_id"), crosscheck.get("verdict")) != (
        RIDER_VIDEO, RIDER_OLD_ID, RIDER_KEEPER_ID, "SAME_DUPLICATE_TRACKS"
    ):
        raise AssertionError("R28 independent cross-check no longer matches the planned merge")
    cross_frames = {int(x["frame"]): x for x in crosscheck.get("all_co_visible_frames", [])}
    if set(cross_frames) != OVERLAP_FRAMES:
        raise AssertionError("The exact simultaneous duplicate frame set changed")

    videos = sorted(SOURCE.glob("*.jsonl"))
    if len(videos) != 13:
        raise AssertionError(f"Expected 13 video files, found {len(videos)}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    input_boxes = output_boxes = frames = 0
    identity_remaps = 0
    duplicate_rows_removed = []
    rider_metadata_updated = 0
    stale_links_updated = []
    changed_frames = set()

    for source_path in videos:
        video = source_path.stem
        out_path = OUTPUT / source_path.name
        with source_path.open(encoding="utf-8") as src, out_path.open("w", encoding="utf-8", newline="\n") as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame {video}:{frame_index}")
                rows = record["detections"]
                input_boxes += len(rows)
                new_rows = []
                changed = False

                if video == RIDER_VIDEO:
                    for row in rows:
                        track_id = row.get("track_id")
                        if track_id in (RIDER_OLD_ID, RIDER_KEEPER_ID):
                            if row.get("class") != "person":
                                raise AssertionError(f"Unexpected class for rider ID {track_id} at {frame_index}")
                            same_frame_vehicle = [
                                d for d in rows
                                if d.get("class") == "motorcycle" and d.get("track_id") == RIDER_VEHICLE_ID
                            ]
                            if len(same_frame_vehicle) != 1:
                                raise AssertionError(f"Rider ID {track_id} lacks unique same-frame motorcycle 55 at {frame_index}")
                            if track_id == RIDER_OLD_ID and frame_index in OVERLAP_FRAMES:
                                expected_old = cross_frames[frame_index]["old_90828"]
                                expected_fields = {k: v for k, v in expected_old.items() if k != "frame"}
                                if expected_old.get("frame") != frame_index or any(
                                    row.get(key) != value for key, value in expected_fields.items()
                                ):
                                    raise AssertionError(f"Exact duplicate fingerprint mismatch at {video}:{frame_index}")
                                duplicate_rows_removed.append({"frame": frame_index, "row": row})
                                changed = True
                                continue
                            if track_id == RIDER_OLD_ID:
                                row = dict(row)
                                row["track_id"] = RIDER_KEEPER_ID
                                identity_remaps += 1
                            else:
                                row = dict(row)
                            row["role_review"] = "rider_candidate"
                            row["rider_vehicle_track_id"] = RIDER_VEHICLE_ID
                            row["pedestrian_count_eligible"] = False
                            rider_metadata_updated += 1
                            changed = True

                        new_rows.append(row)
                else:
                    new_rows = rows

                if video == STALE_VIDEO and frame_index in STALE_FRAMES:
                    person_rows = [
                        d for d in new_rows
                        if d.get("class") == "person" and d.get("track_id") == STALE_PERSON_ID
                    ]
                    if len(person_rows) != 1:
                        raise AssertionError(f"Expected one NEU002 rider ID {STALE_PERSON_ID} at f{frame_index}")
                    person = person_rows[0]
                    if person.get("role_review") != "rider_candidate" or person.get("pedestrian_count_eligible") is not False:
                        raise AssertionError(f"Unexpected rider role metadata at {video}:{frame_index}")
                    if person.get("rider_vehicle_track_id") != STALE_OLD_VEHICLE_ID:
                        raise AssertionError(f"Expected stale link {STALE_OLD_VEHICLE_ID} at {video}:{frame_index}")
                    new_vehicle = [
                        d for d in new_rows
                        if d.get("class") == "motorcycle" and d.get("track_id") == STALE_NEW_VEHICLE_ID
                    ]
                    stale_vehicle = [
                        d for d in new_rows
                        if d.get("class") == "motorcycle" and d.get("track_id") == STALE_OLD_VEHICLE_ID
                    ]
                    if len(new_vehicle) != 1 or stale_vehicle:
                        raise AssertionError(f"Ambiguous same-frame replacement vehicle at {video}:{frame_index}")
                    person["rider_vehicle_track_id"] = STALE_NEW_VEHICLE_ID
                    stale_links_updated.append({
                        "frame": frame_index,
                        "person_id": STALE_PERSON_ID,
                        "old_vehicle_id": STALE_OLD_VEHICLE_ID,
                        "new_vehicle_id": STALE_NEW_VEHICLE_ID,
                        "person_box": person["xyxy"],
                        "motorcycle_box": new_vehicle[0]["xyxy"],
                    })
                    changed = True

                output_boxes += len(new_rows)
                if changed:
                    record["detections"] = new_rows
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    changed_frames.add((video, frame_index))
                else:
                    dst.write(line)
                frames += 1

    if (frames, input_boxes, output_boxes) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - len(OVERLAP_FRAMES)):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})
    if identity_remaps != 157 - len(OVERLAP_FRAMES):
        raise AssertionError(f"Expected 149 unique ID remaps, got {identity_remaps}")
    if rider_metadata_updated != 279 + (157 - len(OVERLAP_FRAMES)):
        raise AssertionError(f"Unexpected number of explicit rider rows: {rider_metadata_updated}")
    if {x["frame"] for x in stale_links_updated} != STALE_FRAMES:
        raise AssertionError("Stale rider link correction did not cover exactly f1277-f1289")
    if len(duplicate_rows_removed) != len(OVERLAP_FRAMES):
        raise AssertionError("Expected one suppressed partial duplicate per overlap frame")

    checked_frames = 0
    changed_frame_count = 0
    for before_path in videos:
        video = before_path.stem
        with before_path.open("rb") as before_stream, (OUTPUT / before_path.name).open("rb") as after_stream:
            for frame_index, (before_line, after_line) in enumerate(zip(before_stream, after_stream)):
                if before_line != after_line:
                    changed_frame_count += 1
                    if (video, frame_index) not in changed_frames:
                        raise AssertionError(f"Undeclared changed frame {video}:{frame_index}")
                    before, after = json.loads(before_line), json.loads(after_line)
                    before_rows = before["detections"]
                    expected_rows = []
                    for row in before_rows:
                        row = dict(row)
                        if video == RIDER_VIDEO and row.get("class") == "person" and row.get("track_id") in (RIDER_OLD_ID, RIDER_KEEPER_ID):
                            if row.get("track_id") == RIDER_OLD_ID and frame_index in OVERLAP_FRAMES:
                                continue
                            if row.get("track_id") == RIDER_OLD_ID:
                                row["track_id"] = RIDER_KEEPER_ID
                            row["role_review"] = "rider_candidate"
                            row["rider_vehicle_track_id"] = RIDER_VEHICLE_ID
                            row["pedestrian_count_eligible"] = False
                        if video == STALE_VIDEO and frame_index in STALE_FRAMES and row.get("class") == "person" and row.get("track_id") == STALE_PERSON_ID:
                            row["rider_vehicle_track_id"] = STALE_NEW_VEHICLE_ID
                        expected_rows.append(row)
                    if expected_rows != after["detections"]:
                        raise AssertionError(f"Independent row reconstruction mismatch at {video}:{frame_index}")
                checked_frames += 1
    if checked_frames != EXPECTED_FRAMES or changed_frame_count != len(changed_frames):
        raise AssertionError({"checked_frames": checked_frames, "changed_frames": changed_frame_count, "declared": len(changed_frames)})

    audit = {
        "status": "passed",
        "version": 235,
        "parent_version": 234,
        "repairs": [
            "merge_the_same_rider_person_identity_after_exact_duplicate_suppression",
            "add_explicit_rider_role_and_vehicle_link_to_visually_confirmed_rider_track",
            "correct_stale_neu002_rider_vehicle_links",
        ],
        "counts": {
            "videos": len(videos), "frames": frames, "input_boxes": input_boxes,
            "output_boxes": output_boxes, "duplicate_rows_removed": len(duplicate_rows_removed),
            "identity_rows_remapped": identity_remaps,
            "explicit_rider_rows_updated": rider_metadata_updated,
            "stale_vehicle_links_corrected": len(stale_links_updated),
            "changed_frames": changed_frame_count,
        },
        "identity_merge": {
            "video": RIDER_VIDEO, "class": "person", "from_id": RIDER_OLD_ID,
            "to_id": RIDER_KEEPER_ID, "vehicle_id": RIDER_VEHICLE_ID,
            "frames": [2039, 2510], "unique_rows_remapped": identity_remaps,
            "duplicate_partial_rows_suppressed": duplicate_rows_removed,
            "visual_basis": "Two independent reviewers confirmed eight co-visible rows are nested boxes on the same green-clothed rider. The rider pair matches motorcycle ID55 on every one of the 436 input person observations; nearby person ID40656 remains distinct.",
        },
        "stale_link_correction": {
            "video": STALE_VIDEO, "person_id": STALE_PERSON_ID,
            "from_vehicle_id": STALE_OLD_VEHICLE_ID, "to_vehicle_id": STALE_NEW_VEHICLE_ID,
            "frames": sorted(STALE_FRAMES), "observations": stale_links_updated,
            "visual_basis": "Source crop f1274-f1291 shows the same teal-clothed rider on the same scooter as it moves. From f1277-f1289, ID48931 is absent and ID47821 is the only matching same-frame motorcycle; the existing row already excludes this rider from pedestrian counts.",
        },
        "independent_reconstruction": {
            "status": "passed", "frames_checked": checked_frames,
            "changed_frames_checked": changed_frame_count,
        },
        "decision_sources": [str(R28_CROSSCHECK.relative_to(PROJECT)), str(RIDER_AUDIT.relative_to(PROJECT))],
        "checks": [
            "V234 integrity passed before changes",
            "identity merge preserves all unique boxes and suppresses only the eight exact co-visible partial duplicates",
            "each of the 428 resulting VUTM002 rider rows is linked to same-frame motorcycle ID55",
            "all 13 stale NEU002 links are changed only after verifying ID47821 is present and ID48931 absent in that frame",
            "all 26,667 frames reconstructed; all rows outside declared edits remain byte-identical",
        ],
        "notes": "Reviewed pseudo-labels, not ground truth. Metadata-only rider tagging follows the project rule that a mounted rider is not counted as a pedestrian.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Consolidate two cross-checked R32 identities with conservative duplicate handling."""
import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v247"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v248"

NEU_VIDEO, NEU_KEEP, NEU_ALT = "neu_001", 59689, 60499
NEU_OVERLAP = {1379, 1381, 1383}
NEU_SUPPRESS_WITHOUT_EXPANSION = {1381, 1383}
NEU_UNION_FRAME = 1379
VUTM_VIDEO, VUTM_KEEP, VUTM_ALT = "vutm_001", 67122, 63840
EXPECTED_FRAMES, EXPECTED_INPUT_BOXES = 26667, 2162090


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def contained_box(inner, outer):
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return ix * iy / max(area, 1e-9)


def verify_reviews():
    base = GAP / "internal_gap_visual_review_v245_round32"
    primary01 = read(base / "review_agent01.json")
    primary03 = read(base / "review_agent03.json")
    cross01 = read(base / "crosscheck_agent01_candidates_12_13.json")
    cross02 = read(base / "crosscheck_agent02_pairs05_07.json")
    if primary01.get("labels_edited") is not False or primary03.get("read_only") is not True:
        raise AssertionError("Primary reviews must be read-only")
    if cross01.get("labels_edited") is not False or cross02.get("labels_edited") is not False or cross02.get("read_only") is not True:
        raise AssertionError("Independent reviews must be read-only")
    p01 = {int(x["index"]): x for x in primary01["candidates"]}
    p03 = {int(x["index"]): x for x in primary03["candidates"]}
    c01 = {int(x["index"]): x for x in cross01["candidates"]}
    c02 = {int(x["index"]): x for x in cross02["crosschecks"]}
    if (p01[7].get("verdict") != "SAME" or c02[7].get("verdict") != "SAME"
            or p03[12].get("verdict") != "SAME" or c01[12].get("verdict") != "SAME"):
        raise AssertionError("Both target pairs require primary and independent SAME agreement")
    # Explicitly preserve the contested pairs; independent review found their overlaps ambiguous.
    if c02[5].get("verdict") != "HOLD" or c01[13].get("verdict") != "HOLD":
        raise AssertionError("R32 #5 and #13 must remain HOLD")


def transform(video, frame, record, removed=None, remapped=None, geometry_edits=None):
    result = copy.deepcopy(record)
    rows = result["detections"]
    if video == NEU_VIDEO:
        old = [r for r in rows if r.get("class") == "motorcycle" and r.get("track_id") == NEU_KEEP]
        alt = [r for r in rows if r.get("class") == "motorcycle" and r.get("track_id") == NEU_ALT]
        if frame in NEU_OVERLAP:
            if len(old) != 1 or len(alt) != 1:
                raise AssertionError(f"Expected one old/alternate motorcycle box at NEU001 f{frame}")
            old_box, alt_box = old[0]["xyxy"], alt[0]["xyxy"]
            if iou(old_box, alt_box) < 0.15:
                raise AssertionError(f"Unexpected duplicate overlap at NEU001 f{frame}")
            if frame == NEU_UNION_FRAME:
                union = [min(old_box[0], alt_box[0]), min(old_box[1], alt_box[1]),
                         max(old_box[2], alt_box[2]), max(old_box[3], alt_box[3])]
                old[0]["xyxy"] = union
                if geometry_edits is not None:
                    geometry_edits.append({"video": video, "frame": frame, "track_id": NEU_KEEP,
                                           "previous_xyxy": old_box, "union_xyxy": union,
                                           "reason": "retain the alternate box's 4px lower motorcycle extent before deduplicating"})
            elif contained_box(alt_box, old_box) < 0.999:
                raise AssertionError(f"Alternate box is not fully contained by keeper at NEU001 f{frame}")
            rows.remove(alt[0])
            if removed is not None:
                removed.append({"video": video, "frame": frame, "row": alt[0]})
        elif alt:
            if len(alt) != 1 or old:
                raise AssertionError(f"Unexpected same-frame NEU001 ID conflict at f{frame}")
            alt[0]["track_id"] = NEU_KEEP
            if remapped is not None:
                remapped.append({"video": video, "frame": frame, "from_track_id": NEU_ALT, "to_track_id": NEU_KEEP})
    elif video == VUTM_VIDEO:
        old = [r for r in rows if r.get("class") == "person" and r.get("track_id") == VUTM_KEEP]
        alt = [r for r in rows if r.get("class") == "person" and r.get("track_id") == VUTM_ALT]
        if alt:
            if len(alt) != 1 or old:
                raise AssertionError(f"Unexpected same-frame VUTM001 person ID conflict at f{frame}")
            alt[0]["track_id"] = VUTM_KEEP
            if remapped is not None:
                remapped.append({"video": video, "frame": frame, "from_track_id": VUTM_ALT, "to_track_id": VUTM_KEEP})
    return result


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 247:
        raise AssertionError("V247 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    counts = {(NEU_VIDEO, NEU_KEEP): 0, (NEU_VIDEO, NEU_ALT): 0,
              (VUTM_VIDEO, VUTM_KEEP): 0, (VUTM_VIDEO, VUTM_ALT): 0}
    frames_by_id = {key: set() for key in counts}
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                rows = json.loads(line)["detections"]
                for row in rows:
                    key = (path.stem, row.get("track_id"))
                    if key in counts:
                        if (path.stem == NEU_VIDEO and row.get("class") != "motorcycle") or (path.stem == VUTM_VIDEO and row.get("class") != "person"):
                            raise AssertionError(f"Unexpected class on target ID at {path.stem}:{frame}")
                        counts[key] += 1
                        frames_by_id[key].add(frame)
                    if path.stem == NEU_VIDEO and row.get("rider_vehicle_track_id") in {NEU_KEEP, NEU_ALT}:
                        raise AssertionError(f"Unexpected motorcycle link to NEU001 target at f{frame}")
                    if path.stem == VUTM_VIDEO and row.get("rider_vehicle_track_id") in {VUTM_KEEP, VUTM_ALT}:
                        raise AssertionError(f"Unexpected rider link to VUTM001 person target at f{frame}")
                    if path.stem == VUTM_VIDEO and row.get("bicycle_rider_track_id") in {VUTM_KEEP, VUTM_ALT}:
                        raise AssertionError(f"Unexpected bicycle-rider link to VUTM001 person target at f{frame}")
    expected_counts = {(NEU_VIDEO, NEU_KEEP): 19, (NEU_VIDEO, NEU_ALT): 22,
                       (VUTM_VIDEO, VUTM_KEEP): 55, (VUTM_VIDEO, VUTM_ALT): 74}
    expected_overlap = {1379, 1381, 1383}
    if counts != expected_counts:
        raise AssertionError({"counts": counts})
    if frames_by_id[(NEU_VIDEO, NEU_KEEP)] & frames_by_id[(NEU_VIDEO, NEU_ALT)] != expected_overlap:
        raise AssertionError("Unexpected NEU001 co-visible frame set")
    if frames_by_id[(VUTM_VIDEO, VUTM_KEEP)] & frames_by_id[(VUTM_VIDEO, VUTM_ALT)]:
        raise AssertionError("VUTM001 SAME pair unexpectedly co-visible")

    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = 0
    removed, remapped, geometry_edits, changed_frames = [], [], [], set()
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {path.stem}:{frame}")
                input_boxes += len(record["detections"])
                updated = transform(path.stem, frame, record, removed, remapped, geometry_edits)
                if updated != record:
                    changed_frames.add((path.stem, frame))
                    output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    output.write(line)
                output_boxes += len(updated["detections"])
                frames += 1
    if (frames, input_boxes, output_boxes) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - 3):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})
    if len(remapped) != 93 or sum(x["video"] == NEU_VIDEO for x in remapped) != 19 or sum(x["video"] == VUTM_VIDEO for x in remapped) != 74:
        raise AssertionError({"remapped": len(remapped)})
    if len(removed) != 3 or len(geometry_edits) != 1:
        raise AssertionError({"removed": len(removed), "geometry_edits": geometry_edits})

    checked = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                old = json.loads(a)
                expected = transform(path.stem, frame, old)
                if expected != json.loads(b):
                    raise AssertionError(f"Unexpected edit at {path.stem}:{frame}")
                checked += 1
    if checked != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {checked} frames")
    final_counts = {(NEU_VIDEO, NEU_KEEP): 0, (NEU_VIDEO, NEU_ALT): 0,
                    (VUTM_VIDEO, VUTM_KEEP): 0, (VUTM_VIDEO, VUTM_ALT): 0}
    for path in files:
        if path.stem not in {NEU_VIDEO, VUTM_VIDEO}:
            continue
        for line in (OUTPUT / path.name).open(encoding="utf-8"):
            for row in json.loads(line)["detections"]:
                key = (path.stem, row.get("track_id"))
                if key in final_counts:
                    final_counts[key] += 1
    if final_counts != {(NEU_VIDEO, NEU_KEEP): 38, (NEU_VIDEO, NEU_ALT): 0,
                        (VUTM_VIDEO, VUTM_KEEP): 129, (VUTM_VIDEO, VUTM_ALT): 0}:
        raise AssertionError(final_counts)

    decisions = [
        {"video": NEU_VIDEO, "class": "motorcycle", "from_track_id": NEU_ALT, "to_track_id": NEU_KEEP,
         "remapped_unique_observations": 19, "suppressed_partial_duplicate_rows": 3,
         "co_visible_frames": sorted(NEU_OVERLAP), "box_union_frame": 1379},
        {"video": VUTM_VIDEO, "class": "person", "from_track_id": VUTM_ALT, "to_track_id": VUTM_KEEP,
         "remapped_unique_observations": 74, "suppressed_partial_duplicate_rows": 0, "co_visible_frames": []},
    ]
    decision = {
        "target_version": 248, "source_version": 247, "reviewed_version": 245,
        "applied_remaps": decisions, "removed_rows": removed, "remapped_rows": remapped,
        "geometry_edits": geometry_edits,
        "review_files": [str((GAP / "internal_gap_visual_review_v245_round32" / name).relative_to(PROJECT)) for name in (
            "review_agent01.json", "review_agent03.json", "crosscheck_agent01_candidates_12_13.json", "crosscheck_agent02_pairs05_07.json")],
        "evidence": "R32 #7 is independently confirmed SAME with no co-visible person rows; remap 74 unique observations. R32 #12 is independently confirmed as one motorcycle with three co-visible partial boxes. Suppress nested duplicates at f1381/f1383; at f1379 extend the keeper box by the alternate box's 4px lower extent, then suppress the duplicate row. R32 #5 and #13 remain untouched after independent reviewers marked HOLD.",
        "integrity": "Only the two reviewed ID pairs changed; all other detections and metadata were preserved.",
    }
    decision_path = GAP / "gap_bridge_decision_v248.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 248, "parent_version": 247,
        "repair": "r32_merge_two_crosschecked_fragmented_id_pairs_with_partial_duplicate_reconciliation",
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                   "output_boxes": output_boxes, "removed_duplicate_rows": len(removed),
                   "remapped_unique_observations": len(remapped), "geometry_edits": len(geometry_edits)},
        "independent_reconstruction": {"status": "passed", "frames_checked": checked,
                                       "changed_frames_checked": len(changed_frames)},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V247 integrity passed", "primary and independent SAME reviews agree for both merges",
                   "R32 HOLD pairs preserved", "co-visible motorcycle duplicates reconciled with extent preserved",
                   "rider relationship references checked", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label repair; ambiguous R32 pairs remain unchanged; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

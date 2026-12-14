"""Consolidate one R31 person tracklet after raw-frame duplicate resolution."""
import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v242"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v243"
GAP = ROOT / "gap_redetection_review"
ROUND = GAP / "internal_gap_visual_review_v241_round31"
VIDEO = "huce_001"
KEEP_ID, ALT_ID = 25524, 26094
OVERLAP_FRAMES = {1015, 1016, 1018, 1019, 1020}
EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_123


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def verify_reviews():
    primary = json.loads((ROUND / "review_agent03.json").read_text(encoding="utf-8-sig"))
    cross = json.loads((ROUND / "crosscheck_agent02_candidate14.json").read_text(encoding="utf-8-sig"))
    root = json.loads((ROUND / "root_crosscheck_candidate14.json").read_text(encoding="utf-8-sig"))
    case = next(x for x in primary["candidates"] if int(x["index"]) == 14)
    if case.get("verdict") != "SAME" or cross.get("verdict") != "SAME" or root.get("decision") != "SAME":
        raise AssertionError("R31 candidate #14 does not have three-way SAME agreement")
    if primary.get("labels_edited") or cross.get("labels_edited") or root.get("label_edits"):
        raise AssertionError("Review records must be read-only")


def transform(frame, record, collect=False, removed=None, remapped=None):
    result = copy.deepcopy(record)
    rows = result["detections"]
    alt = [r for r in rows if r.get("class") == "person" and r.get("track_id") == ALT_ID]
    keeper = [r for r in rows if r.get("class") == "person" and r.get("track_id") == KEEP_ID]
    if frame in OVERLAP_FRAMES:
        if len(alt) != 1 or len(keeper) != 1:
            raise AssertionError(f"Expected one co-visible person row per ID at f{frame}")
        inter = max(0.0, min(alt[0]["xyxy"][2], keeper[0]["xyxy"][2]) - max(alt[0]["xyxy"][0], keeper[0]["xyxy"][0])) * max(0.0, min(alt[0]["xyxy"][3], keeper[0]["xyxy"][3]) - max(alt[0]["xyxy"][1], keeper[0]["xyxy"][1]))
        area_alt = max(0.0, alt[0]["xyxy"][2] - alt[0]["xyxy"][0]) * max(0.0, alt[0]["xyxy"][3] - alt[0]["xyxy"][1])
        if inter / max(area_alt, 1e-9) < 0.999 or iou(alt[0]["xyxy"], keeper[0]["xyxy"]) < 0.10:
            raise AssertionError(f"Unexpected person duplicate geometry at f{frame}")
        rows.remove(alt[0])
        if collect:
            removed.append({"frame": frame, "row": alt[0]})
    elif alt:
        if len(alt) != 1 or keeper:
            raise AssertionError(f"Unexpected person ID coexistence at f{frame}")
        alt[0]["track_id"] = KEEP_ID
        if collect:
            remapped.append(frame)
    return result


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if integrity.get("status") != "passed" or integrity.get("version") != 242:
        raise AssertionError("V242 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")
    # No rider-role or bicycle-rider link points at either person ID.
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                for row in json.loads(line)["detections"]:
                    if row.get("rider_vehicle_track_id") in {KEEP_ID, ALT_ID} or row.get("bicycle_rider_track_id") in {KEEP_ID, ALT_ID}:
                        raise AssertionError(f"Unexpected role-link reference at {path.stem}:{frame}")
    source_video = json.loads((SOURCE / f"{VIDEO}.jsonl").read_text(encoding="utf-8").splitlines()[1015])
    # Full-lifetime counts from the source snapshot are part of the review contract.
    counts = {tid: 0 for tid in (KEEP_ID, ALT_ID)}
    alt_frames = set()
    for frame, line in enumerate((SOURCE / f"{VIDEO}.jsonl").open(encoding="utf-8")):
        for row in json.loads(line)["detections"]:
            if row.get("class") == "person" and row.get("track_id") in counts:
                counts[row["track_id"]] += 1
                if row["track_id"] == ALT_ID:
                    alt_frames.add(frame)
    if counts != {KEEP_ID: 89, ALT_ID: 24} or len(alt_frames) != 24 or not OVERLAP_FRAMES.issubset(alt_frames):
        raise AssertionError({"counts": counts, "alt_unique_frames": len(alt_frames)})

    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = 0
    removed, remapped = [], []
    changed = set()
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                input_boxes += len(record["detections"])
                updated = transform(frame, record, collect=(video == VIDEO), removed=removed, remapped=remapped) if video == VIDEO else record
                if updated != record:
                    changed.add(frame)
                    dst.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n")
                    output_boxes += len(updated["detections"])
                else:
                    dst.write(line)
                    output_boxes += len(record["detections"])
                frames += 1
    unique_alt_frames = alt_frames - OVERLAP_FRAMES
    if len(remapped) != 19 or set(remapped) != unique_alt_frames or len(removed) != 5:
        raise AssertionError({"remapped": len(remapped), "removed": len(removed)})
    if (frames, input_boxes, output_boxes) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - 5):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})
    if changed != alt_frames or len(changed) != 24:
        raise AssertionError({"changed_frames": len(changed), "expected_frames": len(alt_frames)})

    checked = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                record = json.loads(a)
                expected = transform(frame, record) if path.stem == VIDEO else record
                if expected != json.loads(b):
                    raise AssertionError(f"Unexpected edit at {path.stem}:{frame}")
                checked += 1
    if checked != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {checked} frames")
    final_counts = {KEEP_ID: 0, ALT_ID: 0}
    for line in (OUTPUT / f"{VIDEO}.jsonl").open(encoding="utf-8"):
        for row in json.loads(line)["detections"]:
            if row.get("class") == "person" and row.get("track_id") in final_counts:
                final_counts[row["track_id"]] += 1
    if final_counts != {KEEP_ID: 108, ALT_ID: 0}:
        raise AssertionError(final_counts)

    remap = {"video": VIDEO, "class": "person", "from_track_id": ALT_ID, "to_track_id": KEEP_ID,
             "remapped_unique_observations": 19, "suppressed_partial_duplicate_rows": 5,
             "co_visible_frames": sorted(OVERLAP_FRAMES)}
    decision = {
        "target_version": 243, "source_version": 242, "reviewed_version": 241,
        "applied_remaps": [remap], "removed_rows": removed, "remapped_rows": remapped,
        "review_files": [str((ROUND / name).relative_to(PROJECT)) for name in (
            "review_agent03.json", "crosscheck_agent02_candidate14.json", "root_crosscheck_candidate14.json")],
        "evidence": "Three-way SAME agreement; all five raw co-visible frames show one red-clothed rider/person. Alternate boxes were fully contained in the canonical box, so retain the wider canonical row on those frames; remap only the 19 unique rows.",
        "integrity": "Only HUCE001 person IDs25524/26094 changed; all other detections and metadata were preserved.",
    }
    decision_path = GAP / "gap_bridge_decision_v243.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 243, "parent_version": 242,
        "repair": "r31_huce001_person_gap_merge_with_five_partial_duplicate_rows_suppressed",
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                    "output_boxes": output_boxes, "removed_rows": 5, "remapped_rows": 19},
        "independent_reconstruction": {"status": "passed", "frames_checked": checked,
                                       "changed_frames_checked": len(changed)},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V242 integrity passed", "three independent SAME reviews agree",
                   "all five co-visible frames checked and reconciled", "role-link references checked",
                   "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label repair; all R31 HOLD/DIFFERENT pairs remain untouched; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

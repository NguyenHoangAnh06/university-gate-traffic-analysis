"""Apply the three-way cross-checked HUST003 white-van ID consolidation."""
import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v243"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v244"
ROUND = GAP / "internal_gap_visual_review_v241_round31"
VIDEO = "hust_003"
KEEP_ID, ALT_GAP_ID, FRAGMENT_ID = 262, 99, 2666
FRAGMENT_REMAP = {1701, 1702, 1703, 1708, 1709}
DUPLICATE_FRAME = 1714
ALT_GAP_FRAMES = {1747, 1748, 1749, 1751, 1752, 1753, 1754, 1755, 1756, 1757, 1758, 1759,
                  1795, 1796, 1797, 1798}
EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_118


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def verify_reviews():
    primary = json.loads((ROUND / "review_agent03.json").read_text(encoding="utf-8-sig"))
    agent01 = json.loads((ROUND / "crosscheck_agent01_candidate20_full_lifetime.json").read_text(encoding="utf-8-sig"))
    agent02 = json.loads((ROUND / "crosscheck_agent02_candidate20_thirdtrack.json").read_text(encoding="utf-8-sig"))
    case = next(x for x in primary["candidates"] if int(x["index"]) == 20)
    if case.get("verdict") != "SAME":
        raise AssertionError("R31 primary reviewer did not mark candidate #20 SAME")
    if agent01.get("labels_edited") or agent01.get("candidate_index") != 20:
        raise AssertionError("Agent01 review is malformed or labels were edited")
    if agent02.get("candidate_index") != 20:
        raise AssertionError("Agent02 review is malformed")
    if agent02.get("verdict_99_to_262") != "SAME_LIKELY_SAFE" or agent02.get("verdict_2666") != "SAME_VAN_FRAGMENT_LIKELY":
        raise AssertionError("Independent third-track review no longer supports the proposed merge")


def transform(frame, record, removed=None, remapped=None):
    result = copy.deepcopy(record)
    rows = result["detections"]
    car_rows = [r for r in rows if r.get("class") == "car"]
    keeper = [r for r in car_rows if r.get("track_id") == KEEP_ID]
    gap_rows = [r for r in car_rows if r.get("track_id") == ALT_GAP_ID]
    fragment = [r for r in car_rows if r.get("track_id") == FRAGMENT_ID]

    if frame in ALT_GAP_FRAMES:
        if len(gap_rows) != 1 or keeper:
            raise AssertionError(f"Unexpected ID99/ID262 coexistence at f{frame}")
        gap_rows[0]["track_id"] = KEEP_ID
        remapped.append({"frame": frame, "from_track_id": ALT_GAP_ID, "to_track_id": KEEP_ID})

    if frame in FRAGMENT_REMAP:
        if len(fragment) != 1 or keeper:
            raise AssertionError(f"Unexpected ID2666/ID262 coexistence at f{frame}")
        fragment[0]["track_id"] = KEEP_ID
        remapped.append({"frame": frame, "from_track_id": FRAGMENT_ID, "to_track_id": KEEP_ID})
    elif frame == DUPLICATE_FRAME:
        if len(fragment) != 1 or len(keeper) != 1:
            raise AssertionError("Expected one duplicate fragment and one keeper row at f1714")
        if iou(fragment[0]["xyxy"], keeper[0]["xyxy"]) < 0.97:
            raise AssertionError("The f1714 duplicate boxes no longer match")
        rows.remove(fragment[0])
        removed.append({"frame": frame, "row": fragment[0], "reason": "same-frame duplicate of car ID262"})
    elif fragment:
        raise AssertionError(f"Unexpected ID2666 frame {frame}")
    return result


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "passed" or audit.get("version") != 243:
        raise AssertionError("V243 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    counts = {KEEP_ID: 0, ALT_GAP_ID: 0, FRAGMENT_ID: 0}
    observed_gap_frames, observed_fragment_frames = set(), set()
    for frame, line in enumerate((SOURCE / f"{VIDEO}.jsonl").open(encoding="utf-8")):
        for row in json.loads(line)["detections"]:
            tid = row.get("track_id")
            if row.get("class") == "car" and tid in counts:
                counts[tid] += 1
                if tid == ALT_GAP_ID:
                    observed_gap_frames.add(frame)
                elif tid == FRAGMENT_ID:
                    observed_fragment_frames.add(frame)
            if row.get("rider_vehicle_track_id") in counts or row.get("bicycle_rider_track_id") in counts:
                raise AssertionError(f"Unexpected role-link reference at {VIDEO}:{frame}")
    if counts != {KEEP_ID: 50, ALT_GAP_ID: 16, FRAGMENT_ID: 6}:
        raise AssertionError({"counts": counts})
    if observed_gap_frames != ALT_GAP_FRAMES or observed_fragment_frames != FRAGMENT_REMAP | {DUPLICATE_FRAME}:
        raise AssertionError({"gap_frames": sorted(observed_gap_frames), "fragment_frames": sorted(observed_fragment_frames)})

    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = 0
    removed, remapped = [], []
    for path in files:
        with path.open(encoding="utf-8") as src, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {path.stem}:{frame}")
                input_boxes += len(record["detections"])
                updated = transform(frame, record, removed, remapped) if path.stem == VIDEO else record
                dst.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                output_boxes += len(updated["detections"])
                frames += 1
    expected_remap_frames = ALT_GAP_FRAMES | FRAGMENT_REMAP
    if (frames, input_boxes, output_boxes) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - 1):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})
    if len(remapped) != 21 or {r["frame"] for r in remapped} != expected_remap_frames or len(removed) != 1:
        raise AssertionError({"remapped": remapped, "removed": removed})

    checked = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                original = json.loads(a)
                expected = transform(frame, original, [], []) if path.stem == VIDEO else original
                if expected != json.loads(b):
                    raise AssertionError(f"Unexpected edit at {path.stem}:{frame}")
                checked += 1
    if checked != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {checked} frames")
    final_counts = {KEEP_ID: 0, ALT_GAP_ID: 0, FRAGMENT_ID: 0}
    for line in (OUTPUT / f"{VIDEO}.jsonl").open(encoding="utf-8"):
        for row in json.loads(line)["detections"]:
            if row.get("class") == "car" and row.get("track_id") in final_counts:
                final_counts[row["track_id"]] += 1
    if final_counts != {KEEP_ID: 71, ALT_GAP_ID: 0, FRAGMENT_ID: 0}:
        raise AssertionError(final_counts)

    remap = {"video": VIDEO, "class": "car", "from_track_ids": [ALT_GAP_ID, FRAGMENT_ID],
             "to_track_id": KEEP_ID, "remapped_unique_observations": len(remapped),
             "suppressed_same_frame_duplicate_rows": len(removed), "co_visible_fragment_duplicate_frames": [DUPLICATE_FRAME]}
    decision = {
        "target_version": 244, "source_version": 243, "reviewed_version": 241,
        "applied_remaps": [remap], "removed_rows": removed, "remapped_rows": remapped,
        "review_files": [str((ROUND / name).relative_to(PROJECT)) for name in (
            "review_agent03.json", "crosscheck_agent01_candidate20_full_lifetime.json",
            "crosscheck_agent02_candidate20_thirdtrack.json")],
        "evidence": "Primary R31 reviewer and two independent full-lifetime crosschecks agree: ID99 is the same white van as ID262 across the gap; ID2666 is a short fragment on the same trajectory. ID2666 at f1714 duplicates ID262 at IoU >= 0.97 and is suppressed; its five other observations and all 16 ID99 observations are remapped. Neighboring ID8 is distinct and untouched.",
        "integrity": "Only HUST003 car IDs262/99/2666 changed; all other detections and metadata were preserved.",
    }
    decision_path = GAP / "gap_bridge_decision_v244.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 244, "parent_version": 243,
        "repair": "r31_hust003_car_gap_merge_with_one_duplicate_fragment_row_suppressed",
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                   "output_boxes": output_boxes, "removed_rows": 1, "remapped_rows": len(remapped)},
        "independent_reconstruction": {"status": "passed", "frames_checked": checked},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V243 integrity passed", "primary review plus two independent full-lifetime crosschecks agree",
                   "same-frame duplicate geometry checked", "role-link references checked", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label repair; R31 HOLD/DIFFERENT pairs remain untouched; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

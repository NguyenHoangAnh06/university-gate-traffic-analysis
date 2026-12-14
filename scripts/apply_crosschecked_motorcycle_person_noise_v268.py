"""Remove six cross-checked motorcycle-on-pedestrian false-positive tracklets."""

import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v267"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v268"
REVIEW = GAP / "motorcycle_on_person_review_v266_batch1"
PRIMARY_01_20 = REVIEW / "review_outcomes_agent02_01_20.json"
PRIMARY_21_40 = REVIEW / "review_outcomes_agent01_21_40.json"
INDEPENDENT = REVIEW / "crosscheck_removals_agent03.json"
EXPECTED_FRAMES, EXPECTED_BOXES = 26667, 2162040
TARGETS = {
    ("vutm_001", 53803): [1833, 1834],
    ("ptit_002", 9349): [1422, 1423],
    ("hust_001", 16009): [1048],
    ("hust_003", 18145): [1582],
    ("neu_003", 54925): [1224, 1225],
    ("huce_003", 23713): [1783],
}
EXPECTED_CROSSCHECK_INDICES = {11, 21, 26, 27, 30, 32, 36, 37}
REMOVE_INDICES = {11, 21, 26, 27, 30, 36}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def row_key(row, video=None, frame=None):
    conf = row.get("conf", row.get("confidence"))
    return (video if video is not None else row.get("video"),
            frame if frame is not None else int(row["frame"]), row.get("class"),
            int(row.get("track_id", -1)), float(conf), tuple(row["xyxy"]))


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    primary_a, primary_b, independent = map(read_json, (PRIMARY_01_20, PRIMARY_21_40, INDEPENDENT))
    if primary_a.get("labels_edited") is not False or primary_b.get("labels_edited") is not False or independent.get("labels_edited") is not False:
        raise AssertionError("Review artifacts must be read-only")
    crosschecks = {int(c["candidate_index"]): c for c in independent.get("candidates", [])}
    if set(crosschecks) != EXPECTED_CROSSCHECK_INDICES:
        raise AssertionError(f"Unexpected cross-check candidate set: {sorted(crosschecks)}")
    for index, item in crosschecks.items():
        expected_verdict = "REMOVE" if index in REMOVE_INDICES else "HOLD"
        if item.get("decision") != expected_verdict:
            raise AssertionError(f"Cross-check #{index} is not {expected_verdict}")
    if independent.get("outcome_counts") != {"REMOVE": 6, "HOLD": 2, "KEEP": 0}:
        raise AssertionError("Independent review counts changed")

    primary_candidates = {}
    for payload in (primary_a, primary_b):
        for item in payload.get("candidates", []):
            primary_candidates[int(item["index"])] = item
    if not REMOVE_INDICES.issubset(primary_candidates):
        raise AssertionError("Missing primary removal decisions")

    exact_rows = []
    for index in sorted(REMOVE_INDICES):
        primary = primary_candidates[index]
        cross = crosschecks[index]
        if primary.get("decision") != "REMOVE":
            raise AssertionError(f"Primary reviewer did not propose REMOVE for #{index}")
        v = cross["video"]
        tid = int(cross["track_id"])
        frames = TARGETS.get((v, tid))
        if frames is None:
            raise AssertionError(f"Unexpected removal target in #{index}")
        p_rows = primary.get("row_fingerprints") or primary.get("exact_rows_to_remove") or []
        c_rows = cross.get("row_fingerprints", [])
        p_keys = {row_key(row, video=v) for row in p_rows}
        c_keys = {row_key(row, video=v) for row in c_rows}
        if p_keys != c_keys or len(p_keys) != len(frames):
            raise AssertionError(f"Primary and independent row fingerprints differ for #{index}")
        if sorted(k[1] for k in p_keys) != frames:
            raise AssertionError(f"Unexpected frames for #{index}")
        if any(k[2] != "motorcycle" or k[3] != tid for k in p_keys):
            raise AssertionError(f"Unexpected class/ID for #{index}")
        exact_rows.extend({"video": k[0], "frame": k[1], "class": k[2], "track_id": k[3], "conf": k[4], "xyxy": list(k[5])} for k in p_keys)

    integrity = read_json(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 267:
        raise AssertionError("V267 source integrity must pass")
    if integrity.get("counts", {}).get("frames") != EXPECTED_FRAMES or integrity.get("counts", {}).get("output_boxes") != EXPECTED_BOXES:
        raise AssertionError("Unexpected V267 source counts")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError("Expected all 13 videos")

    removal_keys = {row_key(r) for r in exact_rows}
    source_rows = []
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                for row in record.get("detections", []):
                    key = row_key({**row, "frame": frame, "video": path.stem})
                    if key in removal_keys:
                        source_rows.append(key)
    if set(source_rows) != removal_keys or len(source_rows) != 9:
        raise AssertionError("V267 source rows do not exactly match all cross-checked fingerprints")

    OUTPUT.mkdir(parents=True)
    total_frames = total_boxes = removed = 0
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame at {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                filtered = []
                for row in updated.get("detections", []):
                    key = row_key({**row, "frame": frame, "video": path.stem})
                    if key in removal_keys:
                        removed += 1
                    else:
                        filtered.append(row)
                if len(filtered) != len(updated.get("detections", [])):
                    updated["detections"] = filtered
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                total_frames += 1
                total_boxes += len(updated.get("detections", []))
    if (total_frames, total_boxes, removed) != (EXPECTED_FRAMES, EXPECTED_BOXES - 9, 9):
        raise AssertionError({"frames": total_frames, "boxes": total_boxes, "removed": removed})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                expected = copy.deepcopy(json.loads(old_line))
                if path.stem in {video for video, _ in TARGETS}:
                    expected["detections"] = [row for row in expected.get("detections", [])
                                               if row_key({**row, "frame": frame, "video": path.stem}) not in removal_keys]
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected change at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = GAP / "crossclass_cleanup_decision_v268.json"
    decision.write_text(json.dumps({
        "target_version": 268, "source_version": 267,
        "confirmed_tracklets_removed": [
            {"video": video, "class": "motorcycle", "track_id": tid,
             "frames": TARGETS[video, tid],
             "removed_rows": [r for r in exact_rows if r["video"] == video and r["track_id"] == tid]}
            for video, tid in TARGETS
        ],
        "candidate_32_37": "HOLD; preserved because a tiny/occluded motorcycle fragment or rider overlap cannot be excluded.",
        "review_files": [str(x.relative_to(PROJECT)) for x in (PRIMARY_01_20, PRIMARY_21_40, INDEPENDENT)],
        "integrity": "Nine exact motorcycle rows on pedestrians removed across six videos; all 26,667 frames reconstructed exactly.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 268, "parent_version": 267,
        "counts": {"videos": len(files), "frames": total_frames, "input_boxes": EXPECTED_BOXES,
                   "output_boxes": total_boxes, "false_positive_rows_removed": removed,
                   "tracklets_removed": len(TARGETS)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "rows_removed": removed},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V267 integrity passed", "primary and independent reviewers agree on six exact tracklets",
                   "HOLD cases were preserved", "all 26,667 frames reconstructed exactly"],
        "notes": "Cross-video pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Remove the exact five sparse-track false-positive rows confirmed by two reviewers."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v258"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v259"
EXPECTED_FRAMES = 26667
EXPECTED_INPUT_BOXES = 2162060
PRIMARY = GAP / "short_track_noise_review_v257_batch1" / "review_outcomes_agent01_01_20.json"
CROSSCHECK = GAP / "short_track_noise_review_v257_batch1" / "crosscheck_agent03_candidates09_11.json"

TARGETS = [
    {"video": "neu_003", "class": "motorcycle", "track_id": 51661, "frame": 1137, "conf": 0.4111, "xyxy": [38.5, 592.5, 53.0, 615.5]},
    {"video": "neu_003", "class": "motorcycle", "track_id": 51661, "frame": 1171, "conf": 0.2554, "xyxy": [39.1, 590.5, 53.1, 613.5]},
    {"video": "neu_003", "class": "motorcycle", "track_id": 51661, "frame": 1172, "conf": 0.3074, "xyxy": [35.8, 588.0, 52.8, 614.0]},
    {"video": "ptit_002", "class": "person", "track_id": 6360, "frame": 688, "conf": 0.5469, "xyxy": [358.8, 443.5, 371.2, 471.9]},
    {"video": "ptit_002", "class": "person", "track_id": 6360, "frame": 689, "conf": 0.6001, "xyxy": [357.7, 441.7, 366.6, 471.9]},
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def target_fp(target):
    return (target["class"], target["track_id"], tuple(target["xyxy"]), target["conf"])


def verify_reviews():
    primary = read_json(PRIMARY)
    cross = read_json(CROSSCHECK)
    if primary.get("labels_edited") is not False or cross.get("labels_edited") is not False:
        raise AssertionError("Both reviews must be read-only")
    primary_map = {int(item["track_id"]): item for item in primary.get("candidate_outcomes", []) if int(item.get("index", -1)) in (9, 11)}
    cross_map = {int(item["track_id"]): item for item in cross.get("results", [])}
    for track_id, video, label, indices in ((51661, "neu_003", "motorcycle", {1137, 1171, 1172}), (6360, "ptit_002", "person", {688, 689})):
        p, c = primary_map.get(track_id), cross_map.get(track_id)
        if p is None or c is None or (p.get("video"), p.get("class"), p.get("decision")) != (video, label, "REMOVE"):
            raise AssertionError(f"Primary REMOVE missing for {video} ID{track_id}")
        if (c.get("video"), c.get("class"), c.get("verdict")) != (video, label, "REMOVE"):
            raise AssertionError(f"Independent REMOVE missing for {video} ID{track_id}")
        p_rows = {int(row["frame"]): row for row in p.get("row_fingerprints", [])}
        c_rows = {int(row["frame"]): row for row in c.get("row_fingerprints", [])}
        expected = {item["frame"]: item for item in TARGETS if item["track_id"] == track_id}
        if set(p_rows) != indices or set(c_rows) != indices or set(expected) != indices:
            raise AssertionError(f"Frame fingerprints changed for ID{track_id}")
        for frame in indices:
            exact = expected[frame]
            cross_row = {**c_rows[frame], "class": label, "track_id": track_id}
            if fingerprint(p_rows[frame]) != target_fp(exact) or fingerprint(cross_row) != target_fp(exact):
                raise AssertionError(f"Reviewer fingerprints disagree at {video}:{frame}:ID{track_id}")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read_json(SOURCE / "integrity_audit.json")
    counts = integrity.get("counts", {})
    if integrity.get("status") != "passed" or integrity.get("version") != 258:
        raise AssertionError("V258 integrity must pass")
    if counts.get("frames") != EXPECTED_FRAMES or counts.get("output_boxes") != EXPECTED_INPUT_BOXES:
        raise AssertionError("Unexpected V258 frame/box count")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")
    target_map = {(item["video"], item["frame"]): item for item in TARGETS}

    found = {key: 0 for key in target_map}
    removed_ids = {51661, 6360}
    for path in files:
        with path.open(encoding="utf-8") as source:
            for frame, line in enumerate(source):
                record = json.loads(line)
                for row in record.get("detections", []):
                    for key, target in target_map.items():
                        if path.stem == key[0] and frame == key[1] and fingerprint(row) == target_fp(target):
                            found[key] += 1
                    if row.get("rider_vehicle_track_id") in removed_ids or row.get("bicycle_rider_track_id") in removed_ids:
                        raise AssertionError(f"A retained relation references a removed track at {path.stem}:{frame}")
    if any(count != 1 for count in found.values()):
        raise AssertionError(found)

    OUTPUT.mkdir(parents=True)
    frames = boxes = 0
    removed = []
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                target = target_map.get((path.stem, frame))
                if target:
                    matches = [row for row in updated["detections"] if fingerprint(row) == target_fp(target)]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected exact row once at {path.stem}:{frame}")
                    removed.append({**target, "row": matches[0]})
                    updated["detections"].remove(matches[0])
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                frames += 1
                boxes += len(updated["detections"])
    if (frames, boxes, len(removed)) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES - 5, 5):
        raise AssertionError({"frames": frames, "boxes": boxes, "removed": len(removed)})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                expected = copy.deepcopy(json.loads(old_line))
                target = target_map.get((path.stem, frame))
                if target:
                    fp = target_fp(target)
                    expected["detections"] = [row for row in expected["detections"] if fingerprint(row) != fp]
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected change at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = GAP / "crosschecked_sparse_noise_decision_v259.json"
    decision.write_text(json.dumps({
        "target_version": 259, "source_version": 258,
        "removed_rows": removed,
        "review_files": [str(PRIMARY.relative_to(PROJECT)), str(CROSSCHECK.relative_to(PROJECT))],
        "rationales": [
            "NEU003 motorcycle ID51661: three narrow boxes contain a pedestrian/person fragment and no motorcycle chassis or wheels.",
            "PTIT002 person ID6360: two repeated boxes align with a fixed narrow pole/plant/shadow feature; no person motion or articulated body is visible.",
        ],
        "integrity": "All 26,667 frames independently reconstructed and compared; no unrelated label changes.",
        "notes": "Pseudo-label cleanup only; not ground truth.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 259, "parent_version": 258,
        "counts": {"videos": len(files), "frames": frames, "input_boxes": EXPECTED_INPUT_BOXES,
                   "output_boxes": boxes, "removed_rows": len(removed)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "exact_removed_fingerprints": len(removed)},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V258 integrity passed", "primary and independent reviewers agree on all five rows",
                   "all 26,667 frames reconstructed", "no unrelated changes"],
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

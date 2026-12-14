"""Remove a two-frame motorcycle-class false positive covering pedestrians."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v256"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v257"
VIDEO, CLASS, TRACK_ID = "vutm_002", "motorcycle", 14377
TARGETS = {
    463: ([673.0, 980.0, 755.0, 1078.0], 0.3896),
    464: ([674.0, 977.0, 808.0, 1079.0], 0.1943),
}
EXPECTED_FRAMES, EXPECTED_INPUT_BOXES = 26667, 2162064


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def verify_reviews():
    batch = GAP / "short_track_noise_review_v253_batch3"
    primary = read_json(batch / "review_outcomes_agent03_21_40.json")
    cross = read_json(batch / "crosscheck_agent02_id14377.json")
    candidates = primary.get("candidates", primary.get("outcomes", []))
    candidate = next(x for x in candidates if int(x.get("index", -1)) == 31)
    if (candidate.get("video"), candidate.get("class"), int(candidate.get("track_id", -1)), candidate.get("decision")) != (
        VIDEO, CLASS, TRACK_ID, "REMOVE"
    ) or primary.get("labels_edited") is not False:
        raise AssertionError("Primary review does not confirm read-only REMOVE")
    expected = [
        {"conf": conf, "frame": frame, "class": CLASS, "track_id": TRACK_ID, "xyxy": box, "video": VIDEO}
        for frame, (box, conf) in TARGETS.items()
    ]
    if candidate.get("row_fingerprints_to_remove") != expected:
        raise AssertionError("Primary row fingerprints changed")
    if (cross.get("video"), cross.get("class"), int(cross.get("track_id", -1)), cross.get("verdict")) != (
        VIDEO, CLASS, TRACK_ID, "REMOVE"
    ) or cross.get("labels_edited") is not False:
        raise AssertionError("Independent reviewer does not confirm a read-only REMOVE")
    cross_rows = [
        {"conf": row["conf"], "frame": row["frame"], "class": row["class"],
         "track_id": row["track_id"], "xyxy": row["xyxy"], "video": VIDEO}
        for row in cross.get("row_fingerprints_to_remove", [])
    ]
    if cross_rows != expected:
        raise AssertionError("Independent row fingerprints changed")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read_json(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 256:
        raise AssertionError("V256 integrity must pass")
    if integrity.get("counts", {}).get("frames") != EXPECTED_FRAMES or integrity.get("counts", {}).get("output_boxes") != EXPECTED_INPUT_BOXES:
        raise AssertionError("V256 global counts changed")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    observed = {}
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                if path.stem == VIDEO and frame in TARGETS:
                    observed[frame] = [row for row in record["detections"] if fingerprint(row) == (
                        CLASS, TRACK_ID, tuple(TARGETS[frame][0]), TARGETS[frame][1]
                    )]
                if path.stem == VIDEO:
                    for row in record["detections"]:
                        if row.get("rider_vehicle_track_id") == TRACK_ID or row.get("bicycle_rider_track_id") == TRACK_ID:
                            raise AssertionError(f"Unexpected relation reference to track {TRACK_ID} at f{frame}")
    if set(observed) != set(TARGETS) or any(len(observed[f]) != 1 for f in TARGETS):
        raise AssertionError(f"Exact source rows differ: {observed}")

    OUTPUT.mkdir(parents=True)
    frames = output_boxes = 0
    removed = []
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                if path.stem == VIDEO and frame in TARGETS:
                    box, conf = TARGETS[frame]
                    matches = [row for row in updated["detections"] if fingerprint(row) == (CLASS, TRACK_ID, tuple(box), conf)]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected one exact target at f{frame}")
                    updated["detections"].remove(matches[0])
                    removed.append({"frame": frame, "row": matches[0]})
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                frames += 1
                output_boxes += len(updated["detections"])
    if (frames, output_boxes, len(removed)) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES - 2, 2):
        raise AssertionError({"frames": frames, "output_boxes": output_boxes, "removed": len(removed)})

    reconstructed = 0
    exact = {(VIDEO, frame, CLASS, TRACK_ID, tuple(box), conf) for frame, (box, conf) in TARGETS.items()}
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                old = json.loads(old_line)
                expected = copy.deepcopy(old)
                expected["detections"] = [row for row in expected["detections"] if not (
                    (path.stem, frame, row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf")) in exact
                )]
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected edit at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = GAP / "false_motorcycle_short_track_decision_v257.json"
    decision.write_text(json.dumps({
        "target_version": 257, "source_version": 256,
        "video": VIDEO, "class": CLASS, "track_id": TRACK_ID,
        "removed_rows": removed,
        "review_files": [
            "review/tracker_all13/gap_redetection_review/short_track_noise_review_v253_batch3/review_outcomes_agent03_21_40.json",
            "review/tracker_all13/gap_redetection_review/short_track_noise_review_v253_batch3/crosscheck_agent02_id14377.json",
        ],
        "evidence": "Both motorcycle-class boxes cover two pedestrians walking by the curb; the parked motorcycle behind them lies outside the boxes across f461-f466. Two independent reviewers confirmed the class error.",
        "integrity": "Only the two exact cross-checked rows were removed.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 257, "parent_version": 256,
        "counts": {"videos": len(files), "frames": frames, "input_boxes": EXPECTED_INPUT_BOXES,
                   "output_boxes": output_boxes, "removed_rows": len(removed)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "exact_removed_fingerprints": len(exact)},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V256 integrity passed", "primary and independent reviewers agree",
                   "all 26,667 frames reconstructed", "no unrelated changes"],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

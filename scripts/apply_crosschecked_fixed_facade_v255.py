"""Remove a two-frame person-class ghost fixed to building architecture."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v254"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v255"
VIDEO, CLASS, TRACK_ID = "vutm_001", "person", 80316
TARGETS = {
    1573: ([1320.0, 75.1, 1332.0, 98.9], 0.4417),
    1574: ([1322.0, 74.5, 1334.0, 98.5], 0.3999),
}
EXPECTED_FRAMES, EXPECTED_INPUT_BOXES = 26667, 2162067


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def verify_reviews():
    batch = GAP / "short_track_noise_review_v253_batch2"
    primary = read_json(batch / "review_outcomes_agent02_21_40.json")
    cross = read_json(batch / "crosscheck_candidate29_vutm001_id80316_agent03.json")
    candidate = next(x for x in primary["outcomes"] if int(x.get("review_index", -1)) == 29)
    if (candidate.get("video"), candidate.get("class"), int(candidate.get("track_id", -1)), candidate.get("decision")) != (
        VIDEO, CLASS, TRACK_ID, "REMOVE"
    ):
        raise AssertionError("Primary review does not confirm VUTM001 person ID80316")
    expected_rows = [
        {"video": VIDEO, "frame": frame, "class": CLASS, "track_id": TRACK_ID,
         "conf": conf, "xyxy": box}
        for frame, (box, conf) in TARGETS.items()
    ]
    if candidate.get("exact_rows_to_remove") != expected_rows:
        raise AssertionError("Primary exact row fingerprints changed")
    if (cross.get("video"), cross.get("class"), int(cross.get("track_id", -1)), cross.get("verdict")) != (
        VIDEO, CLASS, TRACK_ID, "REMOVE"
    ) or cross.get("labels_edited") is not False:
        raise AssertionError("Independent cross-check does not confirm read-only REMOVE")
    if cross.get("exact_rows_to_remove") != expected_rows:
        raise AssertionError("Independent exact row fingerprints changed")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = read_json(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 254:
        raise AssertionError("V254 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    input_boxes = 0
    observed = {}
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                input_boxes += len(record["detections"])
                if path.stem == VIDEO and frame in TARGETS:
                    observed[frame] = [row for row in record["detections"]
                                       if fingerprint(row) == (CLASS, TRACK_ID, tuple(TARGETS[frame][0]), TARGETS[frame][1])]
                if path.stem == VIDEO:
                    for row in record["detections"]:
                        if row.get("rider_vehicle_track_id") == TRACK_ID or row.get("bicycle_rider_track_id") == TRACK_ID:
                            raise AssertionError(f"Unexpected relation to false person track at f{frame}")
    if input_boxes != EXPECTED_INPUT_BOXES or set(observed) != set(TARGETS) or any(len(observed[f]) != 1 for f in TARGETS):
        raise AssertionError({"input_boxes": input_boxes, "observed_targets": observed})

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
                        raise AssertionError(f"Expected one exact row at f{frame}")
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
                    raise AssertionError(f"Unexpected modification at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision_path = GAP / "false_fixed_facade_decision_v255.json"
    decision_path.write_text(json.dumps({
        "target_version": 255, "source_version": 254,
        "video": VIDEO, "class": CLASS, "track_id": TRACK_ID,
        "removed_rows": removed,
        "review_files": [
            "review/tracker_all13/gap_redetection_review/short_track_noise_review_v253_batch2/review_outcomes_agent02_21_40.json",
            "review/tracker_all13/gap_redetection_review/short_track_noise_review_v253_batch2/crosscheck_candidate29_vutm001_id80316_agent03.json",
        ],
        "evidence": "Two rows remain on the same stationary architectural recess between f1571-f1576, with no person or independent motion; two reviewers independently confirmed a fixed-background person-class false positive.",
        "integrity": "Only the two exact reviewed rows were removed.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 255, "parent_version": 254,
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                   "output_boxes": output_boxes, "removed_rows": len(removed)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "exact_removed_fingerprints": 2},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V254 integrity passed", "two independent reviewers agree",
                   "all 26,667 frames reconstructed", "no unrelated changes"],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

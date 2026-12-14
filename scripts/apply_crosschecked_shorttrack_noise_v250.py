"""Remove one independently cross-checked two-box pedestrian false motorcycle track."""
import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v249"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v250"
VIDEO, TRACK_ID = "neu_001", 13057
TARGETS = {
    347: ([485.8, 621.0, 548.0, 717.0], 0.4397),
    348: ([475.0, 621.5, 544.5, 701.5], 0.1234),
}
EXPECTED_FRAMES, EXPECTED_INPUT_BOXES = 26667, 2162079


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_reviews():
    batch = GAP / "short_track_noise_review_v247_batch1"
    primary = read(batch / "review_outcomes_agent01.json")
    cross = read(batch / "crosscheck_v247_shorttrack_38_agent03.json")
    p = next(x for x in primary["candidates"] if int(x.get("index", -1)) == 38)
    if (p.get("video"), int(p.get("track_id", -1)), p.get("decision")) != (VIDEO, TRACK_ID, "REMOVE"):
        raise AssertionError("Primary reviewer does not confirm the exact candidate")
    if primary.get("labels_edited") is not False or cross.get("labels_edited") is not False:
        raise AssertionError("Review files must be read-only")
    if (cross.get("video"), int(cross.get("track_id", -1)), cross.get("verdict")) != (VIDEO, TRACK_ID, "REMOVE"):
        raise AssertionError("Independent cross-check does not confirm the candidate")
    cross_rows = {int(x["frame"]): x for x in cross.get("row_fingerprints", [])}
    if set(cross_rows) != set(TARGETS) or any(cross_rows[f]["xyxy"] != TARGETS[f][0] for f in TARGETS):
        raise AssertionError("Cross-check fingerprints differ from exact targets")


def main():
    if OUTPUT.exists() and (OUTPUT / "integrity_audit.json").exists():
        raise FileExistsError(OUTPUT)
    batch = GAP / "short_track_noise_review_v247_batch1"
    verify_reviews()
    integrity = read(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 249:
        raise AssertionError("V249 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")
    observed = {}
    for frame, line in enumerate((SOURCE / f"{VIDEO}.jsonl").open(encoding="utf-8")):
        for row in json.loads(line)["detections"]:
            if row.get("class") == "motorcycle" and row.get("track_id") == TRACK_ID:
                observed[frame] = (row["xyxy"], row["conf"])
            if row.get("rider_vehicle_track_id") == TRACK_ID or row.get("bicycle_rider_track_id") == TRACK_ID:
                raise AssertionError(f"Unexpected relationship reference at f{frame}")
    if observed != TARGETS:
        raise AssertionError({"observed": observed, "expected": TARGETS})

    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = input_boxes = output_boxes = 0
    removed = []
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {path.stem}:{frame}")
                input_boxes += len(record["detections"])
                updated = copy.deepcopy(record)
                if path.stem == VIDEO and frame in TARGETS:
                    box, conf = TARGETS[frame]
                    match = [r for r in updated["detections"] if r.get("class") == "motorcycle" and r.get("track_id") == TRACK_ID and r.get("xyxy") == box and r.get("conf") == conf]
                    if len(match) != 1:
                        raise AssertionError(f"Expected one exact removal at f{frame}")
                    updated["detections"].remove(match[0])
                    removed.append({"frame": frame, "row": match[0]})
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                output_boxes += len(updated["detections"])
                frames += 1
    if (frames, input_boxes, output_boxes, len(removed)) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - 2, 2):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "removed": len(removed)})

    exact = {(VIDEO, frame, TRACK_ID, tuple(box), conf) for frame, (box, conf) in TARGETS.items()}
    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                old = json.loads(a)
                expected = copy.deepcopy(old)
                expected["detections"] = [r for r in expected["detections"] if not (
                    (path.stem, frame, r.get("track_id"), tuple(r.get("xyxy", [])), r.get("conf")) in exact
                    and r.get("class") == "motorcycle")]
                if expected != json.loads(b):
                    raise AssertionError(f"Unexpected edit at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = {"target_version": 250, "source_version": 249, "video": VIDEO, "class": "motorcycle", "track_id": TRACK_ID,
                "removed_rows": removed,
                "review_files": [str((batch / name).relative_to(PROJECT)) for name in ("review_outcomes_agent01.json", "crosscheck_v247_shorttrack_38_agent03.json")],
                "evidence": "Two independent visual reviews confirm both boxes cover a light-clothed pedestrian crossing the road; adjacent scooters are outside the candidate boxes.",
                "integrity": "Only these two exact reviewed rows were removed; all other detections and metadata were preserved."}
    decision_path = GAP / "false_short_track_decision_v250.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {"status": "passed", "version": 250, "parent_version": 249,
              "repair": "remove_crosschecked_neu001_pedestrian_as_two_frame_motorcycle_track",
              "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "removed_rows": 2},
              "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed, "exact_removed_fingerprints": 2},
              "decision_file": str(decision_path.relative_to(PROJECT)),
              "checks": ["V249 integrity passed", "primary and independent visual reviewers agree", "all 26,667 frames reconstructed"],
              "notes": "Conservative pseudo-label repair; not ground truth."}
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

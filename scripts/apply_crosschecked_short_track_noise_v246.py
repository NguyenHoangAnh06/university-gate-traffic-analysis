"""Remove one independently cross-checked two-box false motorcycle track."""
import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v245"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v246"
VIDEO, TRACK_ID = "vutm_001", 69307
TARGETS = {
    2300: {"xyxy": [1058.0, 237.5, 1078.0, 281.5], "conf": 0.4148},
    2301: {"xyxy": [1059.0, 247.0, 1077.0, 279.5], "conf": 0.3074},
}
EXPECTED_FRAMES, EXPECTED_INPUT_BOXES = 26667, 2162099


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_reviews():
    primary = load(GAP / "short_track_noise_review_v243_batch2" / "review_outcomes_agent01.json")
    cross = load(GAP / "short_track_noise_review_v243_batch2" / "crosscheck_candidate27_agent03.json")
    row = next(x for x in primary["outcomes"] if int(x.get("index", -1)) == 27)
    if row.get("video") != VIDEO or row.get("track_id") != TRACK_ID or row.get("decision") != "REMOVE":
        raise AssertionError("Primary short-track reviewer no longer recommends this exact removal")
    if primary.get("labels_edited") is not False or cross.get("read_only") is not True:
        raise AssertionError("Review records must be read-only")
    if cross.get("decision") != "REMOVE" or cross.get("video") != VIDEO or int(cross.get("track_id", -1)) != TRACK_ID:
        raise AssertionError("Independent cross-check does not confirm the removal")
    reviewed = {int(x["frame"]): x for x in cross.get("rows_to_remove", [])}
    if set(reviewed) != set(TARGETS) or any(reviewed[f]["xyxy"] != TARGETS[f]["xyxy"] for f in TARGETS):
        raise AssertionError("Exact row fingerprints differ from the cross-check")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_reviews()
    integrity = load(SOURCE / "integrity_audit.json")
    if integrity.get("status") != "passed" or integrity.get("version") != 245:
        raise AssertionError("V245 integrity must pass")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    observed = {}
    for frame, line in enumerate((SOURCE / f"{VIDEO}.jsonl").open(encoding="utf-8")):
        for row in json.loads(line)["detections"]:
            if row.get("class") == "motorcycle" and row.get("track_id") == TRACK_ID:
                observed[frame] = row
    if set(observed) != set(TARGETS):
        raise AssertionError({"observed_frames": sorted(observed)})
    for frame, expected in TARGETS.items():
        if observed[frame].get("xyxy") != expected["xyxy"] or observed[frame].get("conf") != expected["conf"]:
            raise AssertionError(f"Source fingerprint changed at f{frame}")

    OUTPUT.mkdir(parents=True)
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
                    matches = [row for row in updated["detections"] if row.get("class") == "motorcycle" and row.get("track_id") == TRACK_ID and row.get("xyxy") == TARGETS[frame]["xyxy"] and row.get("conf") == TARGETS[frame]["conf"]]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected one exact row at f{frame}")
                    updated["detections"].remove(matches[0])
                    removed.append({"frame": frame, "row": matches[0]})
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                output_boxes += len(updated["detections"])
                frames += 1
    if (frames, input_boxes, output_boxes, len(removed)) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - 2, 2):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "removed": removed})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                old = json.loads(a)
                expected = copy.deepcopy(old)
                if path.stem == VIDEO and frame in TARGETS:
                    expected["detections"] = [row for row in expected["detections"] if not (row.get("class") == "motorcycle" and row.get("track_id") == TRACK_ID and row.get("xyxy") == TARGETS[frame]["xyxy"] and row.get("conf") == TARGETS[frame]["conf"])]
                if expected != json.loads(b):
                    raise AssertionError(f"Unexpected edit at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = {
        "target_version": 246, "source_version": 245,
        "video": VIDEO, "class": "motorcycle", "track_id": TRACK_ID,
        "removed_rows": removed,
        "review_files": [
            str((GAP / "short_track_noise_review_v243_batch2" / name).relative_to(PROJECT))
            for name in ("review_outcomes_agent01.json", "crosscheck_candidate27_agent03.json")
        ],
        "evidence": "Two independent visual reviews confirm both boxes follow a walking person on the sidewalk; nearby parked and passing motorcycles are outside the boxes.",
        "integrity": "Only these two exact motorcycle rows were removed; all other detections and metadata were preserved.",
    }
    decision_path = GAP / "false_short_track_decision_v246.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 246, "parent_version": 245,
        "repair": "remove_crosschecked_vutm001_two_frame_pedestrian_as_motorcycle_track",
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "removed_rows": 2},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed, "exact_removed_fingerprints": 2},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V245 integrity passed", "two independent image reviews agree", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label repair; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Remove two independently confirmed short-track motorcycle false positives."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v257"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v258"
EXPECTED_FRAMES = 26667
EXPECTED_INPUT_BOXES = 2162062

TARGETS = [
    {
        "video": "neu_002", "frame": 716, "class": "motorcycle", "track_id": 28879,
        "conf": 0.4844, "xyxy": [616.5, 518.0, 672.5, 550.0],
        "primary_file": "short_track_noise_review_v253_batch4/review_outcomes_agent03_21_40.json",
        "primary_collection": "candidates", "primary_index": 35,
        "cross_file": "short_track_noise_review_v253_batch4/crosscheck_agent01_id28879.json",
        "cross_fingerprint": "exact_row_fingerprint",
    },
    {
        "video": "neu_001", "frame": 38, "class": "motorcycle", "track_id": 1867,
        "conf": 0.5508, "xyxy": [696.0, 744.5, 721.0, 792.5],
        "primary_file": "short_track_noise_review_v253_batch3/review_outcomes_agent01_01_20.json",
        "primary_collection": "review_outcomes", "primary_index": 7,
        "cross_file": "short_track_noise_review_v253_batch3/crosscheck_agent02_candidate07.json",
        "cross_fingerprint": "row_fingerprint_to_remove",
    },
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def expected_fingerprint(target):
    return (target["class"], target["track_id"], tuple(target["xyxy"]), target["conf"])


def verify_reviews(target):
    primary = read_json(GAP / target["primary_file"])
    cross = read_json(GAP / target["cross_file"])
    if primary.get("labels_edited") is not False or cross.get("labels_edited") is not False:
        raise AssertionError("Reviews must be read-only")
    entries = primary.get(target["primary_collection"], [])
    candidate = next((entry for entry in entries if int(entry.get("index", -1)) == target["primary_index"]), None)
    if candidate is None:
        raise AssertionError(f"Primary review entry missing for ID{target['track_id']}")
    if (candidate.get("video"), candidate.get("class"), int(candidate.get("track_id", -1)), candidate.get("decision")) != (
        target["video"], target["class"], target["track_id"], "REMOVE"
    ):
        raise AssertionError(f"Primary REMOVE decision changed for ID{target['track_id']}")
    primary_rows = candidate.get("row_fingerprints", candidate.get("observations", []))
    if len(primary_rows) != 1:
        raise AssertionError(f"Expected one primary fingerprint for ID{target['track_id']}")
    primary_row = primary_rows[0]
    if primary_row.get("video", target["video"]) != target["video"] or int(primary_row.get("frame", -1)) != target["frame"] or fingerprint(primary_row) != expected_fingerprint(target):
        raise AssertionError(f"Primary exact row fingerprint changed for ID{target['track_id']}")
    if (cross.get("video"), cross.get("class"), int(cross.get("track_id", -1)), cross.get("verdict")) != (
        target["video"], target["class"], target["track_id"], "REMOVE"
    ):
        raise AssertionError(f"Independent REMOVE decision changed for ID{target['track_id']}")
    cross_row = cross.get(target["cross_fingerprint"], {})
    if int(cross_row.get("frame", -1)) != target["frame"] or fingerprint(cross_row) != expected_fingerprint(target):
        raise AssertionError(f"Independent exact row fingerprint changed for ID{target['track_id']}")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    for target in TARGETS:
        verify_reviews(target)

    integrity = read_json(SOURCE / "integrity_audit.json")
    counts = integrity.get("counts", {})
    if integrity.get("status") != "passed" or integrity.get("version") != 257:
        raise AssertionError("V257 integrity must pass")
    if counts.get("frames") != EXPECTED_FRAMES or counts.get("output_boxes") != EXPECTED_INPUT_BOXES:
        raise AssertionError("V257 global counts changed")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")

    target_by_video_frame = {(item["video"], item["frame"]): item for item in TARGETS}
    found = {item["track_id"]: [] for item in TARGETS}
    for path in files:
        for frame, line in enumerate(path.open(encoding="utf-8")):
            record = json.loads(line)
            target = target_by_video_frame.get((path.stem, frame))
            if target:
                rows = [row for row in record["detections"] if fingerprint(row) == expected_fingerprint(target)]
                found[target["track_id"]].extend(rows)
    if any(len(rows) != 1 for rows in found.values()):
        raise AssertionError({track_id: len(rows) for track_id, rows in found.items()})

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
                target = target_by_video_frame.get((path.stem, frame))
                if target:
                    expected = expected_fingerprint(target)
                    matches = [row for row in updated["detections"] if fingerprint(row) == expected]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected exact row once: {path.stem}:{frame}:ID{target['track_id']}")
                    updated["detections"].remove(matches[0])
                    removed.append({**target, "row": matches[0]})
                output.write(json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n" if updated != record else line)
                frames += 1
                boxes += len(updated["detections"])
    if (frames, boxes, len(removed)) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES - 2, 2):
        raise AssertionError({"frames": frames, "boxes": boxes, "removed": len(removed)})

    reconstructed = 0
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (old_line, new_line) in enumerate(zip(before, after)):
                old = json.loads(old_line)
                expected = copy.deepcopy(old)
                target = target_by_video_frame.get((path.stem, frame))
                if target:
                    fp = expected_fingerprint(target)
                    expected["detections"] = [row for row in expected["detections"] if fingerprint(row) != fp]
                if expected != json.loads(new_line):
                    raise AssertionError(f"Unexpected change at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision = GAP / "wrongclass_short_tracks_decision_v258.json"
    decision.write_text(json.dumps({
        "target_version": 258, "source_version": 257,
        "removed_rows": removed,
        "review_files": [f"review/tracker_all13/gap_redetection_review/{t['primary_file']}" for t in TARGETS]
                        + [f"review/tracker_all13/gap_redetection_review/{t['cross_file']}" for t in TARGETS],
        "evidence": "Two independent visual reviewers agreed each short-lived motorcycle-class box contains a pedestrian and no motorcycle. Only the exact reviewed rows were removed.",
        "integrity": "All 26,667 frames were reconstructed and compared; no unrelated label changes.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 258, "parent_version": 257,
        "counts": {"videos": len(files), "frames": frames, "input_boxes": EXPECTED_INPUT_BOXES,
                   "output_boxes": boxes, "removed_rows": len(removed)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "exact_removed_fingerprints": len(removed)},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V257 integrity passed", "primary and independent reviewers agree on both rows",
                   "all 26,667 frames reconstructed", "no unrelated changes"],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Remove five exact false detections confirmed by independent visual review."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v250"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v251"

TARGETS = [
    {
        "video": "hust_001",
        "frame": 64,
        "class": "person",
        "track_id": 3048,
        "conf": 0.4648,
        "xyxy": [36.9, 477.5, 72.8, 518.5],
    },
    {
        "video": "huce_002",
        "frame": 953,
        "class": "motorcycle",
        "track_id": 17191,
        "conf": 0.7534,
        "xyxy": [990.0, 825.0, 1012.0, 895.0],
    },
    {
        "video": "huce_002",
        "frame": 955,
        "class": "motorcycle",
        "track_id": 17191,
        "conf": 0.7266,
        "xyxy": [991.0, 822.0, 1013.0, 892.0],
    },
    {
        "video": "huce_002",
        "frame": 956,
        "class": "motorcycle",
        "track_id": 17191,
        "conf": 0.4844,
        "xyxy": [993.0, 820.0, 1015.0, 892.0],
    },
    {
        "video": "huce_002",
        "frame": 957,
        "class": "motorcycle",
        "track_id": 17191,
        "conf": 0.5176,
        "xyxy": [992.0, 819.0, 1014.0, 891.0],
    },
]
EXPECTED_FRAMES = 26667
EXPECTED_INPUT_BOXES = 2162077


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_review_evidence():
    short_dir = GAP / "short_track_noise_review_v250_batch1"
    short_primary = read_json(short_dir / "review_outcomes_agent01.json")
    short_cross = read_json(short_dir / "crosscheck_agent02_id3048.json")
    candidate = next(x for x in short_primary["candidates"] if int(x.get("index", -1)) == 23)
    if (candidate.get("video"), candidate.get("class"), int(candidate.get("track_id", -1)), candidate.get("decision")) != (
        "hust_001", "person", 3048, "REMOVE"
    ):
        raise AssertionError("Primary short-track review does not confirm HUST001 person ID3048")
    exact_short = candidate.get("rows", [])
    if exact_short != [{"frame": 64, "xyxy": [36.9, 477.5, 72.8, 518.5], "conf": 0.4648}]:
        raise AssertionError("Primary short-track fingerprint changed")
    cross_fp = short_cross.get("fingerprints", [])
    if short_cross.get("verdict") != "REMOVE" or short_cross.get("labels_edited") is not False:
        raise AssertionError("Independent short-track cross-check is not a read-only REMOVE")
    if len(cross_fp) != 1 or cross_fp[0] != {
        "video": "hust_001", "frame": 64, "class": "person", "track_id": 3048,
        "conf": 0.4648, "xyxy": [36.9, 477.5, 72.8, 518.5],
    }:
        raise AssertionError("Independent short-track fingerprint changed")

    moto_dir = GAP / "motorcycle_on_person_review_v250_batch1"
    moto_primary = read_json(moto_dir / "review_outcomes_agent03_01_20.json")
    moto_cross = read_json(moto_dir / "crosscheck_agent01_id17191.json")
    moto = next(x for x in moto_primary["outcomes"] if int(x.get("index", -1)) == 16)
    if (moto.get("video"), moto.get("class"), int(moto.get("track_id", -1)), moto.get("decision")) != (
        "huce_002", "motorcycle", 17191, "REMOVE"
    ):
        raise AssertionError("Primary motorcycle-on-person review does not confirm HUCE002 ID17191")
    if moto_cross.get("verdict") != "REMOVE" or moto_cross.get("labels_edited") is not False:
        raise AssertionError("Independent motorcycle cross-check is not a read-only REMOVE")
    expected = [
        {"frame": r["frame"], "xyxy": r["xyxy"], "conf": r["conf"]}
        for r in TARGETS if r["video"] == "huce_002"
    ]
    cross_rows = moto_cross.get("rows_to_remove", [])
    if cross_rows != expected:
        raise AssertionError("Independent motorcycle fingerprints changed")
    primary_rows = [
        {"frame": r["frame"], "xyxy": r["xyxy"], "conf": r["conf"]}
        for r in moto.get("row_fingerprints", [])
    ]
    if primary_rows != expected:
        raise AssertionError("Primary motorcycle fingerprints changed")


def fingerprint(row):
    return (row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    validate_review_evidence()
    source_integrity = read_json(SOURCE / "integrity_audit.json")
    if source_integrity.get("status") != "passed" or source_integrity.get("version") != 250:
        raise AssertionError("V250 source integrity must pass")

    targets_by_frame = {}
    for target in TARGETS:
        targets_by_frame.setdefault((target["video"], target["frame"]), []).append(target)
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 video files, got {len(files)}")

    observed = {key: [] for key in targets_by_frame}
    input_boxes = 0
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                record = json.loads(line)
                if path.stem != record.get("video") and record.get("video") not in (None, path.stem):
                    raise AssertionError(f"Unexpected video metadata at {path.stem}:{frame}")
                input_boxes += len(record["detections"])
                key = (path.stem, frame)
                if key in observed:
                    observed[key] = [row for row in record["detections"] if fingerprint(row) in {
                        (target["class"], target["track_id"], tuple(target["xyxy"]), target["conf"])
                        for target in targets_by_frame[key]
                    }]
                for row in record["detections"]:
                    if path.stem == "hust_001" and row.get("rider_vehicle_track_id") == 3048:
                        raise AssertionError("HUST001 person ID3048 has a foreign-key reference")
                    if path.stem == "huce_002" and (
                        row.get("rider_vehicle_track_id") == 17191 or row.get("bicycle_rider_track_id") == 17191
                    ):
                        raise AssertionError("HUCE002 motorcycle ID17191 has a foreign-key reference")
    if input_boxes != EXPECTED_INPUT_BOXES:
        raise AssertionError(f"V250 box count changed: {input_boxes}")
    for key, expected_rows in targets_by_frame.items():
        actual = observed[key]
        expected_fps = [
            (target["class"], target["track_id"], tuple(target["xyxy"]), target["conf"])
            for target in expected_rows
        ]
        if [fingerprint(row) for row in actual] != expected_fps:
            raise AssertionError(f"Exact source rows differ at {key}: {actual}")

    OUTPUT.mkdir(parents=True)
    frames = output_boxes = 0
    removed = []
    for path in files:
        with path.open(encoding="utf-8") as source, (OUTPUT / path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as output:
            for frame, line in enumerate(source):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {path.stem}:{frame}")
                updated = copy.deepcopy(record)
                for target in targets_by_frame.get((path.stem, frame), []):
                    target_fp = (target["class"], target["track_id"], tuple(target["xyxy"]), target["conf"])
                    matches = [row for row in updated["detections"] if fingerprint(row) == target_fp]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected one exact target row at {path.stem}:{frame}")
                    updated["detections"].remove(matches[0])
                    removed.append({"video": path.stem, "frame": frame, "row": matches[0]})
                output.write(
                    json.dumps(updated, ensure_ascii=False, separators=(",", ":")) + "\n"
                    if updated != record else line
                )
                output_boxes += len(updated["detections"])
                frames += 1

    if (frames, output_boxes, len(removed)) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES - len(TARGETS), len(TARGETS)):
        raise AssertionError({"frames": frames, "output_boxes": output_boxes, "removed": len(removed)})

    reconstructed = 0
    exact_targets = {
        (target["video"], target["frame"], target["class"], target["track_id"], tuple(target["xyxy"]), target["conf"])
        for target in TARGETS
    }
    for path in files:
        with path.open(encoding="utf-8") as before, (OUTPUT / path.name).open(encoding="utf-8") as after:
            for frame, (before_line, after_line) in enumerate(zip(before, after)):
                old = json.loads(before_line)
                expected = copy.deepcopy(old)
                expected["detections"] = [row for row in expected["detections"] if not (
                    (path.stem, frame, row.get("class"), row.get("track_id"), tuple(row.get("xyxy", [])), row.get("conf"))
                    in exact_targets
                )]
                if expected != json.loads(after_line):
                    raise AssertionError(f"Unexpected edit at {path.stem}:{frame}")
                reconstructed += 1
    if reconstructed != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {reconstructed} frames")

    decision_path = GAP / "false_short_track_decision_v251.json"
    decision_path.write_text(json.dumps({
        "target_version": 251,
        "source_version": 250,
        "removed_rows": removed,
        "review_files": [
            "review/tracker_all13/gap_redetection_review/short_track_noise_review_v250_batch1/review_outcomes_agent01.json",
            "review/tracker_all13/gap_redetection_review/short_track_noise_review_v250_batch1/crosscheck_agent02_id3048.json",
            "review/tracker_all13/gap_redetection_review/motorcycle_on_person_review_v250_batch1/review_outcomes_agent03_01_20.json",
            "review/tracker_all13/gap_redetection_review/motorcycle_on_person_review_v250_batch1/crosscheck_agent01_id17191.json",
        ],
        "evidence": [
            "HUST001 person ID3048 at f64 is a fixed dark background structure, confirmed independently across f62-f66.",
            "HUCE002 motorcycle ID17191 at f953 and f955-f957 follows a walking pedestrian; no motorcycle body/wheels are within the boxes, confirmed independently.",
        ],
        "status": "Only the five exact cross-checked false-positive rows above were removed; ambiguous candidates remain unchanged.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 251, "parent_version": 250,
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                   "output_boxes": output_boxes, "removed_rows": len(removed)},
        "independent_reconstruction": {"status": "passed", "frames_checked": reconstructed,
                                       "exact_removed_fingerprints": len(exact_targets)},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V250 integrity passed", "two independent reviewers agree on each deletion",
                   "all 26,667 frames reconstructed", "no unrelated metadata or detection changes"],
        "notes": "Conservative pseudo-label cleanup; output remains unapproved pseudo-labels, not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

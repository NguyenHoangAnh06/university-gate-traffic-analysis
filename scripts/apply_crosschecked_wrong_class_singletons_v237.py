"""Remove two independently reviewed wrong-class motorcycle singleton boxes from V236."""

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v236"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v237"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v236_batch1"
CROSSCHECK = BATCH / "crosscheck_agent02_agent01_removals.json"
EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_160
REMOVE_ROWS = {
    ("hust_001", 402): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.5391, "xyxy": [987.0, 584.0, 1011.0, 624.0], "track_id": 6031},
    ("hust_003", 1493): {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.5137, "xyxy": [1212.0, 449.5, 1240.0, 494.5], "track_id": 17143},
}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "passed" or audit.get("version") != 236:
        raise AssertionError("V236 source integrity must pass")
    candidates = json.loads((BATCH / "review_candidates.json").read_text(encoding="utf-8"))
    if len(candidates) != 40:
        raise AssertionError(f"Expected 40 V236 candidates, got {len(candidates)}")
    doc1 = json.loads((BATCH / "review_outcomes_agent01.json").read_text(encoding="utf-8-sig"))
    doc2 = json.loads((BATCH / "review_outcomes_agent02.json").read_text(encoding="utf-8-sig"))
    outcomes1, outcomes2 = doc1.get("outcomes", []), doc2.get("outcomes", [])
    if {int(x["index"]) for x in outcomes1} != set(range(1, 21)):
        raise AssertionError("Agent01 must cover candidates 1-20")
    if {int(x["index"]) for x in outcomes2} != set(range(21, 41)):
        raise AssertionError("Agent02 must cover candidates 21-40")
    removes1 = {int(x["index"]) for x in outcomes1 if x.get("verdict", x.get("decision")) == "REMOVE"}
    removes2 = {int(x["index"]) for x in outcomes2 if x.get("verdict", x.get("decision")) == "REMOVE"}
    if removes1 != {4, 6} or removes2:
        raise AssertionError({"agent01_removes": removes1, "agent02_removes": removes2})
    cross = json.loads(CROSSCHECK.read_text(encoding="utf-8-sig"))
    cross_outcomes = cross.get("outcomes", [])
    if len(cross_outcomes) != 2 or any(not x.get("verdict", "").startswith("REMOVE") for x in cross_outcomes):
        raise AssertionError("Both primary proposals must have independent visual REMOVE cross-checks")
    cross_keys = {(x["video"], int(x["frame"]), int(x["track_id"])) for x in cross_outcomes}
    if cross_keys != {("hust_001", 402, 6031), ("hust_003", 1493, 17143)}:
        raise AssertionError(f"Unexpected cross-checked rows: {cross_keys}")

    videos = sorted(SOURCE.glob("*.jsonl"))
    if len(videos) != 13:
        raise AssertionError(f"Expected 13 video files, got {len(videos)}")
    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = 0
    removed = []
    for source_path in videos:
        video = source_path.stem
        with source_path.open(encoding="utf-8") as src, (OUTPUT / source_path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame {video}:{frame_index}")
                rows = record["detections"]
                input_boxes += len(rows)
                expected = REMOVE_ROWS.get((video, frame_index))
                if expected is not None:
                    hits = [row for row in rows if row == expected]
                    if len(hits) != 1:
                        raise AssertionError(f"Expected one exact wrong-class row at {video}:{frame_index}, got {len(hits)}")
                    rows = [row for row in rows if row is not hits[0]]
                    removed.append({"video": video, "frame": frame_index, **expected})
                    record["detections"] = rows
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                output_boxes += len(rows)
                frames += 1
    if (frames, input_boxes, output_boxes) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - len(REMOVE_ROWS)):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes})
    if {(x["video"], x["frame"]) for x in removed} != set(REMOVE_ROWS):
        raise AssertionError("Incomplete exact removal set")

    checked_frames = changed_frames = 0
    for before_path in videos:
        with before_path.open("rb") as before_stream, (OUTPUT / before_path.name).open("rb") as after_stream:
            for frame_index, (before_line, after_line) in enumerate(zip(before_stream, after_stream)):
                if before_line != after_line:
                    changed_frames += 1
                    expected = REMOVE_ROWS.get((before_path.stem, frame_index))
                    if expected is None:
                        raise AssertionError(f"Unexpected changed frame {before_path.stem}:{frame_index}")
                    before, after = json.loads(before_line), json.loads(after_line)
                    expected_rows = list(before["detections"])
                    expected_rows.remove(expected)
                    if expected_rows != after["detections"]:
                        raise AssertionError(f"Unexpected edit at {before_path.stem}:{frame_index}")
                checked_frames += 1
    if checked_frames != EXPECTED_FRAMES or changed_frames != len(REMOVE_ROWS):
        raise AssertionError({"checked_frames": checked_frames, "changed_frames": changed_frames})

    decision = {
        "target_version": 237,
        "source_version": 236,
        "reviewed_version": 236,
        "reviewed_tracklets": 40,
        "outcomes": {"keep": 31, "hold": 7, "remove": 2},
        "labels_edited": False,
        "removed_rows": removed,
        "cases": [
            {"video": "hust_001", "class": "motorcycle", "track_id": 6031, "frame": 402,
             "evidence": "Two reviewers confirmed the motorcycle box overlaps a crossing pedestrian; separate motorcycle ID2947 is immediately left. Remove only the wrong-class motorcycle row; retain the person and motorcycle labels."},
            {"video": "hust_003", "class": "motorcycle", "track_id": 17143, "frame": 1493,
             "evidence": "Two reviewers confirmed the motorcycle box almost exactly overlays person ID39888 at f1493; the same pedestrian persists across f1491–1495. Remove only the wrong-class motorcycle row; retain the person box."},
        ],
        "review_files": [str((BATCH / name).relative_to(PROJECT)) for name in (
            "review_outcomes_agent01.json", "review_outcomes_agent02.json", "crosscheck_agent02_agent01_removals.json")],
        "integrity": "Only the two exact, independently cross-checked motorcycle rows were removed. All other detections, IDs, and metadata were preserved.",
    }
    decision_path = GAP / "false_short_tracks_decision_v237.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 237, "parent_version": 236,
        "repair": "remove_two_cross_checked_motorcycle_on_pedestrian_singletons",
        "counts": {"videos": len(videos), "frames": frames, "input_boxes": input_boxes,
                   "output_boxes": output_boxes, "removed_rows": len(removed)},
        "removed_rows": removed,
        "independent_reconstruction": {"status": "passed", "frames_checked": checked_frames,
                                       "changed_frames_checked": changed_frames},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V236 integrity passed", "all 40 candidate outcomes reconciled", "both proposals independently cross-checked",
                   "only exact two rows removed", "all 26,667 frames independently reconstructed"],
        "notes": "Conservative pseudo-label cleanup; not ground truth. Ambiguous singletons remain unchanged.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

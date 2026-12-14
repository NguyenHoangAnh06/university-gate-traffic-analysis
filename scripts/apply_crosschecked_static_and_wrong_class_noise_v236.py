"""Remove two fully cross-checked false short tracks from V235."""

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v235"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v236"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v234_batch1"
CROSSCHECK = BATCH / "crosscheck_agent02_v234_removals.json"
EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_165
VIDEO = "hust_001"
REMOVE_ROWS = {
    1374: {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.3433, "xyxy": [892.0, 554.0, 914.0, 598.0], "track_id": 20971},
    1375: {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.2323, "xyxy": [892.5, 553.5, 914.5, 598.5], "track_id": 20971},
    1376: {"class": "motorcycle", "raw_label": "motorcycle", "conf": 0.2366, "xyxy": [893.0, 553.5, 915.0, 598.5], "track_id": 20971},
    369: {"class": "person", "raw_label": "person", "conf": 0.3149, "xyxy": [404.8, 456.5, 439.8, 516.5], "track_id": 13848, "role_review": "pedestrian_or_rider"},
    425: {"class": "person", "raw_label": "person", "conf": 0.2893, "xyxy": [410.0, 454.5, 445.0, 516.5], "track_id": 13848, "role_review": "pedestrian_or_rider"},
}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 235:
        raise AssertionError("V235 source integrity must pass")
    candidates = json.loads((BATCH / "review_candidates.json").read_text(encoding="utf-8"))
    if len(candidates) != 40:
        raise AssertionError(f"Expected 40 V234 sparse candidates, got {len(candidates)}")
    doc1 = json.loads((BATCH / "review_outcomes_agent01.json").read_text(encoding="utf-8-sig"))
    doc2 = json.loads((BATCH / "review_outcomes_agent02.json").read_text(encoding="utf-8-sig"))
    outcomes1 = doc1.get("candidates", [])
    outcomes2 = doc2.get("candidates", [])
    if {int(x["index"]) for x in outcomes1} != set(range(1, 21)):
        raise AssertionError("Agent01 must cover V234 candidates 1-20")
    if {int(x["index"]) for x in outcomes2} != set(range(21, 41)):
        raise AssertionError("Agent02 must cover V234 candidates 21-40")
    removes1 = {int(x["index"]) for x in outcomes1 if x.get("verdict") == "REMOVE"}
    removes2 = {int(x["index"]) for x in outcomes2 if x.get("decision", x.get("verdict")) == "REMOVE"}
    if removes1 != {4, 17} or removes2:
        raise AssertionError({"agent01_removes": removes1, "agent02_removes": removes2})
    cross = json.loads(CROSSCHECK.read_text(encoding="utf-8-sig"))
    cross_cases = {int(x["index"]): x for x in cross.get("cases", [])}
    if set(cross_cases) != {4, 17} or any(x.get("decision") != "REMOVE" for x in cross_cases.values()):
        raise AssertionError("Two proposed removals must both have independent REMOVE cross-checks")

    videos = sorted(SOURCE.glob("*.jsonl"))
    if len(videos) != 13:
        raise AssertionError(f"Expected 13 video labels, got {len(videos)}")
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
                expected = REMOVE_ROWS.get(frame_index) if video == VIDEO else None
                if expected is not None:
                    hits = [row for row in rows if row == expected]
                    if len(hits) != 1:
                        raise AssertionError(f"Expected one exact cross-checked row at {video}:{frame_index}, got {len(hits)}")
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
    if {x["frame"] for x in removed} != set(REMOVE_ROWS):
        raise AssertionError("Incomplete exact reviewed removal set")

    checked_frames = changed_frames = 0
    for before_path in videos:
        with before_path.open("rb") as before_stream, (OUTPUT / before_path.name).open("rb") as after_stream:
            for frame_index, (before_line, after_line) in enumerate(zip(before_stream, after_stream)):
                if before_line != after_line:
                    changed_frames += 1
                    if before_path.stem != VIDEO or frame_index not in REMOVE_ROWS:
                        raise AssertionError(f"Unexpected changed frame {before_path.stem}:{frame_index}")
                    before, after = json.loads(before_line), json.loads(after_line)
                    expected_rows = list(before["detections"])
                    expected_rows.remove(REMOVE_ROWS[frame_index])
                    if expected_rows != after["detections"]:
                        raise AssertionError(f"Unexpected edit at {VIDEO}:{frame_index}")
                checked_frames += 1
    if checked_frames != EXPECTED_FRAMES or changed_frames != len(REMOVE_ROWS):
        raise AssertionError({"checked_frames": checked_frames, "changed_frames": changed_frames})

    decision = {
        "target_version": 236,
        "source_version": 235,
        "reviewed_source_version": 234,
        "reviewed_candidates": 40,
        "outcomes": {"agent01_keep_or_hold": 18, "agent01_remove": 2, "agent02_keep": 16, "agent02_hold": 4, "agent02_remove": 0},
        "independently_cross_checked_removals": 2,
        "labels_edited": False,
        "removed_tracks": [
            {"video": VIDEO, "class": "motorcycle", "track_id": 20971,
             "frames": [1374, 1375, 1376], "rows": [x for x in removed if x["track_id"] == 20971],
             "evidence": "Two reviewers agree the box is on a person-shaped body at the crossing, not a motorcycle. Rationale differs on whether the person-like form is static; removal is based on the clear class mismatch, not the static-fixture interpretation."},
            {"video": VIDEO, "class": "person", "track_id": 13848,
             "frames": [369, 425], "rows": [x for x in removed if x["track_id"] == 13848],
             "evidence": "Two reviewers confirm the box is repeatedly on the same fixed reflective dome/lamp on the kiosk roof; no human body or movement is inside the box."}
        ],
        "reviewer_files": [
            str((BATCH / "review_outcomes_agent01.json").relative_to(PROJECT)),
            str((BATCH / "review_outcomes_agent02.json").relative_to(PROJECT)),
            str(CROSSCHECK.relative_to(PROJECT)),
        ],
        "integrity": "Only five exact detections were removed after independent visual cross-check. Every other frame is byte-identical; all changed frames reconstruct exactly.",
    }
    (GAP / "false_short_tracks_decision_v236.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit = {
        "status": "passed", "version": 236, "parent_version": 235,
        "repair": "remove_two_independently_cross_checked_short_false_tracks",
        "counts": {"videos": len(videos), "frames": frames, "input_boxes": input_boxes,
                   "output_boxes": output_boxes, "removed_rows": len(removed)},
        "removed_rows": removed,
        "independent_reconstruction": {"status": "passed", "frames_checked": checked_frames,
                                       "changed_frames_checked": changed_frames},
        "decision_file": str((GAP / "false_short_tracks_decision_v236.json").relative_to(PROJECT)),
        "checks": ["V235 integrity passed", "40 candidate outcomes reconciled", "both proposed tracks independently cross-checked",
                   "only exact five rows removed", "all 26,667 frames independently reconstructed"],
        "notes": "Pseudo-label cleanup, not ground truth. All ambiguous candidates remain unchanged.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

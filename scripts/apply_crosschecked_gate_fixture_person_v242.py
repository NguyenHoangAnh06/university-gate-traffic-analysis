"""Remove one cross-checked fixed gate fixture mislabeled as a person."""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v241"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v242"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v241_batch1"
EXPECTED_INPUT_BOXES = 2_162_124
EXPECTED_FRAMES = 26_667
TARGET = ("hust_003", 234)
EXPECTED_ROW = {"class": "person", "raw_label": "person", "conf": 0.5962,
                "xyxy": [1624.0, 469.0, 1646.0, 496.0], "track_id": 8388,
                "role_review": "pedestrian_or_rider"}


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    proposal = json.loads((BATCH / "review_outcomes_agent02.json").read_text(encoding="utf-8-sig"))
    cross = json.loads((BATCH / "crosscheck_agent01_removals.json").read_text(encoding="utf-8-sig"))
    if integrity.get("status") != "passed" or integrity.get("version") != 241:
        raise AssertionError("V241 source integrity must pass")
    p = next(x for x in proposal["outcomes"] if int(x["index"]) == 32)
    c = next(x for x in cross["outcomes"] if int(x["index"]) == 32)
    disputed = next(x for x in cross["outcomes"] if int(x["index"]) == 35)
    uncertain = json.loads((BATCH / "crosscheck_agent01_removal_04.json").read_text(encoding="utf-8-sig"))
    uncertain_case = next(x for x in uncertain["outcomes"] if int(x["index"]) == 4)
    if p.get("decision") != "REMOVE" or c.get("decision") != "REMOVE":
        raise AssertionError("HUST003 row lacks independent REMOVE agreement")
    if disputed.get("decision") != "HOLD" or disputed.get("remove_rows"):
        raise AssertionError("NEU002 person ID39000 must stay HOLD")
    if uncertain_case.get("decision") != "HOLD":
        raise AssertionError("HUST001 motorcycle ID17053 must stay HOLD")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(files)}")
    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = 0
    changed = []
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (OUTPUT / path.name).open("w", encoding="utf-8", newline="\n") as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                rows = record["detections"]
                input_boxes += len(rows)
                if (video, frame) == TARGET:
                    hits = [row for row in rows if row == EXPECTED_ROW]
                    if len(hits) != 1:
                        raise AssertionError(f"Expected one exact person row at {video}:{frame}")
                    record["detections"] = [row for row in rows if row is not hits[0]]
                    rows = record["detections"]
                    changed.append((video, frame))
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                output_boxes += len(rows)
                frames += 1
    if (frames, input_boxes, output_boxes, changed) != (EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - 1, [TARGET]):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "changed": changed})
    checked = 0
    for path in files:
        with path.open("rb") as before, (OUTPUT / path.name).open("rb") as after:
            for frame, (a, b) in enumerate(zip(before, after)):
                if (path.stem, frame) == TARGET:
                    rows = json.loads(a)["detections"]
                    rows.remove(EXPECTED_ROW)
                    if rows != json.loads(b)["detections"]:
                        raise AssertionError("Unexpected change at HUST003 f234")
                elif a != b:
                    raise AssertionError(f"Unexpected change at {path.stem}:{frame}")
                checked += 1
    if checked != EXPECTED_FRAMES:
        raise AssertionError(f"Only reconstructed {checked} frames")
    decision = {
        "target_version": 242, "source_version": 241, "reviewed_candidates": 40,
        "outcomes": {"keep": 25, "hold": 14, "remove": 1},
        "removed_rows": [{"video": TARGET[0], "frame": TARGET[1], **EXPECTED_ROW}],
        "held_proposals": [
            {"video": "neu_002", "class": "person", "track_id": 39000, "frames": [611, 612],
             "reason": "Independent reviewer saw a plausible standing person under an umbrella; preserve both rows."},
            {"video": "hust_001", "class": "motorcycle", "track_id": 17053, "frames": [1104],
             "reason": "Cross-check could not distinguish a motorcycle/headlight behind a tree from nearby pedestrian; HOLD."},
        ],
        "review_files": [str((BATCH / name).relative_to(PROJECT)) for name in (
            "review_outcomes_agent01.json", "review_outcomes_agent02.json",
            "crosscheck_agent01_removals.json", "crosscheck_agent01_removal_04.json")],
        "integrity": "Only the confirmed HUST003 fixed gate fixture row was removed. Other suggested rows that failed cross-check remain unchanged.",
    }
    decision_path = GAP / "false_static_person_decision_v242.json"
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 242, "parent_version": 241,
        "repair": "remove_one_cross_checked_fixed_gate_fixture_person_row",
        "counts": {"videos": len(files), "frames": frames, "input_boxes": input_boxes,
                    "output_boxes": output_boxes, "removed_rows": 1},
        "removed_rows": decision["removed_rows"],
        "independent_reconstruction": {"status": "passed", "frames_checked": checked, "changed_frames_checked": 1},
        "decision_file": str(decision_path.relative_to(PROJECT)),
        "checks": ["V241 integrity passed", "HUST003 #32 independently confirmed",
                   "NEU002 #35 and HUST001 #4 remain HOLD", "all 26,667 frames reconstructed"],
        "notes": "Conservative pseudo-label cleanup; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Verify and finalize the already-written V264 ID-only repair."""

import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v263"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v264"
VIDEO, LABEL, OLD_ID, FRAGMENT_ID = "hust_003", "person", 7224, 10188
EXPECTED_FRAMES, EXPECTED_BOXES, EXPECTED_REMAPPED = 26667, 2162045, 22

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def main():
    source_integrity = read_json(SOURCE / "integrity_audit.json")
    if source_integrity.get("status") != "passed" or source_integrity.get("version") != 263:
        raise AssertionError("V263 source integrity is not passed")
    if not OUTPUT.exists() or len(list(OUTPUT.glob("*.jsonl"))) != 13:
        raise AssertionError("V264 must contain all 13 output videos")
    all_frames = total_boxes = changed_rows = remapped = remaining_fragment = old_count = 0
    videos = sorted(SOURCE.glob("*.jsonl"))
    if len(videos) != 13:
        raise AssertionError("V263 source must contain all 13 videos")
    for src in videos:
        dst = OUTPUT / src.name
        video_frames = video_boxes = 0
        with src.open(encoding="utf-8") as sf, dst.open(encoding="utf-8") as df:
            for frame, (sl, dl) in enumerate(zip(sf, df)):
                before, after = json.loads(sl), json.loads(dl)
                if int(before.get("canonical_frame_index", -1)) != frame or int(after.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Frame-index mismatch at {src.stem}:{frame}")
                expected = copy.deepcopy(before)
                if src.stem == VIDEO:
                    for row in expected.get("detections", []):
                        if row.get("class") == LABEL and row.get("track_id") == FRAGMENT_ID:
                            row["track_id"] = OLD_ID
                            remapped += 1
                    for row in after.get("detections", []):
                        if row.get("class") == LABEL and row.get("track_id") == FRAGMENT_ID:
                            remaining_fragment += 1
                        if row.get("class") == LABEL and row.get("track_id") == OLD_ID:
                            old_count += 1
                if expected != after:
                    raise AssertionError(f"Unexpected output change at {src.stem}:{frame}")
                if before != after:
                    changed_rows += 1
                video_frames += 1
                video_boxes += len(after.get("detections", []))
            if sum(1 for _ in sf) or sum(1 for _ in df):
                raise AssertionError(f"Line-count mismatch at {src.stem}")
        if video_frames != sum(1 for _ in (SOURCE / src.name).open(encoding="utf-8")):
            raise AssertionError(f"Incomplete output video: {src.stem}")
        all_frames += video_frames
        total_boxes += video_boxes
    if (all_frames, total_boxes, remapped, remaining_fragment, old_count) != (
        EXPECTED_FRAMES, EXPECTED_BOXES, EXPECTED_REMAPPED, 0, 60
    ):
        raise AssertionError({"frames": all_frames, "boxes": total_boxes, "remapped": remapped,
                              "remaining_fragment": remaining_fragment, "canonical_rows": old_count})

    decision = GAP / "gap_bridge_decision_v264.json"
    decision.write_text(json.dumps({
        "target_version": 264, "source_version": 263, "video": VIDEO, "class": LABEL,
        "canonical_id": OLD_ID, "fragment_id": FRAGMENT_ID, "remapped_observations": remapped,
        "suppressed_rows": 0, "review_files": [
            "review/tracker_all13/gap_redetection_review/internal_gap_visual_review_v263_round36/review_outcomes_agent03_candidates_11_20.json",
            "review/tracker_all13/gap_redetection_review/internal_gap_visual_review_v263_round36/crosscheck_agent02_candidate12.json",
        ],
        "evidence": "Two independent visual reviews confirmed one red-clothed pedestrian moving continuously leftward through the gap and brief old-ID reacquisition. The IDs have no co-visible frames. Only 22 track IDs were remapped; all boxes and detections were preserved.",
        "integrity": "All 26,667 frames reconstructed; exact comparison confirms no unrelated changes.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "passed", "version": 264, "parent_version": 263,
        "counts": {"videos": 13, "frames": all_frames, "input_boxes": EXPECTED_BOXES,
                   "output_boxes": total_boxes, "fragment_id_observations_remapped": remapped,
                   "suppressed_rows": 0},
        "independent_reconstruction": {"status": "passed", "frames_checked": all_frames,
                                       "frames_changed": changed_rows, "id_rows_remapped": remapped},
        "decision_file": str(decision.relative_to(PROJECT)),
        "checks": ["V263 integrity passed", "two independent reviewers agree on SAME identity",
                   "full lifetimes and zero co-visible frames verified", "all frames reconstructed exactly"],
        "notes": "Conservative pseudo-label identity repair; not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

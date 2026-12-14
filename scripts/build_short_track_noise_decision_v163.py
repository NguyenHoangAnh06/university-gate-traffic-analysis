"""Build the exact V163 removal confirmed in V162 visual review."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v161"
BASE = ROOT / "gap_redetection_review"
OUT = BASE / "short_track_noise_decision_v163.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    video, track_id, expected_frames = "ptit_001", 7662, [653]
    reason = "The person box is on a fixed storefront sign/detail; no human silhouette is visible inside it."
    suppressions, seen = [], []
    with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as handle:
        for frame, line in enumerate(handle):
            record = json.loads(line)
            if int(record["canonical_frame_index"]) != frame:
                raise AssertionError(f"Noncanonical frame {video}:{frame}")
            for row in record["detections"]:
                if row.get("track_id") == track_id:
                    if row.get("class") != "person":
                        raise AssertionError(f"Unexpected class at {video}:{frame}:{track_id}")
                    seen.append(frame)
                    suppressions.append({
                        "video": video, "frame": frame, "class": "person", "track_id": track_id,
                        "exact_xyxy": row["xyxy"], "reason": reason,
                    })
    if seen != expected_frames or len(suppressions) != 1:
        raise AssertionError(f"Expected one box at {expected_frames}, found {seen}")

    decision = {
        "source_version": 161, "target_version": 163,
        "method": "Risk-rank 1–5-box tracklets, inspect original frames and enlarged crops, check temporal context, remove only clear fixed-background false positives.",
        "review_batch": "short_track_noise_review_v162_batch1",
        "reviewed_tracks": [{
            "video": video, "track_id": track_id, "class": "person", "frames": seen,
            "removed_boxes": 1, "verdict": "CLEAR_FALSE_POSITIVE", "evidence": reason,
            "review_image": "short_track_noise_review_v162_batch1/focus_tracks/track_04_ptit_001_id7662.jpg",
        }],
        "reviewed_suppressions": suppressions,
        "expected_removed_rows": 1,
        "expected_input_box_count": 2164250,
        "expected_output_box_count": 2164249,
        "expected_changed_video_frame_pairs": 1,
        "held_candidates": [
            {"video": "hust_003", "track_id": 47748, "reason": "Likely a real pedestrian with ID fragmentation; nearly same-position person boxes continue under ID 47730 in adjacent frames."},
            {"video": "ptit_002", "track_id": 13099, "reason": "Small parked-motorcycle-like object is visible in both source frames; uncertain, retained."},
            {"video": "ptit_001", "track_id": 1214, "reason": "Tiny traffic object cannot be confidently separated from a true distant vehicle; retained pending stronger evidence."},
            {"video": "ptit_002", "track_id": 4208, "reason": "Tiny traffic object cannot be confidently separated from a true distant vehicle; retained pending stronger evidence."},
            {"video": "huce_003", "track_id": 69, "reason": "Real bus with incomplete/oversized boxes; localization issue, not background noise."},
        ],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "removed_rows": 1}, indent=2))


if __name__ == "__main__":
    main()

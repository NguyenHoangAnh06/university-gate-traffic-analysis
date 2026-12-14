"""Build exact V159 suppression for a person false positive on a van tail lamp."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v157"
OUT = ROOT / "gap_redetection_review" / "short_track_noise_decision_v159.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    video, track_id, expected_frames = "hust_002", 5106, [359, 360]
    reason = (
        "Both person boxes fall on the red rear lamp/reflector at the back of a black van; "
        "the crop shows no person silhouette inside the boxes."
    )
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
    if seen != expected_frames:
        raise AssertionError(f"Expected frames {expected_frames}, found {seen}")
    decision = {
        "source_version": 157, "target_version": 159,
        "method": "Risk-rank 1-5-box tracks, inspect source and enlarged crops, and remove only clearly fixed-object false positives.",
        "review_batch": "short_track_noise_review_v158_batch1",
        "reviewed_tracks": [{
            "video": video, "track_id": track_id, "class": "person", "frames": seen,
            "removed_boxes": len(suppressions), "verdict": "CLEAR_FALSE_POSITIVE", "evidence": reason,
            "review_image": "short_track_noise_review_v158_batch1/detail_14_hust_002_id5106.jpg",
        }],
        "reviewed_suppressions": suppressions,
        "expected_removed_rows": len(suppressions),
        "expected_input_box_count": 2164255,
        "expected_output_box_count": 2164255 - len(suppressions),
        "expected_changed_video_frame_pairs": len(set((x["video"], x["frame"]) for x in suppressions)),
        "held_candidates": [
            {"video": "vutm_001", "track_id": 706, "reason": "Crop shows a real vehicle behind an overpass pillar; retain."},
            {"video": "huce_001", "track_id": 1015, "reason": "Motorcycle partly occluded by roadside structures; retain as uncertain."},
            {"video": "ptit_002", "track_id": 926, "reason": "Tiny car box overlaps a plausible road vehicle; retain for localization review."},
        ],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "removed_rows": len(suppressions),
                      "changed_video_frame_pairs": decision["expected_changed_video_frame_pairs"]}, indent=2))


if __name__ == "__main__":
    main()

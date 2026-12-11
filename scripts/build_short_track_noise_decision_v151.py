"""Build V151 removals for short tracklets visually confirmed on fixed background."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v150"
OUT = ROOT / "gap_redetection_review" / "short_track_noise_decision_v151.json"
REVIEW_DIR = ROOT / "gap_redetection_review" / "short_track_noise_review_v145_batch3"

# Only detections whose full source context clearly shows a fixed roadside
# structure/sign instead of a person or vehicle are eligible for removal.
APPROVED = {
    ("hust_003", 4908): {"class": "person", "frames": [149, 150],
        "evidence": "Both adjacent frames place the person box on the same blank fixed wall/column; no person silhouette is inside the box."},
    ("ptit_002", 893): {"class": "bicycle", "frames": [1300, 1301],
        "evidence": "Both adjacent frames place the bicycle box on the same small fixed blue patch at the guard booth; no bicycle frame or wheels are visible."},
}


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    suppressions = []
    tracks = []
    for (video, track_id), approved in APPROVED.items():
        seen = []
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as handle:
            for frame, line in enumerate(handle):
                record = json.loads(line)
                if int(record["canonical_frame_index"]) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                for row in record["detections"]:
                    if row.get("track_id") == track_id:
                        if row.get("class") != approved["class"]:
                            raise AssertionError(f"Unexpected class for {video}:{track_id}:{frame}")
                        seen.append(frame)
                        suppressions.append({
                            "video": video, "frame": frame,
                            "class": row["class"], "track_id": track_id,
                            "exact_xyxy": row["xyxy"],
                            "reason": approved["evidence"],
                        })
        if seen != approved["frames"]:
            raise AssertionError(f"Expected exact track frames {approved['frames']}, got {seen} for {video}:{track_id}")
        tracks.append({"video": video, "track_id": track_id,
            "class": approved["class"], "frames": seen, "removed_boxes": len(seen),
            "verdict": "CLEAR_FALSE_POSITIVE", "evidence": approved["evidence"],
            "review_images": [
                "short_track_noise_review_v150/focused/07_hust_003_id4908_f149.jpg"
                if video == "hust_003" else
                "short_track_noise_review_v150/focused/14_ptit_002_id893_f1300.jpg"
            ]})

    changed = {(x["video"], x["frame"]) for x in suppressions}
    decision = {
        "source_version": 150,
        "target_version": 151,
        "method": "Risk-rank 1-5-box tracks by duration, confidence, and size; review source crops and temporal consistency; suppress only visually confirmed fixed-background false positives.",
        "review_batch": "short_track_noise_review_v145_batch3",
        "reviewed_tracks": tracks,
        "reviewed_suppressions": suppressions,
        "expected_removed_rows": len(suppressions),
        "expected_input_box_count": 2164274,
        "expected_output_box_count": 2164274 - len(suppressions),
        "expected_changed_video_frame_pairs": len(changed),
        "held_candidates": [
            {"video": "huce_002", "track_id": 107, "reason": "Bicycle box overlaps a person-shaped object; likely class error, not confirmed background noise, retain for class review."},
            {"video": "huce_001", "track_id": 40068, "reason": "Single low-light person box partly blends with tree/roadside clutter, retain as uncertain."},
            {"video": "huce_003", "track_id": 22423, "reason": "Legacy V145 candidate track is already absent from V150 after prior cleanup; no additional change needed."},
            {"video": "neu_001", "track_id": 922, "reason": "Legacy V145 candidate track is already absent from V150 after prior cleanup; no additional change needed."},
        ],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "removed_rows": len(suppressions),
        "changed_video_frame_pairs": len(changed), "tracks": tracks}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

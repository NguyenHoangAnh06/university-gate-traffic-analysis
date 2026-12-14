"""Build the exact V154 removal for a visually confirmed giant false truck box."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v153"
OUT = ROOT / "gap_redetection_review" / "short_track_noise_decision_v154.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    video, track_id, expected_frames = "huce_003", 64, [1229, 1230]
    reason = (
        "Both truck boxes span a fixed building facade/staircase and foreground car instead of "
        "outlining one truck; no single truck occupies this region. Remove only the two visually reviewed rows."
    )
    rows = []
    seen = []
    with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as handle:
        for frame, line in enumerate(handle):
            record = json.loads(line)
            if int(record["canonical_frame_index"]) != frame:
                raise AssertionError(f"Noncanonical frame {video}:{frame}")
            for row in record["detections"]:
                if row.get("track_id") == track_id:
                    if row.get("class") != "truck":
                        raise AssertionError(f"Unexpected class at {video}:{frame}:{track_id}")
                    seen.append(frame)
                    rows.append({
                        "video": video, "frame": frame, "class": "truck", "track_id": track_id,
                        "exact_xyxy": row["xyxy"], "reason": reason,
                    })
    if seen != expected_frames:
        raise AssertionError(f"Expected frames {expected_frames}, found {seen}")
    changed = {(row["video"], row["frame"]) for row in rows}
    decision = {
        "source_version": 153,
        "target_version": 154,
        "method": "Risk-rank 1-5-box tracks, inspect source and enlarged crops, remove only visually clear fixed-background false positives; keep ambiguous cases.",
        "review_batch": "short_track_noise_review_v153_batch1",
        "reviewed_tracks": [{
            "video": video, "track_id": track_id, "class": "truck", "frames": seen,
            "removed_boxes": len(rows), "verdict": "CLEAR_FALSE_POSITIVE", "evidence": reason,
            "review_image": "short_track_noise_review_v153_batch1/focus_tracks/track_19_huce_003_id64.jpg",
        }],
        "reviewed_suppressions": rows,
        "expected_removed_rows": len(rows),
        "expected_input_box_count": 2164262,
        "expected_output_box_count": 2164262 - len(rows),
        "expected_changed_video_frame_pairs": len(changed),
        "held_review_candidates": [
            {"video": "hust_003", "track_id": 25980, "reason": "Tiny person box on a bright facade/sign; fixed-background hypothesis is plausible but not clear enough to delete."},
            {"video": "huce_003", "track_id": 32130, "reason": "Tiny person box in a window; appearance ambiguous."},
            {"video": "huce_001", "track_id": 12726, "reason": "Low-light narrow upright shape could be a partly occluded pedestrian."},
        ],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "removed_rows": len(rows), "changed_video_frame_pairs": len(changed)}, indent=2))


if __name__ == "__main__":
    main()

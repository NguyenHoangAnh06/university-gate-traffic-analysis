"""Build exact V165 suppressions for two V164 cross-reviewed false positives."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v163"
OUT = ROOT / "gap_redetection_review" / "short_track_noise_decision_v165.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    targets = [
        ("ptit_002", 3200, "car", [937], "One-frame partial duplicate of the same car tracked continuously by ID3062; independent review found no second car."),
        ("huce_003", 24828, "person", [883], "Person box follows and overlaps car ID1016 with no separate human silhouette; independent review confirms a false positive on the SUV."),
    ]
    suppressions = []
    reviewed = []
    for video, track_id, cls, expected_frames, reason in targets:
        seen = []
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as handle:
            for frame, line in enumerate(handle):
                record = json.loads(line)
                if int(record["canonical_frame_index"]) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                for row in record["detections"]:
                    if row.get("track_id") == track_id:
                        if row.get("class") != cls:
                            raise AssertionError(f"Unexpected class at {video}:{frame}:{track_id}")
                        seen.append(frame)
                        suppressions.append({
                            "video": video, "frame": frame, "class": cls,
                            "track_id": track_id, "exact_xyxy": row["xyxy"], "reason": reason,
                        })
        if seen != expected_frames:
            raise AssertionError(f"Expected {expected_frames} for {video} ID{track_id}, found {seen}")
        reviewed.append({
            "video": video, "track_id": track_id, "class": cls,
            "frames": seen, "removed_boxes": len(seen),
            "verdict": "CLEAR_FALSE_POSITIVE", "evidence": reason,
        })
    decision = {
        "source_version": 163, "target_version": 165,
        "review_batch": "short_track_noise_review_v164_batch1",
        "method": "Risk-rank 1–5-box tracklets, inspect source/crop and temporal context, cross-review ambiguous removals; suppress only exact confirmed duplicate/background boxes.",
        "reviewed_tracks": reviewed, "reviewed_suppressions": suppressions,
        "expected_removed_rows": 2,
        "expected_input_box_count": 2164249,
        "expected_output_box_count": 2164247,
        "expected_changed_video_frame_pairs": 2,
        "held_candidates": [
            {"video": "huce_001", "track_id": 5034, "reason": "Independent review confirms a real person walking behind gate bars; retained."},
            {"video": "ptit_001", "track_id": 3902, "reason": "Real object exiting the image edge after motorcycle ID9757 detections; class/ID switch, not noise."},
        ],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "removed_rows": len(suppressions)}, indent=2))


if __name__ == "__main__":
    main()

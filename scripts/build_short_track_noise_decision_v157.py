"""Build exact V157 suppressions for two visually confirmed fixed-background tracks."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v154"
OUT = ROOT / "gap_redetection_review" / "short_track_noise_decision_v157.json"

APPROVED = {
    ("vutm_001", 3326): {
        "class": "car", "frames": [1790, 1791],
        "reason": "Both car boxes sit on the fixed white market umbrella at the left image edge; no car occupies the box.",
        "review_image": "short_track_noise_review_v156_batch1/focus_tracks/track_11_vutm_001_id3326.jpg",
    },
    ("neu_002", 136): {
        "class": "truck", "frames": [1157, 1158, 1159],
        "reason": "All three truck boxes outline the same fixed blue information board on the sidewalk, not a truck.",
        "review_image": "short_track_noise_review_v156_batch1/focus_tracks/track_18_neu_002_id136.jpg",
    },
}


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    suppressions, tracks = [], []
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
                            raise AssertionError(f"Unexpected class at {video}:{frame}:{track_id}")
                        seen.append(frame)
                        suppressions.append({
                            "video": video, "frame": frame, "class": row["class"],
                            "track_id": track_id, "exact_xyxy": row["xyxy"], "reason": approved["reason"],
                        })
        if seen != approved["frames"]:
            raise AssertionError(f"Expected frames {approved['frames']}, found {seen} for {video}:{track_id}")
        tracks.append({
            "video": video, "track_id": track_id, "class": approved["class"],
            "frames": seen, "removed_boxes": len(seen), "verdict": "CLEAR_FALSE_POSITIVE",
            "evidence": approved["reason"], "review_image": approved["review_image"],
        })
    changed = {(x["video"], x["frame"]) for x in suppressions}
    decision = {
        "source_version": 154, "target_version": 157,
        "method": "Review risk-ranked 1-5-box tracklets on original frames and crops; remove only boxes proven to lie on fixed background objects.",
        "review_batch": "short_track_noise_review_v156_batch1",
        "reviewed_tracks": tracks, "reviewed_suppressions": suppressions,
        "expected_removed_rows": len(suppressions),
        "expected_input_box_count": 2164260,
        "expected_output_box_count": 2164260 - len(suppressions),
        "expected_changed_video_frame_pairs": len(changed),
        "held_candidates": [
            {"video": "ptit_002", "track_id": 1193, "reason": "Bicycle-class box at the booth base may cover a parked two-wheeler; retained as ambiguous."},
            {"video": "ptit_001", "track_id": 2546, "reason": "Tiny box is near a visible car; localization may be offset, but object is present."},
            {"video": "vutm_002", "track_id": 81, "reason": "Vehicle partly clipped at the right frame edge; retained."},
        ],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "removed_rows": len(suppressions),
                      "changed_video_frame_pairs": len(changed), "tracks": tracks}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

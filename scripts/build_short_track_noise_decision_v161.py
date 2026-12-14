"""Build exact V161 suppressions for a bus false positive on a static signboard."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v159"
OUT = ROOT / "gap_redetection_review" / "short_track_noise_decision_v161.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    video, track_id, expected_frames = "neu_001", 51, [224, 254, 255]
    reason = "All three bus boxes sit on the same stationary blue information board; no bus is inside the box."
    suppressions, seen = [], []
    with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as handle:
        for frame, line in enumerate(handle):
            record = json.loads(line)
            if int(record["canonical_frame_index"]) != frame:
                raise AssertionError(f"Noncanonical frame {video}:{frame}")
            for row in record["detections"]:
                if row.get("track_id") == track_id:
                    if row.get("class") != "bus":
                        raise AssertionError(f"Unexpected class at {video}:{frame}:{track_id}")
                    seen.append(frame)
                    suppressions.append({
                        "video": video, "frame": frame, "class": "bus", "track_id": track_id,
                        "exact_xyxy": row["xyxy"], "reason": reason,
                    })
    if seen != expected_frames:
        raise AssertionError(f"Expected frames {expected_frames}, found {seen}")
    decision = {
        "source_version": 159, "target_version": 161,
        "method": "Risk-rank 1-5-box tracks and inspect source/enlarged crops; remove only fixed-background false positives confirmed visually.",
        "review_batch": "short_track_noise_review_v160_batch1",
        "reviewed_tracks": [{
            "video": video, "track_id": track_id, "class": "bus", "frames": seen,
            "removed_boxes": len(suppressions), "verdict": "CLEAR_FALSE_POSITIVE", "evidence": reason,
            "review_image": "short_track_noise_review_v160_batch1/focus_tracks/track_20_neu_001_id51.jpg",
        }],
        "reviewed_suppressions": suppressions,
        "expected_removed_rows": len(suppressions),
        "expected_input_box_count": 2164253,
        "expected_output_box_count": 2164253 - len(suppressions),
        "expected_changed_video_frame_pairs": len(set((x["video"], x["frame"]) for x in suppressions)),
        "held_candidates": [
            {"video": "vutm_001", "track_id": 706, "reason": "Earlier crop showed a real vehicle behind a pillar; retained."},
            {"video": "neu_001", "track_id": 83, "reason": "Bicycle-class object in traffic may be a two-wheeler; retained as class uncertainty."},
            {"video": "ptit_002", "track_id": 352, "reason": "Truck-class object is partly clipped at frame edge; retained."},
        ],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "removed_rows": len(suppressions),
                      "changed_video_frame_pairs": decision["expected_changed_video_frame_pairs"]}, indent=2))


if __name__ == "__main__":
    main()

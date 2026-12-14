"""Build exact V153 removals for four visually confirmed fixed-background tracks."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v152"
OUT = ROOT / "gap_redetection_review" / "short_track_noise_decision_v153.json"

APPROVED = {
    ("vutm_001", 58302): {
        "class": "person", "frames": [1155, 1156],
        "reason": "Both adjacent boxes stay on the same tree trunk/pole behind a parked motorcycle; no person silhouette is inside the box.",
        "review_image": "short_track_noise_review_v152_batch1/focus_tracks/track_01_vutm_001_id58302.jpg",
    },
    ("hust_003", 264): {
        "class": "person", "frames": [8],
        "reason": "The person box lands on a fixed red vertical sign/panel beside the tree and gate; no person occupies that location.",
        "review_image": "short_track_noise_review_v152_batch1/focused/09_hust_003_id264_f8.jpg",
    },
    ("ptit_002", 11): {
        "class": "bicycle", "frames": [0, 1],
        "reason": "Both adjacent bicycle boxes stay on the same small fixed blue patch beside the guard booth; no bicycle frame or wheels are visible.",
        "review_image": "short_track_noise_review_v152_batch1/focused/14_ptit_002_id11_f0.jpg",
    },
    ("neu_001", 598): {
        "class": "truck", "frames": [789, 790],
        "reason": "Both truck boxes cover the same fixed blue information board on the sidewalk; no truck occupies the box.",
        "review_image": "short_track_noise_review_v152_batch1/focused/20_neu_001_id598_f789.jpg",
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
                            "video": video, "frame": frame,
                            "class": row["class"], "track_id": track_id,
                            "exact_xyxy": row["xyxy"], "reason": approved["reason"],
                        })
        if seen != approved["frames"]:
            raise AssertionError(f"Expected frames {approved['frames']}, found {seen} for {video}:{track_id}")
        tracks.append({
            "video": video, "track_id": track_id, "class": approved["class"],
            "frames": seen, "removed_boxes": len(seen),
            "verdict": "CLEAR_FALSE_POSITIVE", "evidence": approved["reason"],
            "review_image": approved["review_image"],
        })
    changed = {(x["video"], x["frame"]) for x in suppressions}
    decision = {
        "source_version": 152, "target_version": 153,
        "method": "Risk-rank short tracklets by length, confidence, size and coverage; verify each candidate on full source and enlarged crops; remove only fixed-background false positives.",
        "review_batch": "short_track_noise_review_v152_batch1",
        "reviewed_tracks": tracks, "reviewed_suppressions": suppressions,
        "expected_removed_rows": len(suppressions),
        "expected_input_box_count": 2164269,
        "expected_output_box_count": 2164269 - len(suppressions),
        "expected_changed_video_frame_pairs": len(changed),
        "held_candidates": [
            {"video": "ptit_002", "track_id": 3414, "reason": "Very small person box near a sign/pole; no clear silhouette, retain as uncertain."},
            {"video": "hust_001", "track_id": 49488, "reason": "Low-light person-shaped object by gate/pillar; could be a person behind the fence, retain."},
            {"video": "hust_001", "track_id": 875, "reason": "Bicycle-class box covers a two-wheeler-shaped object; likely class/scope issue rather than background noise, retain."},
        ],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "removed_rows": len(suppressions),
        "changed_video_frame_pairs": len(changed), "tracks": tracks}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

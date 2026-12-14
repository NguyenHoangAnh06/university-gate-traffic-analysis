"""Record one exact untracked duplicate from the V151 short-track audit."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v151"
OUT = ROOT / "gap_redetection_review" / "short_track_duplicate_decision_v152.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    video, frame = "hust_003", 536
    weak_box = [626.5, 389.5, 723.5, 455.5]
    keeper_box = [626.5, 389.0, 723.5, 456.0]
    source_path = SOURCE / f"{video}.jsonl"
    with source_path.open(encoding="utf-8") as handle:
        record = next(json.loads(line) for i, line in enumerate(handle) if i == frame)
    weak = [r for r in record["detections"] if r.get("track_id") is None
        and r.get("class") == "car" and r.get("xyxy") == weak_box
        and abs(float(r.get("conf", 0)) - 0.1981) < 0.001]
    keeper = [r for r in record["detections"] if r.get("track_id") == 64
        and r.get("class") == "car" and r.get("xyxy") == keeper_box]
    if len(weak) != 1 or len(keeper) != 1:
        raise AssertionError("Expected duplicate or tracked keeper changed")
    reason = (
        "Same-frame untracked car box has IoU 0.9851 with the continuous moving car ID 64 box "
        "and much lower confidence (0.1981 vs 0.6655). Keep ID 64; remove only the untracked duplicate."
    )
    decision = {
        "source_version": 151, "target_version": 152,
        "method": "suppress only an untracked detection that duplicates a stronger tracked box in the same frame",
        "review_image": "short_track_noise_review_v150/hust_003_f0536_duplicate_check.jpg",
        "evidence": {
            "video": video, "frame": frame, "iou": 0.9851,
            "weak_confidence": 0.1981, "keeper_track_id": 64,
            "keeper_confidence": 0.6655,
            "keeper_track_frames": [515, 516, 517, 519, 520, 521, 522, 523, 524, 525, 526, 527, 528, 529, 530, 531, 532, 533, 534, 535, 536],
            "reason": reason,
        },
        "reviewed_suppressions": [{
            "video": video, "frame": frame, "class": "car", "track_id": None,
            "exact_xyxy": weak_box, "reason": reason,
        }],
        "expected_input_box_count": 2164270,
        "expected_removed_rows": 1,
        "expected_output_box_count": 2164269,
        "expected_changed_video_frame_pairs": 1,
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "removed_rows": 1, "keeper_track_id": 64}, indent=2))


if __name__ == "__main__":
    main()

"""Build exact V171 suppressions from the V170 sign false-positive cross-review."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v169"
REVIEW = ROOT / "gap_redetection_review" / "short_track_noise_review_v170_batch1"
OUT = ROOT / "gap_redetection_review" / "short_track_noise_decision_v171.json"
EXPECTED_BOXES = {
    1561: [908.0, 539.0, 1009.0, 627.0],
    1563: [906.0, 540.0, 1006.0, 632.0],
    1564: [905.0, 541.0, 1005.0, 635.0],
    1565: [903.0, 541.0, 1004.0, 630.0],
    1566: [902.0, 541.5, 1003.0, 634.5],
    1567: [900.0, 542.0, 1002.0, 640.0],
    1569: [898.0, 543.0, 998.0, 632.0],
    1570: [895.0, 543.0, 997.0, 664.0],
}


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    outcomes = json.loads((REVIEW / "review_outcomes.json").read_text(encoding="utf-8"))
    if outcomes.get("source_version") != 169 or outcomes.get("reviewed_tracks") != 20:
        raise AssertionError("V170 review outcomes are missing or have the wrong source version")
    reviewed = next(x for x in outcomes["reviewed"] if x["review_index"] == 19)
    if (reviewed["video"], reviewed["track_id"], reviewed["class"], reviewed["frames"]) != (
        "neu_003", 202, "truck", [1566, 1567]
    ):
        raise AssertionError("V170 candidate 19 does not match the reviewed truck ID202")
    suppressions = []
    frames_count = input_boxes = 0
    changed = set()
    path = SOURCE / "neu_003.jsonl"
    with path.open(encoding="utf-8") as handle:
        for frame, line in enumerate(handle):
            record = json.loads(line)
            if int(record.get("canonical_frame_index", -1)) != frame:
                raise AssertionError(f"Noncanonical frame neu_003:{frame}")
            frames_count += 1
            input_boxes += len(record["detections"])
            if frame not in EXPECTED_BOXES:
                continue
            expected_box = EXPECTED_BOXES[frame]
            matches = [row for row in record["detections"] if row.get("class") == "truck"
                       and iou(row["xyxy"], expected_box) >= 0.995]
            if len(matches) != 1:
                raise AssertionError(f"Expected one exact truck-on-sign row at neu_003:{frame}, found {len(matches)}")
            row = matches[0]
            if frame in (1566, 1567) and row.get("track_id") != 202:
                raise AssertionError(f"Expected candidate truck ID202 at frame {frame}")
            suppressions.append({
                "video": "neu_003", "frame": frame, "class": "truck",
                "track_id": row.get("track_id"), "exact_xyxy": row["xyxy"],
                "reason": reviewed["evidence"],
            })
            changed.add(("neu_003", frame))
    if len(suppressions) != 8:
        raise AssertionError(f"Expected 8 truck-on-sign rows, found {len(suppressions)}")
    all_frames = 0
    total_input = 0
    for p in sorted(SOURCE.glob("*.jsonl")):
        with p.open(encoding="utf-8") as handle:
            for line in handle:
                all_frames += 1
                total_input += len(json.loads(line)["detections"])
    if all_frames != 26667 or total_input != 2164230:
        raise AssertionError(f"Unexpected V169 source dimensions: neu_003={frames_count}, all={all_frames}, boxes={total_input}")
    decision = {
        "source_version": 169, "target_version": 171,
        "review_batch": "short_track_noise_review_v170_batch1",
        "method": "Review 1–5-box risk-ranked tracks with source and adjacent-frame context; cross-review suspected fixed-background hypotheses and suppress only exact rows confirmed on the sign.",
        "reviewed_tracks_count": 20,
        "reviewed_removals": [{
            "video": "neu_003", "track_id": 202, "class": "truck", "frames": [1566, 1567],
            "removed_rows_in_sign_cluster": len(suppressions), "verdict": reviewed["verdict"], "evidence": reviewed["evidence"],
        }],
        "reviewed_keep_count": sum(not x["verdict"].startswith(("CLEAR_", "REMAP_")) for x in outcomes["reviewed"]),
        "reviewed_suppressions": suppressions,
        "expected_removed_rows": len(suppressions), "expected_input_box_count": total_input,
        "expected_output_box_count": total_input - len(suppressions),
        "expected_frame_count": all_frames, "expected_changed_video_frame_pairs": len(changed),
        "held_candidates": [
            {"video": "vutm_002", "track_id": 174, "reason": "Person/motorcycle class ambiguity at the clip boundary; retain."},
            {"video": "neu_001", "track_id": 16218, "reason": "Possible person on/near car windshield under glare; retain."},
            {"video": "ptit_001", "track_id": 8834, "reason": "Tiny vehicle/rider detection in dense traffic; retain."},
            {"video": "ptit_002", "track_id": 47, "reason": "Bicycle versus guard-booth clutter unresolved; retain."},
        ],
        "reviewed_keep": [x for x in outcomes["reviewed"] if not x["verdict"].startswith(("CLEAR_", "REMAP_"))],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "reviewed_tracks": 20,
                      "removed_rows": len(suppressions), "input_boxes": total_input,
                      "output_boxes": total_input - len(suppressions),
                      "changed_pairs": len(changed),
                      "frames": [x["frame"] for x in suppressions]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

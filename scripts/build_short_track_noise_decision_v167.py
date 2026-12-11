"""Build exact V167 removals from the cross-reviewed V166 short-track batch."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v165"
REVIEW = ROOT / "gap_redetection_review" / "short_track_noise_review_v166_batch1"
OUT = ROOT / "gap_redetection_review" / "short_track_noise_decision_v167.json"
TARGET_INDEXES = (13, 19)


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    outcomes = json.loads((REVIEW / "review_outcomes.json").read_text(encoding="utf-8"))
    if outcomes.get("source_version") != 165 or outcomes.get("reviewed_tracks") != 20:
        raise AssertionError("V166 review outcomes are missing or have the wrong source version")
    by_index = {int(row["review_index"]): row for row in outcomes["reviewed"]}
    suppressions = []
    reviewed_removals = []
    changed = set()
    input_boxes = frame_count = 0
    for path in sorted(SOURCE.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for frame, line in enumerate(handle):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {path.stem}:{frame}")
                frame_count += 1
                input_boxes += len(record["detections"])
                for index in TARGET_INDEXES:
                    review = by_index[index]
                    if review["video"] != path.stem or frame not in review["frames"]:
                        continue
                    matches = [row for row in record["detections"]
                               if row.get("track_id") == review["track_id"]
                               and row.get("class") == review["class"]]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected one reviewed source row for {review['video']}:{frame}: ID{review['track_id']}")
                    row = matches[0]
                    suppressions.append({
                        "video": path.stem, "frame": frame, "class": review["class"],
                        "track_id": review["track_id"], "exact_xyxy": row["xyxy"],
                        "reason": review["evidence"],
                    })
                    changed.add((path.stem, frame))
        
    for index in TARGET_INDEXES:
        row = by_index[index]
        expected_frames = {
            13: [1347],
            19: [1475],
        }[index]
        found = sorted(op["frame"] for op in suppressions
                       if op["video"] == row["video"] and op["track_id"] == row["track_id"])
        if found != expected_frames:
            raise AssertionError(f"Unexpected rows for review item {index}: {found}")
        reviewed_removals.append({
            "video": row["video"], "track_id": row["track_id"], "class": row["class"],
            "frames": found, "removed_boxes": len(found),
            "verdict": row["verdict"], "evidence": row["evidence"],
        })
    keep_rows = [row for row in outcomes["reviewed"] if not row["verdict"].startswith("CLEAR_")]
    decision = {
        "source_version": 165, "target_version": 167,
        "review_batch": "short_track_noise_review_v166_batch1",
        "method": "Risk-rank 1–5-box tracks, inspect source/crop and temporal context, cross-review important ambiguous cases, and suppress only exact confirmed false-positive rows.",
        "reviewed_tracks_count": 20,
        "reviewed_removals": reviewed_removals,
        "reviewed_keep_count": len(keep_rows),
        "reviewed_keep": keep_rows,
        "reviewed_suppressions": suppressions,
        "expected_removed_rows": len(suppressions),
        "expected_input_box_count": input_boxes,
        "expected_output_box_count": input_boxes - len(suppressions),
        "expected_frame_count": frame_count,
        "expected_changed_video_frame_pairs": len(changed),
        "held_candidates": [
            {"video": "huce_001", "track_id": 6144, "reason": "Independent review confirms a real foreground road user/ID fragment; retain."},
            {"video": "ptit_002", "track_id": 87, "reason": "Independent review confirms a real distant bus separate from moving car ID5372; retain."},
        ],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "reviewed_tracks": 20,
                      "removed_rows": len(suppressions), "input_boxes": input_boxes,
                      "output_boxes": input_boxes - len(suppressions),
                      "changed_pairs": len(changed)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

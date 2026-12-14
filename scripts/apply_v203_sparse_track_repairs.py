"""Apply only the seven root-adjudicated V203 short-track deletions."""

import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v202"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v203"
STAGING = ROOT / "botsort_by_class_60_repaired_v203.partial"

REMOVE = {
    ("vutm_001", 1006, 50760),
    ("vutm_002", 2484, 96936),
    ("neu_001", 738, 29743), ("neu_001", 739, 29743),
    ("hust_003", 349, 5509),
    ("hust_002", 220, 1106), ("hust_002", 221, 1106), ("hust_002", 222, 1106),
    ("hust_001", 70, 155), ("hust_001", 71, 155), ("hust_001", 72, 155), ("hust_001", 73, 155),
    ("hust_001", 311, 629), ("hust_001", 312, 629), ("hust_001", 313, 629),
}
CLASS_BY_ID = {50760:"person", 96936:"person", 29743:"motorcycle", 5509:"motorcycle",
               1106:"car", 155:"bicycle", 629:"bicycle"}
REASONS = {
    "vutm_001:50760": "rider person box nearly identical to an untracked motorcycle detection (IoU 0.958); no separate pedestrian",
    "vutm_002:96936": "person box is the motorcycle rider and overlaps the same motorcycle hypothesis",
    "neu_001:29743": "short motorcycle box fully contained by continuing motorcycle ID23065",
    "hust_003:5509": "fixed gatehouse structure false positive across frames 347-351",
    "hust_002:1106": "edge car-class box remains fixed on gate structure and is not an independently moving car",
    "hust_001:155": "bicycle-class box follows a tracked pedestrian shadow; no separate bicycle frame/wheels",
    "hust_001:629": "bicycle box is an exact same-frame class duplicate of motorcycle ID3091 (IoU 0.972)",
}

def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V203 output/staging exists; refusing to overwrite")
    parent = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if parent.get("status") != "passed" or parent.get("version") != 202:
        raise AssertionError("V202 integrity must pass")
    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(paths)}")
    STAGING.mkdir()
    seen, changed_pairs = set(), []
    frames = input_boxes = output_boxes = 0
    per_video = Counter()
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open("w", encoding="utf-8", newline="\n") as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                frames += 1
                input_boxes += len(record["detections"])
                kept, changed = [], False
                for row in record["detections"]:
                    key = (video, frame, row.get("track_id"))
                    if key in REMOVE:
                        if row.get("class") != CLASS_BY_ID[row["track_id"]]:
                            raise AssertionError(f"Unexpected class for {key}")
                        if key in seen:
                            raise AssertionError(f"Duplicate target row: {key}")
                        seen.add(key)
                        per_video[video] += 1
                        changed = True
                    else:
                        kept.append(row)
                if changed:
                    record["detections"] = kept
                    changed_pairs.append({"video": video, "frame": frame})
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                output_boxes += len(kept)
    if seen != REMOVE:
        raise AssertionError(f"Removal key mismatch: missing={REMOVE-seen}, extra={seen-REMOVE}")
    if (frames, input_boxes, output_boxes, len(changed_pairs)) != (26667, 2162969, 2162954, 15):
        raise AssertionError(f"Unexpected totals: {frames=} {input_boxes=} {output_boxes=} {len(changed_pairs)=}")

    checked = checked_boxes = 0
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                before, after = json.loads(before_line), json.loads(after_line)
                expected = [r for r in before["detections"] if (video, frame, r.get("track_id")) not in REMOVE]
                if expected != after["detections"]:
                    raise AssertionError(f"Frame reconstruction mismatch {video}:{frame}")
                checked += 1
                checked_boxes += len(expected)
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (checked, checked_boxes) != (26667, output_boxes):
        raise AssertionError("Reconstruction totals differ")

    details = []
    for video, frame, track_id in sorted(seen):
        details.append({"video": video, "frame": frame, "class": CLASS_BY_ID[track_id],
                        "track_id": track_id, "reason": REASONS[f"{video}:{track_id}"]})
    audit = {"status": "passed", "version": 203, "parent_version": 202, "videos": 13,
             "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes,
             "removed_rows": len(seen), "changed_video_frame_pairs": changed_pairs,
             "removed_rows_by_video": dict(per_video), "removed_details": details,
             "checks": ["only the 15 exact rows in the reviewed seven tracklets were removed",
                        "all remaining detections and metadata reconstruct from V202",
                        "independent frame-by-frame reconstruction passed"]}
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)
    (GAP / "short_track_sparse_noise_decision_v203.json").write_text(
        json.dumps({"source_version": 202, "target_version": 203,
                    "review_batch": "short_track_noise_review_v203_batch1",
                    "integrity_audit": audit,
                    "held_tracklets": [50760, 21870, 44916, 54925, 8, 2204, 3668, 4166, 299, 1055]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes,
                      "removed_rows": len(seen), "changed_frame_pairs": len(changed_pairs)}, indent=2))

if __name__ == "__main__":
    main()

"""Remove only five high-confidence duplicate detections from V200."""

import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v200"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v201"
STAGING = ROOT / "botsort_by_class_60_repaired_v201.partial_retry1"

REMOVE = {
    ("vutm_001", "person", 163, 8688),
    ("vutm_001", "person", 164, 8688),
    ("hust_003", "person", 0, 132),
    ("neu_003", "motorcycle", 832, 38791),
    ("neu_001", "car", 744, 1880),
    ("neu_001", "car", 745, 1880),
    ("neu_002", "bicycle", 584, 293),
    ("neu_002", "bicycle", 585, 293),
    ("neu_002", "bicycle", 586, 293),
}

REASONS = {
    "vutm_001:8688": "upper-body rider/person duplicate on the same scooter, already represented by the longer person and motorcycle detections",
    "hust_003:132": "nested person box for the scooter rider, overlapping a second person hypothesis for the same rider",
    "neu_003:38791": "small motorcycle box fully contained by the continuing motorcycle ID38725",
    "neu_001:1880": "car-class rows nearly identical to same-frame motorcycle ID29707 (IoU 0.977/0.987); preserve the underlying motorcycle detection",
    "neu_002:293": "bicycle-class rows duplicate same-frame untracked motorcycle boxes (IoU 0.875–0.924); preserve motorcycle hypotheses",
}

def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V201 output/staging exists; refusing to overwrite")
    audit0 = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if audit0.get("status") != "passed" or audit0.get("version") != 200:
        raise AssertionError("V200 integrity must pass")
    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos; got {len(paths)}")

    STAGING.mkdir()
    seen = set()
    frames = input_boxes = output_boxes = 0
    changed_pairs = []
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
                kept = []
                changed = False
                for row in record["detections"]:
                    key = (video, row.get("class"), frame, row.get("track_id"))
                    if key in REMOVE:
                        if key in seen:
                            raise AssertionError(f"Duplicate removal key: {key}")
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
        raise AssertionError(f"Removal keys mismatch: missing={REMOVE-seen}, extra={seen-REMOVE}")
    if (frames, input_boxes, output_boxes, len(changed_pairs)) != (26667, 2162981, 2162972, 9):
        raise AssertionError(f"Unexpected totals {frames=} {input_boxes=} {output_boxes=} {len(changed_pairs)=}")

    # Rebuild every output frame independently from V200 and the exact removal set.
    checked = checked_boxes = 0
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                before, after = json.loads(before_line), json.loads(after_line)
                expected = [r for r in before["detections"] if (video, r.get("class"), frame, r.get("track_id")) not in REMOVE]
                if after["detections"] != expected:
                    raise AssertionError(f"Reconstruction mismatch {video}:{frame}")
                checked += 1
                checked_boxes += len(expected)
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (checked, checked_boxes) != (26667, output_boxes):
        raise AssertionError("Independent reconstruction totals differ")

    audit = {
        "status": "passed", "version": 201, "parent_version": 200,
        "videos": 13, "frames": frames, "input_boxes": input_boxes,
        "output_boxes": output_boxes, "removed_rows": len(seen),
        "changed_video_frame_pairs": changed_pairs,
        "removed_rows_by_video": dict(per_video),
        "removed_track_rows": [
            {"video": v, "class": c, "frame": f, "track_id": tid,
             "reason": REASONS[f"{v}:{tid}"]}
            for v, c, f, tid in sorted(seen)
        ],
        "checks": [
            "only nine exact rows from five visually reviewed duplicate tracklets were removed",
            "all other detections, IDs, classes, confidence values, coordinates, order and frame metadata reconstruct from V200",
            "independent frame-by-frame reconstruction passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)
    (GAP / "short_track_sparse_duplicate_decision_v201.json").write_text(
        json.dumps({"source_version": 200, "target_version": 201,
                    "review_batch": "short_track_noise_review_v202_batch1",
                    "deletions": audit["removed_track_rows"], "integrity_audit": audit,
                    "preserved_disputes": [3, 5, 7, 8, 9, 10, 11, 12, 14, 16, 17, 19, 20]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes,
                      "removed_rows": len(seen), "changed_frame_pairs": len(changed_pairs)}, indent=2))

if __name__ == "__main__":
    main()

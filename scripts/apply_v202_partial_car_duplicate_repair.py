"""Remove the reviewed partial duplicate box of HUST002 car ID2426."""

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v201"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v202"
STAGING = ROOT / "botsort_by_class_60_repaired_v202.partial"
REMOVE = {("hust_002", f, 2426) for f in (581, 582, 583)}

def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V202 output/staging exists; refusing to overwrite")
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 201:
        raise AssertionError("V201 integrity must pass")
    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos, found {len(paths)}")
    STAGING.mkdir()
    seen, changed_pairs = set(), []
    frames = input_boxes = output_boxes = 0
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
                    if (video, frame, row.get("track_id")) in REMOVE:
                        if row.get("class") != "car":
                            raise AssertionError("Unexpected class on ID2426 removal")
                        key = (video, frame, row["track_id"])
                        if key in seen:
                            raise AssertionError(f"Duplicate row: {key}")
                        seen.add(key)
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
        raise AssertionError(f"Missing removal rows: {REMOVE-seen}")
    if (frames, input_boxes, output_boxes, len(changed_pairs)) != (26667, 2162972, 2162969, 3):
        raise AssertionError(f"Unexpected totals: {frames=} {input_boxes=} {output_boxes=} {len(changed_pairs)=}")

    checked = checked_boxes = 0
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                before, after = json.loads(before_line), json.loads(after_line)
                expected = [r for r in before["detections"] if (video, frame, r.get("track_id")) not in REMOVE]
                if expected != after["detections"]:
                    raise AssertionError(f"Reconstruction mismatch: {video}:{frame}")
                checked += 1
                checked_boxes += len(expected)
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (checked, checked_boxes) != (26667, output_boxes):
        raise AssertionError("Independent reconstruction totals differ")

    audit = {
        "status": "passed", "version": 202, "parent_version": 201,
        "videos": 13, "frames": frames, "input_boxes": input_boxes,
        "output_boxes": output_boxes, "removed_rows": len(seen),
        "changed_video_frame_pairs": changed_pairs,
        "removed_details": [{"video": "hust_002", "class": "car", "track_id": 2426,
                             "frames": [581, 582, 583],
                             "reason": "Partial rear-wheel box is the same white car already fully tracked by ID2078; preserve the full car box."}],
        "checks": [
            "only HUST002 car ID2426 at frames 581-583 was removed",
            "all retained detections and metadata reconstruct from V201",
            "independent frame-by-frame reconstruction passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)
    decision_path = GAP / "short_track_sparse_duplicate_decision_v202.json"
    decision_path.write_text(json.dumps({"source_version": 201, "target_version": 202,
        "review_batch": "short_track_noise_review_v202_batch1", "integrity_audit": audit,
        "decision_basis": "Root adjudication of the short partial car box as a duplicate of the full continuing car ID2078; underlying white car remains labeled."}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes,
                      "removed_rows": len(seen), "changed_frame_pairs": len(changed_pairs)}, indent=2))

if __name__ == "__main__":
    main()

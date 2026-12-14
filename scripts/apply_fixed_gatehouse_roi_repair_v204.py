"""Remove the confirmed class-flicker false positives on one fixed gatehouse pillar."""

import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v203"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v204"
STAGING = ROOT / "botsort_by_class_60_repaired_v204.partial"
ROI = (1500.0, 420.0, 1532.0, 460.0)
CLASSES = {"person", "motorcycle"}
FRAMES = range(347, 352)

def intersects(box):
    return min(box[2], ROI[2]) > max(box[0], ROI[0]) and min(box[3], ROI[3]) > max(box[1], ROI[1])

def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V204 output/staging exists; refusing to overwrite")
    parent = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if parent.get("status") != "passed" or parent.get("version") != 203:
        raise AssertionError("V203 integrity must pass")
    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos, found {len(paths)}")
    STAGING.mkdir()
    frames = input_boxes = output_boxes = removed = 0
    changed = []
    reason_counts = Counter()
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open("w", encoding="utf-8", newline="\n") as dst:
            for fi, line in enumerate(src):
                rec = json.loads(line)
                if int(rec.get("canonical_frame_index", -1)) != fi:
                    raise AssertionError(f"Noncanonical frame {video}:{fi}")
                frames += 1
                input_boxes += len(rec["detections"])
                keep = []
                did_change = False
                for row in rec["detections"]:
                    drop = video == "hust_003" and fi in FRAMES and row.get("class") in CLASSES and intersects(row["xyxy"])
                    if drop:
                        reason_counts[row["class"]] += 1
                        removed += 1
                        did_change = True
                    else:
                        keep.append(row)
                if did_change:
                    rec["detections"] = keep
                    changed.append({"video": video, "frame": fi})
                    dst.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                output_boxes += len(keep)
    expected = (26667, 2162954, 2162947, 7, 5)
    actual = (frames, input_boxes, output_boxes, removed, len(changed))
    if actual != expected or reason_counts != Counter({"person": 5, "motorcycle": 2}):
        raise AssertionError(f"Unexpected fixed-ROI repair totals: {actual=} {reason_counts=}")

    checked = checked_boxes = 0
    for path in paths:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(encoding="utf-8") as dst:
            for fi, (before_line, after_line) in enumerate(zip(src, dst)):
                before, after = json.loads(before_line), json.loads(after_line)
                wanted = [r for r in before["detections"] if not (video == "hust_003" and fi in FRAMES and r.get("class") in CLASSES and intersects(r["xyxy"]))]
                if wanted != after["detections"]:
                    raise AssertionError(f"Reconstruction mismatch {video}:{fi}")
                checked += 1
                checked_boxes += len(wanted)
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (checked, checked_boxes) != (26667, output_boxes):
        raise AssertionError("Reconstruction totals differ")

    audit = {
        "status": "passed", "version": 204, "parent_version": 203,
        "videos": 13, "frames": frames, "input_boxes": input_boxes,
        "output_boxes": output_boxes, "removed_rows": removed,
        "changed_video_frame_pairs": changed,
        "fixed_roi": {"video": "hust_003", "frames": [347, 351], "xyxy": list(ROI),
                      "classes": sorted(CLASSES), "rows_by_class": dict(reason_counts),
                      "basis": "Three reviewers and root image audit confirm the same stationary gatehouse pillar mark receives person/motorcycle class flips across the five-frame window; real people and vehicles are outside this narrow ROI."},
        "checks": ["only detections intersecting the exact reviewed ROI/time/classes were removed",
                   "all retained rows reconstruct from V203", "independent frame-by-frame reconstruction passed"],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)
    (GAP / "fixed_roi_decision_v204.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"input_boxes": input_boxes, "output_boxes": output_boxes,
                      "removed_rows": removed, "changed_video_frame_pairs": len(changed),
                      "rows_by_class": dict(reason_counts)}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

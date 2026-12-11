"""Verify V229 row-only cleanup and write its integrity summary."""

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v228"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v229"
VIDEO = "hust_001"
EXPECTED = {
    1080: {"class": "person", "conf": 0.3242, "xyxy": [928.5, 456.0, 937.5, 497.5], "track_id": None},
    1081: {"class": "person", "conf": 0.5566, "xyxy": [930.5, 456.0, 940.5, 498.0], "track_id": 41040},
    1082: {"class": "person", "conf": 0.3225, "xyxy": [933.0, 462.5, 947.0, 496.5], "track_id": None},
}


def main():
    src_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if src_audit.get("status") != "passed" or src_audit.get("version") != 228:
        raise AssertionError("V228 source integrity is not passed")
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 JSONL files, got {len(files)}")
    frames = lines_in = lines_out = changed = 0
    removed = []
    for source_path in files:
        output_path = OUTPUT / source_path.name
        if not output_path.is_file():
            raise AssertionError(f"Missing output {output_path}")
        with source_path.open("rb") as src, output_path.open("rb") as dst:
            frame_index = 0
            while True:
                before_line = src.readline()
                after_line = dst.readline()
                if not before_line and not after_line:
                    break
                if not before_line or not after_line:
                    raise AssertionError(f"Frame count mismatch in {source_path.stem} at {frame_index}")
                lines_in += 1
                lines_out += 1
                if before_line != after_line:
                    changed += 1
                    if source_path.stem != VIDEO or frame_index not in EXPECTED:
                        raise AssertionError(f"Unexpected changed frame {source_path.stem}:{frame_index}")
                    before = json.loads(before_line)
                    after = json.loads(after_line)
                    if int(before.get("canonical_frame_index", -1)) != frame_index or before.get("canonical_frame_index") != after.get("canonical_frame_index"):
                        raise AssertionError(f"Frame metadata mismatch at {VIDEO}:{frame_index}")
                    expected = EXPECTED[frame_index]
                    rows = list(before["detections"])
                    hits = [row for row in rows if all(row.get(key) == value for key, value in expected.items())]
                    if len(hits) != 1:
                        raise AssertionError(f"Expected one exact reviewed row at {VIDEO}:{frame_index}; got {len(hits)}")
                    rows = [row for row in rows if row is not hits[0]]
                    if rows != after["detections"]:
                        raise AssertionError(f"Unexpected row edits at {VIDEO}:{frame_index}")
                    removed.append({"frame": frame_index, **expected})
                frame_index += 1
            frames += frame_index
    expected_frames = int(src_audit["counts"]["frames"])
    input_boxes = int(src_audit["counts"]["output_boxes"])
    output_boxes = input_boxes - len(removed)
    if (frames, changed, len(removed), input_boxes, output_boxes) != (expected_frames, 3, 3, 2_162_221, 2_162_218):
        raise AssertionError({"frames": frames, "changed_frames": changed, "removed": len(removed), "input_boxes": input_boxes, "output_boxes": output_boxes})
    audit = {
        "status": "passed",
        "version": 229,
        "parent_version": 228,
        "repair": "remove_fixed_sign_support_person_false_positives",
        "video": VIDEO,
        "class": "person",
        "removed_rows": removed,
        "counts": {"videos": 13, "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes},
        "independent_reconstruction": {"status": "passed", "frames_checked": frames, "changed_frames_checked": changed},
        "review_outcomes": "gap_redetection_review/short_track_noise_review_v229_batch1/review_outcomes.json",
        "checks": [
            "source V228 integrity passed",
            "all unchanged frames are byte-for-byte identical to V228",
            "only the three reviewed rows at hust_001 f1080-f1082 differ",
            "each changed frame preserves every non-target row and all metadata",
        ],
        "notes": "Conservative pseudo-label cleanup; still not ground truth.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "frames": frames, "changed_frames": changed, "input_boxes": input_boxes, "output_boxes": output_boxes, "audit": str(OUTPUT / "integrity_audit.json")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

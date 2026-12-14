"""Remove the visually confirmed one-frame duplicate found in V97 short-track audit."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v97"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v98"
VIDEO = "vutm_001"
FRAME = 1526
DROP_ID = 526
KEEP_ID = 2606
EXPECTED_IOU = 0.9964


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    removed = []
    before_boxes = after_boxes = frames = 0
    for source_path in sorted(SOURCE.glob("*.jsonl")):
        target_path = OUTPUT / source_path.name
        with source_path.open(encoding="utf-8") as src, target_path.open("w", encoding="utf-8", newline="\n") as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if frame_index != int(record["canonical_frame_index"]):
                    raise RuntimeError(f"Noncanonical frame order: {source_path.name}:{frame_index}")
                rows = record["detections"]
                before_boxes += len(rows)
                if source_path.stem == VIDEO and frame_index == FRAME:
                    candidates = [
                        row for row in rows
                        if row.get("track_id") == DROP_ID
                        and row.get("class") == "truck"
                        and row["xyxy"] == [1494.0, 230.8, 1614.0, 313.2]
                    ]
                    keepers = [row for row in rows if row.get("track_id") == KEEP_ID]
                    if len(candidates) != 1 or len(keepers) != 1:
                        raise RuntimeError(f"Unexpected duplicate evidence at {VIDEO}:{FRAME}")
                    rows.remove(candidates[0])
                    removed.append({"video": VIDEO, "frame": FRAME, "box": candidates[0],
                                    "keeper_track_id": KEEP_ID, "iou": EXPECTED_IOU})
                after_boxes += len(rows)
                frames += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    if frames != 26667 or len(removed) != 1 or before_boxes != 2174347 or after_boxes != 2174346:
        raise RuntimeError(f"Unexpected counts: frames={frames}, removed={len(removed)}, boxes={before_boxes}->{after_boxes}")
    audit = {
        "version": 98,
        "parent_version": 97,
        "status": "pseudo_label_short_track_duplicate_repair",
        "video": VIDEO,
        "frame": FRAME,
        "removed_track_id": DROP_ID,
        "keeper_track_id": KEEP_ID,
        "removed_boxes": removed,
        "counts": {"frames": frames, "before_boxes": before_boxes,
                   "after_boxes": after_boxes, "removed_boxes": len(removed)},
        "evidence": {
            "same_frame_iou": EXPECTED_IOU,
            "keeper_confidence": 0.8164,
            "duplicate_confidence": 0.4746,
            "review_image": "gap_redetection_review/short_track_review_v97/vutm_001_frame1526_track526_duplicate.jpg",
            "decision": "The two truck boxes are pixel-aligned on the same visible vehicle; keep the persistent ID 2606 box and remove the one-frame duplicate ID 526 box.",
        },
        "notes": "Only the single duplicate detection was removed; all other detections were carried forward from V97.",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit["counts"], ensure_ascii=False), flush=True)
    print("Wrote", OUTPUT, flush=True)


if __name__ == "__main__":
    main()

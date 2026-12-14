"""Remove three visually confirmed one-frame untracked duplicates from V98."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v98"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v99"
ACTIONS = [
    {
        "video": "hust_003", "frame": 1728, "class": "car", "conf": 0.2598,
        "xyxy": [698.0, 411.5, 877.0, 490.0], "keeper_id": 262,
        "iou": 0.9881,
    },
    {
        "video": "hust_003", "frame": 1758, "class": "car", "conf": 0.3259,
        "xyxy": [966.0, 409.0, 1062.0, 495.0], "keeper_id": 99,
        "iou": 0.9796,
    },
    {
        "video": "neu_001", "frame": 10, "class": "motorcycle", "conf": 0.2268,
        "xyxy": [678.0, 625.5, 740.0, 682.5], "keeper_id": 73,
        "iou": 0.9198,
    },
]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    actions = {(a["video"], a["frame"]): a for a in ACTIONS}
    OUTPUT.mkdir(parents=True)
    seen = set()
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
                action = actions.get((source_path.stem, frame_index))
                if action:
                    matches = [row for row in rows if row.get("track_id") is None
                               and row.get("class") == action["class"]
                               and row.get("conf") == action["conf"]
                               and row.get("xyxy") == action["xyxy"]]
                    keepers = [row for row in rows if row.get("track_id") == action["keeper_id"]
                               and row.get("class") == action["class"]]
                    if len(matches) != 1 or len(keepers) != 1:
                        raise RuntimeError(f"Unexpected evidence at {source_path.stem}:{frame_index}")
                    rows.remove(matches[0])
                    seen.add((source_path.stem, frame_index))
                after_boxes += len(rows)
                frames += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if frames != 26667 or len(seen) != 3 or before_boxes != 2174346 or after_boxes != 2174343:
        raise RuntimeError(f"Unexpected counts: frames={frames}, removals={len(seen)}, boxes={before_boxes}->{after_boxes}")
    removed = [{**a, "decision": "remove untracked duplicate; retain keeper ID"} for a in ACTIONS]
    audit = {
        "version": 99,
        "parent_version": 98,
        "status": "pseudo_label_untracked_duplicate_repair",
        "removed": removed,
        "counts": {"frames": frames, "before_boxes": before_boxes,
                   "after_boxes": after_boxes, "removed_boxes": len(removed)},
        "evidence_image": "gap_redetection_review/short_track_review_v97/untracked_dupes_context.jpg",
        "notes": "Removed only three untracked boxes with same-class IoU >= 0.9198 to a persistent tracked object in the same frame; all other V98 annotations were copied unchanged.",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit["counts"], ensure_ascii=False), flush=True)
    print("Wrote", OUTPUT, flush=True)


if __name__ == "__main__":
    main()

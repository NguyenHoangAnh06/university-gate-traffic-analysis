"""Merge one visually confirmed HUST_002 parked-motorcycle ID split in V99."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v99"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v100"
VIDEO = "hust_002"
FROM_ID = 15361
TO_ID = 14413
EXPECTED_BOXES = 71
EXPECTED_FIRST = 1437
EXPECTED_LAST = 1516


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise RuntimeError(f"Expected 13 source videos, got {len(paths)}")

    OUTPUT.mkdir(parents=True)
    frames = boxes = changed = 0
    changed_frames = []
    for source_path in paths:
        output_path = OUTPUT / source_path.name
        with source_path.open(encoding="utf-8") as src, output_path.open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record["canonical_frame_index"]) != frame_index:
                    raise RuntimeError(f"Noncanonical frame: {source_path.name}:{frame_index}")
                rows = record["detections"]
                boxes += len(rows)
                if source_path.stem == VIDEO:
                    keepers = [r for r in rows if r.get("track_id") == TO_ID]
                    fragments = [r for r in rows if r.get("track_id") == FROM_ID]
                    if keepers and fragments:
                        raise RuntimeError(f"ID collision before merge at {frame_index}")
                    if len(keepers) > 1 or len(fragments) > 1:
                        raise RuntimeError(f"Repeated target ID box within frame {frame_index}")
                    for row in fragments:
                        if row.get("class") != "motorcycle":
                            raise RuntimeError(f"Unexpected class on ID {FROM_ID}: {row}")
                        row["track_id"] = TO_ID
                        changed += 1
                        changed_frames.append(frame_index)
                frames += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if (
        frames != 26667
        or boxes != 2174343
        or changed != EXPECTED_BOXES
        or min(changed_frames) != EXPECTED_FIRST
        or max(changed_frames) != EXPECTED_LAST
    ):
        raise RuntimeError(
            f"Unexpected merge totals: frames={frames}, boxes={boxes}, changed={changed}, "
            f"range={min(changed_frames, default=None)}..{max(changed_frames, default=None)}"
        )

    audit = {
        "version": 100,
        "parent_version": 99,
        "status": "pseudo_label_visual_id_reacquisition_repair",
        "video": VIDEO,
        "class": "motorcycle",
        "from_track_id": FROM_ID,
        "to_track_id": TO_ID,
        "changed_observations": changed,
        "changed_frame_range": [EXPECTED_FIRST, EXPECTED_LAST],
        "gap": {
            "last_keeper_frame": 1429,
            "first_reacquired_frame": EXPECTED_FIRST,
            "missing_sampled_frames": 7,
            "approx_seconds_at_10fps": 0.7,
        },
        "evidence": {
            "same_frame_endpoint_iou": 0.9623,
            "same_frame_endpoint_center_distance_px": 1.0,
            "endpoint_box_scale_ratio": 1.0,
            "visual_context": "gap_redetection_review/long_gap_reacquisition_v99_review/hust_002_14413_15361_context.jpg",
            "stationary_pair_sheet": "gap_redetection_review/long_gap_stationary_v99_review/hust_002_page_1.jpg",
            "notes": "Source frames show the same parked motorcycle before and after the gap. Adjacent motorcycle ID 15181 remains distinct throughout the gap; an untracked box appears at the reacquired object's exact position on frame 1436. There is no same-frame ID collision between IDs 14413 and 15361.",
        },
        "counts": {"videos": 13, "frames": frames, "boxes": boxes},
        "notes": "Only track IDs were remapped; boxes, classes, confidence, order, and all other annotations were copied unchanged.",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"frames": frames, "boxes": boxes, "changed_observations": changed}, ensure_ascii=False))
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()

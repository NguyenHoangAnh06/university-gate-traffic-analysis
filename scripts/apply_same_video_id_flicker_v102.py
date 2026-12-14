"""Merge one visually confirmed short motorcycle ID fragment in VUTM_002."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v101"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v102"
VIDEO = "vutm_002"
FROM_ID = 8353
TO_ID = 8059
EXPECTED_FRAMES = [228] + list(range(230, 248))
EXPECTED_FRAME_COUNT = 26667
EXPECTED_BOX_COUNT = 2174343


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

    if frames != EXPECTED_FRAME_COUNT or boxes != EXPECTED_BOX_COUNT:
        raise RuntimeError(f"Unexpected totals: frames={frames}, boxes={boxes}")
    if changed != len(EXPECTED_FRAMES) or changed_frames != EXPECTED_FRAMES:
        raise RuntimeError(f"Unexpected merge: changed={changed}, frames={changed_frames}")

    audit = {
        "version": 102,
        "parent_version": 101,
        "status": "pseudo_label_visual_id_flicker_repair",
        "video": VIDEO,
        "class": "motorcycle",
        "from_track_id": FROM_ID,
        "to_track_id": TO_ID,
        "changed_observations": changed,
        "changed_frames": changed_frames,
        "evidence": {
            "keeper_lifetime": [214, 393],
            "keeper_observations": 126,
            "alternate_lifetime": [228, 247],
            "alternate_observations": 19,
            "same_frame_co_detections": 0,
            "visual_context": "gap_redetection_review/high_coverage_reacquisition_v99/candidate11_full_context_review.jpg",
            "notes": (
                "ID 8059 resumes on frames 229 and 248 around ID 8353's fragment. The box crops "
                "show both IDs on the same black parked motorcycle; no frame contains both IDs. "
                "The longer, consistent track ID 8059 is retained."
            ),
        },
        "counts": {"videos": 13, "frames": frames, "boxes": boxes},
        "notes": "Only track IDs were remapped; boxes, classes, confidence, order, and all other annotations were copied unchanged.",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"frames": frames, "boxes": boxes, "changed_observations": changed}, ensure_ascii=False))
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()

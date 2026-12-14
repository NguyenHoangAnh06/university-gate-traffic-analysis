"""Remove reviewed HUCE_001 detections of the fixed roof-edge planter.

The reviewed bands come from full-resolution frame inspection. Within each band,
only small vehicle boxes over the same stationary plant/pot location are removed.
Wider boxes and the separate moving motorcycle track are retained.
"""
from __future__ import annotations

import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v92"
TARGET = ROOT / "botsort_by_class_60_repaired_v93"
VIDEO = "huce_001"

# (first frame, last frame, right edge/maximum width, maximum bottom edge)
# These intervals were selected from full-resolution crops. The last interval
# has a wider limit because the detector expands its plant box while a pedestrian
# passes behind it. Frame 804 is deliberately outside the selection.
REVIEWED_BANDS = (
    (545, 573, 80.0, 715.0),
    (595, 623, 80.0, 715.0),
    (640, 664, 80.0, 715.0),
    (740, 744, 80.0, 715.0),
    (778, 779, 80.0, 715.0),
    (807, 810, 110.0, 722.0),
)


def selected_box(frame_index: int, row: dict) -> bool:
    if row.get("class") not in {"motorcycle", "bicycle"}:
        return False
    band = next((x for x in REVIEWED_BANDS if x[0] <= frame_index <= x[1]), None)
    if band is None:
        return False
    _, _, edge, max_y2 = band
    x1, y1, x2, y2 = map(float, row["xyxy"])
    width = x2 - x1
    # Plant/pot geometry stays at the far-left roof edge. Restricting both the
    # right edge and the vertical band excludes moving vehicles crossing above.
    return x2 <= edge and width <= edge and 625.0 <= y1 <= 690.0 and 650.0 <= y2 <= max_y2


def validate_files(directory: Path, expected_frames: int, expected_boxes: int) -> dict:
    frame_total = box_total = 0
    for path in sorted(directory.glob("*.jsonl")):
        seen_track_classes: dict[int, str] = {}
        with path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                frame = json.loads(line)
                if int(frame["canonical_frame_index"]) != i:
                    raise ValueError(f"frame index mismatch: {path.name}:{i}")
                ids = set()
                for row in frame["detections"]:
                    x1, y1, x2, y2 = map(float, row["xyxy"])
                    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                        raise ValueError(f"invalid box: {path.name}:{i}:{row}")
                    track_id = row.get("track_id")
                    if track_id is not None:
                        track_id = int(track_id)
                        if track_id in ids:
                            raise ValueError(f"duplicate track id in frame: {path.name}:{i}:{track_id}")
                        ids.add(track_id)
                        cls = row["class"]
                        old_cls = seen_track_classes.setdefault(track_id, cls)
                        if old_cls != cls:
                            raise ValueError(f"track class switch: {path.name}:{track_id}:{old_cls}->{cls}")
                frame_total += 1
                box_total += len(frame["detections"])
    if frame_total != expected_frames or box_total != expected_boxes:
        raise ValueError(f"unexpected totals: frames={frame_total}, boxes={box_total}")
    return {"frames": frame_total, "boxes": box_total}


def main() -> None:
    if not SOURCE.is_dir() or TARGET.exists():
        raise FileExistsError(f"source missing or refusing to overwrite target: {TARGET}")
    source_counts = validate_files(SOURCE, 26667, 2174407)
    removed: list[dict] = []
    video_before = video_after = 0
    TARGET.mkdir()

    for source_path in sorted(SOURCE.glob("*.jsonl")):
        target_path = TARGET / source_path.name
        if source_path.stem != VIDEO:
            shutil.copy2(source_path, target_path)
            continue

        output_lines = []
        with source_path.open(encoding="utf-8") as stream:
            for frame_index, line in enumerate(stream):
                frame = json.loads(line)
                rows = frame["detections"]
                video_before += len(rows)
                kept = []
                for row_index, row in enumerate(rows):
                    if selected_box(frame_index, row):
                        removed.append({
                            "frame": frame_index,
                            "index_before_removal": row_index,
                            "box": row,
                            "reason": "small vehicle box matches the visually reviewed stationary roof-edge planter/pot location",
                        })
                    else:
                        kept.append(row)
                if len(kept) != len(rows):
                    frame["detections"] = kept
                    output_lines.append(json.dumps(frame, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    output_lines.append(line)
                video_after += len(kept)
        target_path.write_text("".join(output_lines), encoding="utf-8", newline="")

    # Guard against changing candidate vehicles that visual review identified as
    # real/uncertain: the moving bike starts at frame 879; frame 804 is ambiguous.
    if len(removed) != 58 or any(r["frame"] >= 879 for r in removed):
        raise AssertionError(f"unexpected selected rows: {len(removed)}")
    if any(r["frame"] == 804 for r in removed):
        raise AssertionError("ambiguous frame 804 must remain untouched")
    remaining_9949 = []
    for i, line in enumerate((TARGET / f"{VIDEO}.jsonl").open(encoding="utf-8")):
        if 879 <= i <= 893:
            for row in json.loads(line)["detections"]:
                if row.get("track_id") == 9949:
                    remaining_9949.append(i)
    if remaining_9949 != [879, *range(881, 894)]:
        raise AssertionError(f"moving track 9949 changed unexpectedly: {remaining_9949}")

    boxes_after = source_counts["boxes"] - len(removed)
    target_counts = validate_files(TARGET, 26667, boxes_after)
    by_id = Counter(str(r["box"].get("track_id")) for r in removed)
    audit = {
        "source_version": 92,
        "version": 93,
        "method": "conservative recurring-static-object cleanup; remove only small motorcycle/bicycle boxes within reviewed planter-location bands, preserving wider moving-object detections and ambiguous frames",
        "video": VIDEO,
        "reviewed_bands": [
            {"frames": [a, b], "max_right_edge_px": edge, "max_bottom_px": max_y}
            for a, b, edge, max_y in REVIEWED_BANDS
        ],
        "counts": {
            "frames": target_counts["frames"],
            "boxes_before": source_counts["boxes"],
            "boxes_after": target_counts["boxes"],
            "false_vehicle_boxes_removed": len(removed),
            "track_ids_removed": dict(by_id),
        },
        "preserved_for_review": {
            "frame_804": "ambiguous wide bicycle candidate overlaps planter and pedestrian; left unchanged",
            "frames_879_893_track_9949": "moving motorcycle enters across the planter; kept as a real moving object",
            "frame_1719_and_later": "wide moving vehicle detections are outside the stationary-plant geometry and remain unchanged",
        },
        "visual_evidence": [
            "full-resolution representative frames with boxes: review/tracker_all13/gap_redetection_review/rooftop_alias_review_v92/left_roi_track_history.jpg",
            "left-edge frames around 807-815: review/tracker_all13/gap_redetection_review/rooftop_alias_review_v92/possible_extended_aliases.jpg",
        ],
        "removed": removed,
        "status": "algorithmic pseudo-label repair; still requires human review before Gold use",
    }
    (TARGET / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit["counts"], ensure_ascii=False))
    print("OUTPUT", TARGET)


if __name__ == "__main__":
    main()

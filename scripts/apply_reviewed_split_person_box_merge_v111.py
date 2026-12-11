"""Merge one visually verified split person box in NEU_003 frame 957."""
import copy
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v110"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v111"
STAGING = ROOT / "botsort_by_class_60_repaired_v111.partial"
DECISION = ROOT / "gap_redetection_review" / "split_person_box_v110_review.json"


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT} or {STAGING}")
    decision = json.loads(DECISION.read_text(encoding="utf-8"))
    assert (decision["source_version"], decision["target_version"]) == (110, 111)
    edits = decision["edits"]
    assert len(edits) == 1
    spec = edits[0]
    assert (spec["video"], spec["frame"], spec["keep_track_id"], spec["drop_track_id"]) == ("neu_003", 957, 60276, 60786)
    source_files = sorted(SOURCE.glob("*.jsonl"))
    assert len(source_files) == 13
    STAGING.mkdir()
    videos = frames = input_boxes = output_boxes = 0
    changed_frames = []
    for src_path in source_files:
        video = src_path.stem
        videos += 1
        with src_path.open(encoding="utf-8") as src, (STAGING / src_path.name).open("w", encoding="utf-8", newline="\n") as dst:
            for frame_index, line in enumerate(src):
                before = json.loads(line)
                if int(before.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame: {video}:{frame_index}")
                input_boxes += len(before["detections"])
                after = copy.deepcopy(before)
                if video == "neu_003" and frame_index == 957:
                    rows = after["detections"]
                    by_id = defaultdict(list)
                    for row in rows:
                        if row.get("track_id") is not None:
                            by_id[row["track_id"]].append(row)
                    if len(by_id[60276]) != 1 or len(by_id[60786]) != 1:
                        raise AssertionError("Expected exactly one observation for both reviewed IDs")
                    keeper, fragment = by_id[60276][0], by_id[60786][0]
                    if keeper.get("class") != "person" or fragment.get("class") != "person":
                        raise AssertionError("Reviewed pair is no longer person/person")
                    if keeper["xyxy"] != spec["keep_box_before"] or fragment["xyxy"] != spec["fragment_box"]:
                        raise AssertionError("Source boxes do not match the reviewed frame")
                    x1, y1, x2, y2 = keeper["xyxy"]
                    a1, b1, a2, b2 = fragment["xyxy"]
                    keeper["xyxy"] = [min(x1, a1), min(y1, b1), max(x2, a2), max(y2, b2)]
                    after["detections"] = [row for row in rows if row.get("track_id") != 60786]
                    if keeper["xyxy"] != spec["merged_box"]:
                        raise AssertionError("Merged box differs from reviewed union")
                    changed_frames.append({"video": video, "frame": frame_index, "kept_id": 60276,
                                           "removed_duplicate_fragment_id": 60786,
                                           "box_before": spec["keep_box_before"],
                                           "fragment_box": spec["fragment_box"],
                                           "box_after": keeper["xyxy"],
                                           "confidence_preserved": keeper["conf"]})
                ids = [row.get("track_id") for row in after["detections"] if row.get("track_id") is not None]
                if len(ids) != len(set(ids)):
                    raise AssertionError(f"Duplicate tracked ID at {video}:{frame_index}")
                if before != after:
                    if (video, frame_index) != ("neu_003", 957):
                        raise AssertionError(f"Unexpected changed frame: {video}:{frame_index}")
                output_boxes += len(after["detections"])
                frames += 1
                dst.write(json.dumps(after, ensure_ascii=False, separators=(",", ":")) + "\n")
            if src.readline():
                raise AssertionError(f"Unread source tail: {video}")
    if (videos, frames, input_boxes, output_boxes) != (13, 26667, 2172962, 2172961):
        raise AssertionError(f"Unexpected totals: {videos=} {frames=} {input_boxes=} {output_boxes=}")
    if len(changed_frames) != 1:
        raise AssertionError(f"Expected one edited frame, got {len(changed_frames)}")
    audit = {
        "status": "passed", "version": 111, "parent_version": 110,
        "videos": videos, "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes,
        "annotation_rows_removed": 1, "frames_with_box_geometry_updated": 1,
        "changes": changed_frames,
        "checks": [
            "all 13 videos and 26,667 canonical frame mappings retained",
            "only NEU_003 frame 957 changed",
            "the one-frame fragment was visually reviewed against the source and neighboring trajectory",
            "keeper confidence, class, ID, and all non-box fields preserved",
            "the two partial boxes were replaced by their union under the continuous keeper ID",
            "no tracked ID is duplicated within a frame",
        ],
        "evidence": "gap_redetection_review/split_person_box_v110_review/neu_003_frame957_before_after.jpg",
        "human_review_required": True,
    }
    payload = json.dumps(audit, ensure_ascii=False, indent=2)
    (STAGING / "audit.json").write_text(payload, encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(payload, encoding="utf-8")
    STAGING.replace(OUTPUT)
    print(json.dumps({k: audit[k] for k in ("status", "version", "videos", "frames", "input_boxes", "output_boxes", "annotation_rows_removed", "frames_with_box_geometry_updated", "changes")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

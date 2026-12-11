"""Compare V103 to V102 and prove only the reviewed mappings/removals changed."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
PARENT = ROOT / "botsort_by_class_60_repaired_v102"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v103"

MERGES = [
    {"video": "hust_001", "class": "person", "from_id": 56004, "to_id": 62400, "count": 148},
    {"video": "vutm_002", "class": "person", "from_id": 89562, "to_id": 66744, "count": 57},
    {"video": "vutm_001", "class": "person", "from_id": 130878, "to_id": 127476, "count": 14},
    {"video": "vutm_002", "class": "person", "from_id": 16056, "to_id": 14076, "count": 35},
    {"video": "neu_002", "class": "motorcycle", "from_id": 8575, "to_id": 5887, "count": 27},
    {"video": "neu_003", "class": "person", "from_id": 63126, "to_id": 60132, "count": 7},
]
REMOVALS = [
    {"video": "huce_001", "class": "person", "track_id": 4884, "frames": [204, 205, 206, 207]},
    {"video": "hust_001", "class": "car", "track_id": 5390, "frames": [1566]},
    {"video": "ptit_002", "class": "person", "track_id": 8358, "frames": [973, 974, 975]},
]


def main():
    merge_by_video = defaultdict(list)
    remove_by_video = defaultdict(list)
    for item in MERGES:
        merge_by_video[item["video"]].append(item)
    for item in REMOVALS:
        remove_by_video[item["video"]].append(item)

    videos = frames = input_boxes = output_boxes = changed = removed = 0
    changed_frames = defaultdict(list)
    removed_frames = defaultdict(list)
    for parent_path in sorted(PARENT.glob("*.jsonl")):
        video = parent_path.stem
        child_path = OUTPUT / parent_path.name
        if not child_path.is_file():
            raise FileNotFoundError(child_path)
        videos += 1
        with parent_path.open(encoding="utf-8") as parent_stream, child_path.open(encoding="utf-8") as child_stream:
            for frame_index, (parent_line, child_line) in enumerate(zip(parent_stream, child_stream)):
                parent = json.loads(parent_line)
                child = json.loads(child_line)
                if parent.get("canonical_frame_index") != child.get("canonical_frame_index"):
                    raise AssertionError(f"Frame mapping changed at {video}:{frame_index}")
                expected = []
                frame_removed_ids = set()
                frame_changed_ids = set()
                for row in parent["detections"]:
                    removal = next((x for x in remove_by_video[video] if row.get("track_id") == x["track_id"]), None)
                    if removal is not None:
                        if row.get("class") != removal["class"] or frame_index not in removal["frames"]:
                            raise AssertionError(f"Unexpected removal source at {video}:{frame_index}")
                        if removal["track_id"] in frame_removed_ids:
                            raise AssertionError(f"Duplicate removal source in frame {video}:{frame_index}")
                        frame_removed_ids.add(removal["track_id"])
                        removed_frames[(video, removal["track_id"])].append(frame_index)
                        continue

                    merge = next((x for x in merge_by_video[video] if row.get("track_id") == x["from_id"]), None)
                    item = dict(row)
                    if merge is not None:
                        if row.get("class") != merge["class"]:
                            raise AssertionError(f"Unexpected merge class at {video}:{frame_index}")
                        if any(r.get("track_id") == merge["to_id"] for r in expected):
                            raise AssertionError(f"Same-frame collision for {merge} at {frame_index}")
                        item["track_id"] = merge["to_id"]
                        frame_changed_ids.add(merge["from_id"])
                        changed_frames[(video, merge["from_id"])].append(frame_index)
                    expected.append(item)
                if child["detections"] != expected:
                    raise AssertionError(f"Unexpected annotation change at {video}:{frame_index}")
                for merge in merge_by_video[video]:
                    if sum(row.get("track_id") == merge["to_id"] for row in child["detections"]) > 1:
                        raise AssertionError(f"Repeated canonical ID box after merge at {video}:{frame_index}")
                if parent["detections"] != child["detections"]:
                    # Count rows that changed or were removed, not whole changed frames.
                    changed += len(frame_changed_ids)
                    removed += len(frame_removed_ids)
                input_boxes += len(parent["detections"])
                output_boxes += len(child["detections"])
                frames += 1
            if parent_stream.readline() or child_stream.readline():
                raise AssertionError(f"Frame count changed in {video}")

    if videos != 13 or frames != 26667 or input_boxes != 2174343 or output_boxes != 2174335:
        raise AssertionError(f"Unexpected totals: {videos=} {frames=} {input_boxes=} {output_boxes=}")
    if changed != sum(x["count"] for x in MERGES) or removed != 8:
        raise AssertionError(f"Unexpected edits: {changed=} {removed=}")
    for item in REMOVALS:
        if removed_frames[(item["video"], item["track_id"])] != item["frames"]:
            raise AssertionError(f"Unexpected removed frames for {item}")
    for item in MERGES:
        actual = changed_frames[(item["video"], item["from_id"])]
        if len(actual) != item["count"] or len(actual) != len(set(actual)):
            raise AssertionError(f"Unexpected merge observations for {item}: {len(actual)}")

    report = {
        "status": "passed",
        "source_version": 102,
        "version": 103,
        "videos": videos,
        "frames": frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "merged_track_id_observations": changed,
        "removed_false_positive_observations": removed,
        "checks": [
            "V103 differs from V102 only by the six listed track-ID mappings and three visually confirmed background-track removals",
            "all remapped rows preserve class, box, confidence, order, and canonical frame",
            "all removed rows match reviewed video, class, track ID, and exact frame list",
            "no source ID collision with its keeper occurred before or after a merge",
            "no canonical ID is duplicated within a frame after the merges",
        ],
        "merges": [dict(x, changed_frames=changed_frames[(x["video"], x["from_id"])]) for x in MERGES],
        "removals": [dict(x, removed_frames=removed_frames[(x["video"], x["track_id"])]) for x in REMOVALS],
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

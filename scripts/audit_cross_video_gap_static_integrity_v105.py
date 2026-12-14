"""Verify V105 differs from V104 only by four merges and two exact removals."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
PARENT = ROOT / "botsort_by_class_60_repaired_v104"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v105"
MERGES = [
    {"video": "vutm_002", "class": "motorcycle", "from_id": 10771, "to_id": 7855, "count": 58},
    {"video": "hust_002", "class": "motorcycle", "from_id": 12937, "to_id": 14413, "count": 124},
    {"video": "neu_002", "class": "person", "from_id": 35106, "to_id": 36528, "count": 28},
    {"video": "vutm_001", "class": "person", "from_id": 81162, "to_id": 77946, "count": 9},
]
REMOVALS = [
    {"video": "hust_003", "class": "person", "track_id": 8436, "frames": [235, 236, 237]},
    {"video": "hust_003", "class": "person", "track_id": 38754, "frames": [1322, 1323, 1324, 1325, 1326]},
]


def main():
    merges_by_video = defaultdict(list)
    removals_by_video = defaultdict(list)
    for x in MERGES:
        merges_by_video[x["video"]].append(x)
    for x in REMOVALS:
        removals_by_video[x["video"]].append(x)

    videos = frames = input_boxes = output_boxes = changed = removed = 0
    changed_frames = defaultdict(list)
    removed_frames = defaultdict(list)
    for p in sorted(PARENT.glob("*.jsonl")):
        video = p.stem
        q = OUTPUT / p.name
        if not q.is_file():
            raise FileNotFoundError(q)
        videos += 1
        with p.open(encoding="utf-8") as ps, q.open(encoding="utf-8") as qs:
            for fi, (pl, ql) in enumerate(zip(ps, qs)):
                before, after = json.loads(pl), json.loads(ql)
                if before.get("canonical_frame_index") != after.get("canonical_frame_index"):
                    raise AssertionError(f"Frame mapping changed: {video}:{fi}")
                expected = []
                for row in before["detections"]:
                    rem = next((r for r in removals_by_video[video] if row.get("track_id") == r["track_id"]), None)
                    if rem is not None:
                        if row.get("class") != rem["class"] or fi not in rem["frames"]:
                            raise AssertionError(f"Unexpected false-track removal source: {video}:{fi}")
                        removed_frames[(video, rem["track_id"])].append(fi)
                        removed += 1
                        continue
                    merge = next((m for m in merges_by_video[video] if row.get("track_id") == m["from_id"]), None)
                    item = dict(row)
                    if merge is not None:
                        if row.get("class") != merge["class"]:
                            raise AssertionError(f"Unexpected class before remap: {video}:{fi}")
                        item["track_id"] = merge["to_id"]
                        changed_frames[(video, merge["from_id"])].append(fi)
                        changed += 1
                    expected.append(item)
                if after["detections"] != expected:
                    raise AssertionError(f"Unexpected detection change: {video}:{fi}")
                for merge in merges_by_video[video]:
                    if sum(x.get("track_id") == merge["to_id"] for x in after["detections"]) > 1:
                        raise AssertionError(f"Duplicate canonical ID after remap: {video}:{fi}")
                input_boxes += len(before["detections"])
                output_boxes += len(after["detections"])
                frames += 1
            if ps.readline() or qs.readline():
                raise AssertionError(f"Frame count changed in {video}")
    if (videos, frames, input_boxes, output_boxes) != (13, 26667, 2174238, 2174230):
        raise AssertionError(f"Unexpected totals: {videos=} {frames=} {input_boxes=} {output_boxes=}")
    if changed != 219 or removed != 8:
        raise AssertionError(f"Unexpected edit counts: {changed=} {removed=}")
    for x in MERGES:
        fs = changed_frames[(x["video"], x["from_id"])]
        if len(fs) != x["count"] or len(fs) != len(set(fs)):
            raise AssertionError(f"Unexpected remap rows for {x}: {len(fs)}")
    for x in REMOVALS:
        if removed_frames[(x["video"], x["track_id"])] != x["frames"]:
            raise AssertionError(f"Unexpected removal frames for {x}")

    report = {
        "status": "passed",
        "source_version": 104,
        "version": 105,
        "videos": videos,
        "frames": frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "merged_track_id_observations": changed,
        "removed_false_positive_observations": removed,
        "checks": [
            "V105 differs from V104 only by the four listed track-ID mappings and two exact HUST_003 false-track removals",
            "all retained boxes, classes, confidence, order, and canonical frame mapping are unchanged",
            "all removed rows match the reviewed exact videos, classes, track IDs, and frame lists",
            "no canonical ID occurs more than once in a frame after remapping",
        ],
        "merges": [dict(x, changed_frames=changed_frames[(x["video"], x["from_id"])]) for x in MERGES],
        "removals": [dict(x, removed_frames=removed_frames[(x["video"], x["track_id"])]) for x in REMOVALS],
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

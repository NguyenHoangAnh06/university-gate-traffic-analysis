"""Apply reviewer-confirmed ID-flicker and fixed-background repairs across clips."""

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v102"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v103"

# Full-lifetime visual review: gap_redetection_review/high_coverage_reacquisition_v99/
# top15_lifecycle_review_v100.md and .json. These are complete alternate tracks,
# not only the bridge observations.
MERGES = [
    {"video": "hust_001", "class": "person", "from_id": 56004, "to_id": 62400, "count": 148, "first": 1521, "last": 1724, "ranks": [2]},
    {"video": "vutm_002", "class": "person", "from_id": 89562, "to_id": 66744, "count": 57, "first": 2288, "last": 2360, "ranks": [5]},
    {"video": "vutm_001", "class": "person", "from_id": 130878, "to_id": 127476, "count": 14, "first": 2517, "last": 2531, "ranks": [6]},
    {"video": "vutm_002", "class": "person", "from_id": 16056, "to_id": 14076, "count": 35, "first": 468, "last": 524, "ranks": [7]},
    {"video": "neu_002", "class": "motorcycle", "from_id": 8575, "to_id": 5887, "count": 27, "first": 132, "last": 167, "ranks": [8, 9]},
    {"video": "neu_003", "class": "person", "from_id": 63126, "to_id": 60132, "count": 7, "first": 983, "last": 989, "ranks": [13]},
]

# Source-frame review: gap_redetection_review/short_track_noise_review_v101_targeted/
# review_notes.md and review_outcomes.json. Only exact, visually confirmed false
# detections are removed; all other short tracks remain.
REMOVALS = [
    {"video": "huce_001", "class": "person", "track_id": 4884, "count": 4, "frames": [204, 205, 206, 207], "reason": "fixed roadside sign support; no person in any frame"},
    {"video": "hust_001", "class": "car", "track_id": 5390, "count": 1, "frames": [1566], "reason": "illuminated roadside sign/fixture; no vehicle"},
    {"video": "ptit_002", "class": "person", "track_id": 8358, "count": 3, "frames": [973, 974, 975], "reason": "fixed signpost/tree support; no person in any frame"},
]

EXPECTED_VIDEOS = 13
EXPECTED_FRAMES = 26667
EXPECTED_INPUT_BOXES = 2174343


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != EXPECTED_VIDEOS:
        raise RuntimeError(f"Expected {EXPECTED_VIDEOS} source videos, got {len(paths)}")
    OUTPUT.mkdir(parents=True)

    merges_by_video = defaultdict(list)
    removals_by_video = defaultdict(list)
    for item in MERGES:
        merges_by_video[item["video"]].append(item)
    for item in REMOVALS:
        removals_by_video[item["video"]].append(item)

    videos = frames = input_boxes = output_boxes = changed = removed = 0
    merge_counts = defaultdict(list)
    removal_frames = defaultdict(list)
    for source_path in paths:
        video = source_path.stem
        output_path = OUTPUT / source_path.name
        videos += 1
        with source_path.open(encoding="utf-8") as src, output_path.open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record["canonical_frame_index"]) != frame_index:
                    raise RuntimeError(f"Noncanonical frame: {source_path.name}:{frame_index}")
                rows = record["detections"]
                input_boxes += len(rows)
                keep_rows = []
                removed_here = set()

                for row in rows:
                    remove_match = next((r for r in removals_by_video[video]
                                         if row.get("track_id") == r["track_id"]), None)
                    if remove_match is not None:
                        if row.get("class") != remove_match["class"]:
                            raise RuntimeError(f"Unexpected class for removal {video}/{remove_match['track_id']} at {frame_index}")
                        if frame_index not in remove_match["frames"] or remove_match["track_id"] in removed_here:
                            raise RuntimeError(f"Unexpected repeated/out-of-range removal at {video}:{frame_index}")
                        removed_here.add(remove_match["track_id"])
                        removal_frames[(video, remove_match["track_id"])].append(frame_index)
                        removed += 1
                        continue

                    merge_match = next((m for m in merges_by_video[video]
                                        if row.get("track_id") == m["from_id"]), None)
                    if merge_match is not None:
                        if row.get("class") != merge_match["class"]:
                            raise RuntimeError(f"Unexpected class for merge {video}/{merge_match['from_id']} at {frame_index}")
                        if any(existing.get("track_id") == merge_match["to_id"] for existing in keep_rows):
                            raise RuntimeError(f"Same-frame ID collision before merge {video}:{frame_index}")
                        row["track_id"] = merge_match["to_id"]
                        merge_counts[(video, merge_match["from_id"])].append(frame_index)
                        changed += 1
                    keep_rows.append(row)

                record["detections"] = keep_rows
                output_boxes += len(keep_rows)
                frames += 1
                dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    if videos != EXPECTED_VIDEOS or frames != EXPECTED_FRAMES or input_boxes != EXPECTED_INPUT_BOXES:
        raise RuntimeError(f"Unexpected source totals: videos={videos}, frames={frames}, boxes={input_boxes}")
    if changed != sum(m["count"] for m in MERGES):
        raise RuntimeError(f"Unexpected merge count: {changed}")
    if removed != sum(r["count"] for r in REMOVALS):
        raise RuntimeError(f"Unexpected removal count: {removed}")

    for merge in MERGES:
        actual = merge_counts[(merge["video"], merge["from_id"])]
        if len(actual) != merge["count"] or min(actual) != merge["first"] or max(actual) != merge["last"]:
            raise RuntimeError(f"Unexpected source lifetime for merge {merge}: {len(actual)} detections")
        if actual != sorted(set(actual)):
            raise RuntimeError(f"Repeated source ID observation in a frame: {merge}")
    for removal in REMOVALS:
        actual = removal_frames[(removal["video"], removal["track_id"])]
        if actual != removal["frames"]:
            raise RuntimeError(f"Unexpected removal frames for {removal}: {actual}")

    report = {
        "status": "created_pending_integrity_audit",
        "version": 103,
        "parent_version": 102,
        "videos": videos,
        "frames": frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "merged_observations": changed,
        "removed_false_positive_observations": removed,
        "merges": [dict(item, changed_frames=merge_counts[(item["video"], item["from_id"])]) for item in MERGES],
        "removals": [dict(item) for item in REMOVALS],
        "evidence": {
            "merge_review": "gap_redetection_review/high_coverage_reacquisition_v99/top15_lifecycle_review_v100.md",
            "short_track_review": "gap_redetection_review/short_track_noise_review_v101_targeted/review_notes.md",
        },
        "notes": "Verified ID mappings were applied across six clip/object pairs. Three exact fixed-background false-positive tracks were removed. No thresholds, boxes, confidence values, or retained class labels were changed.",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"videos": videos, "frames": frames, "input_boxes": input_boxes,
                      "output_boxes": output_boxes, "merged": changed, "removed": removed}, ensure_ascii=False))
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()

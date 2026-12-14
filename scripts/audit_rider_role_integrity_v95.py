"""Cross-check V95 rider tags against V94 without changing either version."""

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review/tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v94"
DEST = ROOT / "botsort_by_class_60_repaired_v95"
PROPOSALS = ROOT / "gap_redetection_review/unlinked_rider_tracks_v95.json"


def main():
    proposals = json.loads(PROPOSALS.read_text(encoding="utf-8"))
    expected = {}
    expected_segments = 0
    for video, info in proposals["videos"].items():
        per_frame = defaultdict(dict)
        for segment in info["strict"]:
            expected_segments += 1
            pid, bid = segment["person_track_id"], segment["motorcycle_track_id"]
            for frame_index in range(segment["start"], segment["end"] + 1):
                if pid in per_frame[frame_index] and per_frame[frame_index][pid] != bid:
                    raise AssertionError(f"Conflicting proposal {video}:{frame_index}:{pid}")
                per_frame[frame_index][pid] = bid
        expected[video] = per_frame

    totals = Counter()
    allowed = {"role_review", "rider_vehicle_track_id", "pedestrian_count_eligible"}
    for source_path in sorted(SOURCE.glob("*.jsonl")):
        video = source_path.stem
        dest_path = DEST / source_path.name
        frame_count = 0
        with source_path.open(encoding="utf-8") as old, dest_path.open(encoding="utf-8") as new:
            for frame_index, (old_line, new_line) in enumerate(zip(old, new, strict=True)):
                before, after = json.loads(old_line), json.loads(new_line)
                if before["canonical_frame_index"] != after["canonical_frame_index"]:
                    raise AssertionError(f"Frame index changed: {video}:{frame_index}")
                old_rows, new_rows = before["detections"], after["detections"]
                if len(old_rows) != len(new_rows):
                    raise AssertionError(f"Box count changed: {video}:{frame_index}")
                expected_people = expected.get(video, {}).get(frame_index, {})
                checked = set()
                new_by_track = {row.get("track_id"): row for row in new_rows if row.get("track_id") is not None}
                if len(new_by_track) != sum(row.get("track_id") is not None for row in new_rows):
                    raise AssertionError(f"Duplicate track ID in V95: {video}:{frame_index}")
                for before_row, after_row in zip(old_rows, new_rows, strict=True):
                    pid = before_row.get("track_id")
                    bike_id = expected_people.get(pid)
                    if bike_id is None:
                        if before_row != after_row:
                            raise AssertionError(f"Unrequested box change: {video}:{frame_index}:{pid}")
                        continue
                    expected_row = dict(before_row)
                    expected_row["role_review"] = "rider_candidate"
                    expected_row["rider_vehicle_track_id"] = bike_id
                    expected_row["pedestrian_count_eligible"] = False
                    if after_row != expected_row:
                        raise AssertionError(f"Unexpected rider row change: {video}:{frame_index}:{pid}")
                    bike = new_by_track.get(bike_id)
                    if bike is None or bike["class"] != "motorcycle":
                        raise AssertionError(f"Dangling rider link: {video}:{frame_index}:{pid}->{bike_id}")
                    if before_row["class"] != "person":
                        raise AssertionError(f"Rider proposal was not a person: {video}:{frame_index}:{pid}")
                    checked.add(pid)
                    totals["rider_person_boxes"] += 1
                if checked != set(expected_people):
                    raise AssertionError(f"Missing rider tags: {video}:{frame_index}")
                totals["frames"] += 1
                totals["boxes"] += len(new_rows)
                frame_count += 1
        totals["videos"] += 1

    if totals["videos"] != 13 or totals["frames"] != 26_667 or totals["boxes"] != 2_174_344:
        raise AssertionError(f"Unexpected dataset shape: {dict(totals)}")
    if totals["rider_person_boxes"] != 2_068:
        raise AssertionError(f"Unexpected rider-role update count: {dict(totals)}")
    result = {
        "status": "passed",
        "videos": totals["videos"],
        "frames": totals["frames"],
        "boxes": totals["boxes"],
        "rider_person_boxes": totals["rider_person_boxes"],
        "strict_segments": expected_segments,
        "checks": [
            "all frame counts, box counts, detection order, IDs, classes, and geometry match V94",
            "only the 2,068 proposed person boxes have rider-role metadata changes",
            "every rider link points to an existing motorcycle track in the same frame",
        ],
    }
    (DEST / "role_integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

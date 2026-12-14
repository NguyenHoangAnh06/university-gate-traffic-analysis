"""Repair repeated trackless motorcycle duplicates and rider-linked tracks on V89."""
from __future__ import annotations

import json
import shutil
import statistics
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v89"
TARGET = ROOT / "botsort_by_class_60_repaired_v90"
RIDER_AUDIT = ROOT / "untracked_motorcycle_rider_review_v89" / "audit.json"
VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle", "bicycle"}

# Trackless detections fully nested in one stable motorcycle track throughout
# the candidate run. The persistent ID, geometry, and stronger confidence
# identify them as duplicate detections of that existing object.
DUPLICATE_GROUPS = {
    "neu_001": [(912, 14, 20, 67), (26496, 523, 528, 17785), (107820, 1739, 1746, 112705)],
    "neu_002": [(39414, 677, 682, 27493), (36492, 705, 712, 27619),
                (36492, 715, 721, 27619), (44790, 769, 775, 31213),
                (67194, 1268, 1274, 47281)],
    "vutm_001": [(26550, 547, 559, 14503)],
}

# These eight segments have unique rider geometry, sustained motion, and no
# same-frame overlap with an existing tracked vehicle. IDs are allocated above
# each video's current maximum and boxes themselves are not changed.
RELINK_GROUPS = {
    "hust_003": [(27360, 911, 916)],
    "vutm_001": [(23106, 454, 459), (42894, 900, 906), (82200, 1624, 1635),
                 (87486, 1703, 1713), (125166, 2415, 2421)],
    "vutm_002": [(70140, 1917, 1927), (70620, 1981, 1987)],
}


def area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def iou(a: list[float], b: list[float]) -> float:
    inter = intersection(a, b)
    denom = area(a) + area(b) - inter
    return inter / denom if denom else 0.0


def overlap_of_smaller(a: list[float], b: list[float]) -> float:
    denom = min(area(a), area(b))
    return intersection(a, b) / denom if denom else 0.0


def find_person(rows: list[dict], person_id: int) -> dict | None:
    matches = [r for r in rows if r.get("class") == "person" and r.get("track_id") == person_id]
    if len(matches) > 1:
        raise ValueError(f"duplicate person track {person_id} in one frame")
    return matches[0] if matches else None


def rider_bike_candidates(rows: list[dict], person: dict) -> list[dict]:
    x, y, u, v = person["xyxy"]
    height = v - y
    center_x = (x + u) / 2
    options = []
    for row in rows:
        if row.get("class") != "motorcycle" or row.get("track_id") is not None or row.get("conf", 0) < 0.14:
            continue
        a, b, c, d = row["xyxy"]
        width, bike_height = c - a, d - b
        if width < 18 or bike_height < 18 or not 0.65 <= height / bike_height <= 2.8:
            continue
        if abs(center_x - (a + c) / 2) > 0.30 * width:
            continue
        if not 0.27 <= (v - b) / bike_height <= 0.93 or b - y < 0.30 * height:
            continue
        options.append(row)
    return options


def frame_dict(line: str) -> dict:
    return json.loads(line)


def read_candidate_index(report: dict, video: str, person: int, start: int, end: int) -> None:
    entries = report.get(video, [])
    if not any((r["person"], r["start"], r["end"]) == (person, start, end) for r in entries):
        raise ValueError(f"candidate group missing from V89 audit: {video} person={person} {start}-{end}")


def main() -> None:
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)
    if TARGET.exists():
        raise FileExistsError(f"refusing to overwrite {TARGET}")
    rider_report = json.loads(RIDER_AUDIT.read_text(encoding="utf-8-sig"))

    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise ValueError(f"expected 13 source videos, got {len(source_files)}")
    TARGET.mkdir()

    source_box_count = 0
    output_box_count = 0
    frame_count = 0
    audit_videos = {}

    for source_path in source_files:
        video = source_path.stem
        duplicate_specs = DUPLICATE_GROUPS.get(video, [])
        relink_specs = RELINK_GROUPS.get(video, [])
        for person, start, end, _ in duplicate_specs:
            read_candidate_index(rider_report, video, person, start, end)
        for person, start, end in relink_specs:
            read_candidate_index(rider_report, video, person, start, end)

        if not duplicate_specs and not relink_specs:
            shutil.copy2(source_path, TARGET / source_path.name)
            with source_path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    frame_count += 1
                    n = len(frame_dict(line)["detections"])
                    source_box_count += n
                    output_box_count += n
            continue

        # Keep each untouched line byte-for-byte; only changed frames are serialized.
        lines = source_path.read_text(encoding="utf-8").splitlines(keepends=True)
        frames = [frame_dict(line) for line in lines]
        remove_indices: dict[int, set[int]] = {}
        assigned: dict[int, list[dict]] = {}
        video_audit = {"removed_duplicates": [], "assigned_ids": []}
        track_counts = Counter(
            row["track_id"]
            for frame in frames
            for row in frame["detections"]
            if row.get("track_id") is not None
        )
        numeric_ids = [int(tid) for tid in track_counts]
        next_id = max(numeric_ids, default=-1) + 1

        for person_id, start, end, expected_track_id in duplicate_specs:
            evidence = []
            for frame_index in range(start, end + 1):
                rows = frames[frame_index]["detections"]
                person = find_person(rows, person_id)
                if person is None:
                    raise ValueError(f"missing person {person_id} at {video}:{frame_index}")
                candidates = rider_bike_candidates(rows, person)
                if len(candidates) != 1:
                    raise ValueError(f"expected one duplicate candidate, got {len(candidates)} at {video}:{frame_index}")
                candidate = candidates[0]
                candidate_index = next(i for i, row in enumerate(rows) if row is candidate)
                keepers = [r for r in rows if r.get("class") == "motorcycle" and r.get("track_id") is not None]
                keeper = max(keepers, key=lambda r: iou(candidate["xyxy"], r["xyxy"]), default=None)
                if keeper is None or keeper["track_id"] != expected_track_id:
                    raise ValueError(f"keeper identity changed at {video}:{frame_index}")
                score = iou(candidate["xyxy"], keeper["xyxy"])
                containment = overlap_of_smaller(candidate["xyxy"], keeper["xyxy"])
                if score < 0.20 or containment < 0.80:
                    raise ValueError(f"duplicate geometry weak at {video}:{frame_index}: {score:.3f}/{containment:.3f}")
                evidence.append({
                    "frame": frame_index,
                    "removed": candidate,
                    "keeper_track_id": expected_track_id,
                    "keeper_conf": keeper.get("conf"),
                    "iou": round(score, 4),
                    "containment_of_smaller": round(containment, 4),
                })
                remove_indices.setdefault(frame_index, set()).add(candidate_index)
            if track_counts[expected_track_id] < 14:
                raise ValueError(f"keeper track {expected_track_id} is not persistent")
            wins = sum(e["keeper_conf"] > e["removed"].get("conf", 0) for e in evidence)
            if wins <= len(evidence) // 2:
                raise ValueError(f"keeper is not confidence-dominant: {video}:{person_id}")
            video_audit["removed_duplicates"].append({
                "person_track_id": person_id,
                "start": start,
                "end": end,
                "keeper_track_id": expected_track_id,
                "frames": len(evidence),
                "keeper_higher_confidence_frames": wins,
                "min_iou": min(e["iou"] for e in evidence),
                "min_containment": min(e["containment_of_smaller"] for e in evidence),
                "evidence": evidence,
            })

        for person_id, start, end in relink_specs:
            track_id = next_id
            next_id += 1
            evidence = []
            for frame_index in range(start, end + 1):
                rows = frames[frame_index]["detections"]
                person = find_person(rows, person_id)
                if person is None:
                    raise ValueError(f"missing person {person_id} at {video}:{frame_index}")
                candidates = rider_bike_candidates(rows, person)
                if len(candidates) != 1:
                    raise ValueError(f"expected one rider candidate, got {len(candidates)} at {video}:{frame_index}")
                candidate = candidates[0]
                candidate_index = next(i for i, row in enumerate(rows) if row is candidate)
                if any(row.get("track_id") == track_id for row in rows):
                    raise ValueError(f"new ID collision at {video}:{frame_index}")
                same_class_overlaps = [
                    iou(candidate["xyxy"], row["xyxy"])
                    for row in rows
                    if row.get("track_id") is not None and row.get("class") == "motorcycle"
                ]
                if max(same_class_overlaps, default=0.0) >= 0.15:
                    raise ValueError(f"candidate conflicts with a tracked motorcycle at {video}:{frame_index}")
                candidate["track_id"] = track_id
                candidate["track_repair"] = "rider_motion_reassociated_v90"
                assigned.setdefault(frame_index, []).append(candidate)
                evidence.append({"frame": frame_index, "conf": candidate.get("conf"), "xyxy": candidate["xyxy"]})
            confidences = [e["conf"] for e in evidence]
            video_audit["assigned_ids"].append({
                "person_track_id": person_id,
                "start": start,
                "end": end,
                "assigned_track_id": track_id,
                "frames": len(evidence),
                "confidence_min": min(confidences),
                "confidence_median": statistics.median(confidences),
                "evidence": evidence,
            })

        out_lines = []
        before = after = 0
        for frame_index, (line, frame) in enumerate(zip(lines, frames)):
            rows = frame["detections"]
            before += len(rows)
            deleted = remove_indices.get(frame_index, set())
            if deleted:
                rows = [row for i, row in enumerate(rows) if i not in deleted]
                frame["detections"] = rows
            after += len(rows)
            if deleted or assigned.get(frame_index):
                ending = "\n" if line.endswith("\n") else ""
                out_lines.append(json.dumps(frame, ensure_ascii=False, separators=(",", ":")) + ending)
            else:
                out_lines.append(line)
            frame_count += 1
        source_box_count += before
        output_box_count += after
        (TARGET / source_path.name).write_text("".join(out_lines), encoding="utf-8", newline="")
        if video_audit["removed_duplicates"] or video_audit["assigned_ids"]:
            audit_videos[video] = {
                "frames": len(lines),
                "boxes_before": before,
                "boxes_after": after,
                **video_audit,
            }
        print(video, "removed", sum(x["frames"] for x in video_audit["removed_duplicates"]),
              "relinked", sum(x["frames"] for x in video_audit["assigned_ids"]), flush=True)

    expected_removed = sum(end - start + 1 for groups in DUPLICATE_GROUPS.values()
                           for _, start, end, _ in groups)
    expected_assigned = sum(end - start + 1 for groups in RELINK_GROUPS.values()
                            for _, start, end in groups)
    if expected_removed != 69 or expected_assigned != 67:
        raise AssertionError(f"unexpected planned changes: removed={expected_removed}, assigned={expected_assigned}")
    if frame_count != 26667 or output_box_count != source_box_count - expected_removed:
        raise AssertionError(f"count mismatch: frames={frame_count}, boxes={source_box_count}->{output_box_count}")

    audit = {
        "source_version": 89,
        "version": 90,
        "method": (
            "remove trackless motorcycle detections nested in one persistent, confidence-dominant "
            "same-class track; assign new IDs to rider-linked moving motorcycle detections only "
            "when no tracked vehicle overlaps the candidate"
        ),
        "counts": {
            "frames": frame_count,
            "boxes_before": source_box_count,
            "boxes_after": output_box_count,
            "trackless_duplicates_removed": expected_removed,
            "track_ids_assigned": expected_assigned,
            "new_tracks": sum(len(groups) for groups in RELINK_GROUPS.values()),
        },
        "videos": audit_videos,
        "ambiguous_sequences_kept": [
            {"video": "neu_002", "person_track_id": 50994, "start": 914, "end": 920},
            {"video": "neu_002", "person_track_id": 55170, "start": 971, "end": 983},
            {"video": "vutm_002", "person_track_id": 76026, "start": 2035, "end": 2042},
        ],
        "status": "algorithmic pseudo-label repair; still requires human review before Gold use",
    }
    (TARGET / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit["counts"], ensure_ascii=False))
    print("OUTPUT", TARGET)


if __name__ == "__main__":
    main()

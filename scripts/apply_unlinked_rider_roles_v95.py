"""Create V95 with strict, visually reviewed rider-role proposals from V94."""

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review/tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v94"
DEST = ROOT / "botsort_by_class_60_repaired_v95"
TEMP = ROOT / "botsort_by_class_60_repaired_v95.partial"
PROPOSALS = ROOT / "gap_redetection_review/unlinked_rider_tracks_v95.json"

EXPECTED_FRAMES = 26_667
EXPECTED_BOXES = 2_174_344


def main():
    if DEST.exists() or TEMP.exists():
        raise FileExistsError(f"Refusing to overwrite {DEST} or {TEMP}")

    proposals = json.loads(PROPOSALS.read_text(encoding="utf-8"))
    if proposals["source_version"] != 94:
        raise ValueError("Rider proposals are not based on V94")

    by_video_frame = {}
    segment_counts = Counter()
    observation_count = 0
    for video, review in proposals["videos"].items():
        mapping = defaultdict(dict)
        for segment in review["strict"]:
            person = segment["person_track_id"]
            bike = segment["motorcycle_track_id"]
            start, end = segment["start"], segment["end"]
            if segment["observations"] != end - start + 1:
                raise ValueError(f"Non-contiguous strict segment: {video} {person}/{bike}")
            for frame_index in range(start, end + 1):
                existing = mapping[frame_index].get(person)
                if existing is not None and existing != bike:
                    raise ValueError(f"Conflicting rider links: {video} frame {frame_index} person {person}")
                mapping[frame_index][person] = bike
            segment_counts[video] += 1
            observation_count += segment["observations"]
        by_video_frame[video] = mapping

    if len(proposals["videos"]) != 13:
        raise ValueError(f"Expected 13 videos in proposal report, got {len(proposals['videos'])}")

    TEMP.mkdir()
    report = {
        "version": 95,
        "parent_version": 94,
        "status": "pseudo_label_role_proposals",
        "method": "strict persistent rider geometry + shared motion, with all candidate segment samples visually reviewed",
        "change": "Set rider_candidate role, motorcycle track link, and pedestrian_count_eligible=false on the matched person boxes; preserve boxes, classes, IDs, and geometry.",
        "proposal_segments": sum(segment_counts.values()),
        "proposal_person_frame_observations": observation_count,
        "videos": {},
    }
    total = Counter()
    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise ValueError(f"Expected 13 source JSONL files, got {len(files)}")

    for source_path in files:
        video = source_path.stem
        mapping = by_video_frame.get(video, {})
        counts = Counter()
        target_path = TEMP / source_path.name
        with source_path.open(encoding="utf-8") as old, target_path.open("w", encoding="utf-8", newline="\n") as new:
            for frame_index, line in enumerate(old):
                frame = json.loads(line)
                if int(frame["canonical_frame_index"]) != frame_index:
                    raise ValueError(f"Frame index mismatch: {video}:{frame_index}")
                rows = frame["detections"]
                ids = {}
                for row in rows:
                    track_id = row.get("track_id")
                    if track_id is not None:
                        if track_id in ids:
                            raise ValueError(f"Duplicate track ID in {video}:{frame_index}: {track_id}")
                        ids[track_id] = row

                changed = False
                for person_id, bike_id in mapping.get(frame_index, {}).items():
                    if person_id not in ids or bike_id not in ids:
                        raise ValueError(f"Missing linked box at {video}:{frame_index} {person_id}/{bike_id}")
                    person, bike = ids[person_id], ids[bike_id]
                    if person["class"] != "person" or bike["class"] != "motorcycle":
                        raise ValueError(f"Unexpected classes at {video}:{frame_index} {person_id}/{bike_id}")
                    if person.get("role_review") not in ("pedestrian_or_rider", "rider_candidate"):
                        raise ValueError(f"Unexpected person role at {video}:{frame_index} {person_id}")
                    current_link = person.get("rider_vehicle_track_id")
                    if current_link not in (None, bike_id):
                        raise ValueError(f"Existing conflicting rider link at {video}:{frame_index} {person_id}")
                    person["role_review"] = "rider_candidate"
                    person["rider_vehicle_track_id"] = bike_id
                    person["pedestrian_count_eligible"] = False
                    counts["rider_person_boxes_updated"] += 1
                    changed = True

                counts["frames"] += 1
                counts["boxes"] += len(rows)
                if changed:
                    new.write(json.dumps(frame, separators=(",", ":"), ensure_ascii=False) + "\n")
                else:
                    new.write(line if line.endswith("\n") else line + "\n")

        counts["rider_segments"] = segment_counts[video]
        if counts["rider_person_boxes_updated"] != sum(len(v) for v in mapping.values()):
            raise ValueError(f"Applied count mismatch in {video}")
        report["videos"][video] = dict(counts)
        total.update(counts)
        print(video, dict(counts), flush=True)

    if (total["frames"], total["boxes"]) != (EXPECTED_FRAMES, EXPECTED_BOXES):
        raise ValueError(f"Unexpected V95 dataset size: {total['frames']} frames, {total['boxes']} boxes")
    if total["rider_person_boxes_updated"] != observation_count:
        raise ValueError("Applied rider-person box count does not match strict proposal observations")
    report["total"] = dict(total)
    (TEMP / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    TEMP.rename(DEST)
    print("V95", json.dumps(report["total"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

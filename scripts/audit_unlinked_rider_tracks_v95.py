"""Find persistent rider/person tracks that still lack a motorcycle link."""

import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review/tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v94"
OUTPUT = ROOT / "gap_redetection_review/unlinked_rider_tracks_v95.json"


def rider_geometry(person, bike):
    x, y, u, v = person["xyxy"]
    a, b, c, d = bike["xyxy"]
    person_height = v - y
    bike_width, bike_height = c - a, d - b
    if min(person_height, bike_width, bike_height) <= 0:
        return False
    person_center = (x + u) / 2
    bike_center = (a + c) / 2
    if not 0.65 <= person_height / bike_height <= 2.8:
        return False
    if abs(person_center - bike_center) > 0.30 * bike_width:
        return False
    if not 0.27 <= (v - b) / bike_height <= 0.93:
        return False
    if b - y < 0.30 * person_height:
        return False
    return True


def split_runs(points):
    start = 0
    for stop in range(1, len(points) + 1):
        if stop < len(points) and points[stop][0] == points[stop - 1][0] + 1:
            continue
        yield points[start:stop]
        start = stop


def summarize_pair(person_id, bike_id, points, tier):
    accepted = []
    for run in split_runs(points):
        if len(run) < 8:
            continue
        first, last = run[0], run[-1]
        bike_move = math.hypot(last[3] - first[3], last[4] - first[4])
        if bike_move < 30:
            continue
        max_relative_drift = max(
            math.hypot(
                point[1] - point[3] - first[1] + first[3],
                point[2] - point[4] - first[2] + first[4],
            )
            for point in run
        )
        if max_relative_drift > min(11, bike_move * 0.18):
            continue
        middle = run[len(run) // 2]
        accepted.append({
            "person_track_id": person_id,
            "motorcycle_track_id": bike_id,
            "tier": tier,
            "start": first[0],
            "end": last[0],
            "observations": len(run),
            "bike_displacement_px": round(bike_move, 1),
            "max_relative_drift_px": round(max_relative_drift, 2),
            "person_conf_median": round(sorted(point[7] for point in run)[len(run) // 2], 4),
            "bike_conf_median": round(sorted(point[8] for point in run)[len(run) // 2], 4),
            "sample_frame": middle[0],
            "sample_person_box": middle[5],
            "sample_bike_box": middle[6],
            "already_linked_elsewhere": middle[9],
            "existing_rider_vehicle_track_id": middle[10],
        })
    return accepted


def inspect(path):
    tier_pairs = {"strict": defaultdict(list), "medium": defaultdict(list)}
    person_link = {}
    with path.open(encoding="utf-8") as stream:
        for frame_index, line in enumerate(stream):
            rows = json.loads(line)["detections"]
            people = [
                row for row in rows
                if row["class"] == "person" and row.get("track_id") is not None
                and row.get("role_review") == "pedestrian_or_rider"
            ]
            bikes = [
                row for row in rows
                if row["class"] == "motorcycle" and row.get("track_id") is not None
            ]
            for person in people:
                pid = person["track_id"]
                link = person.get("rider_vehicle_track_id")
                if link is not None:
                    person_link[pid] = link
                for tier, min_person, min_bike in (("strict", 0.55, 0.55), ("medium", 0.35, 0.25)):
                    if person["conf"] < min_person:
                        continue
                    matches = [
                        bike for bike in bikes
                        if bike["conf"] >= min_bike and rider_geometry(person, bike)
                    ]
                    if len(matches) != 1:
                        continue
                    bike = matches[0]
                    bid = bike["track_id"]
                    if link is not None and link == bid:
                        continue
                    px, py, pu, pv = person["xyxy"]
                    bx, by, bu, bv = bike["xyxy"]
                    tier_pairs[tier][pid, bid].append((
                        frame_index, (px + pu) / 2, (py + pv) / 2,
                        (bx + bu) / 2, (by + bv) / 2,
                        person["xyxy"], bike["xyxy"], person["conf"], bike["conf"],
                        link is not None and link != bid, link,
                    ))

    result = {}
    for tier, pair_map in tier_pairs.items():
        candidates = []
        for (person_id, bike_id), points in pair_map.items():
            candidates.extend(summarize_pair(person_id, bike_id, points, tier))
        result[tier] = sorted(candidates, key=lambda row: (-row["observations"], row["start"]))
    return result


def main():
    report = {"source_version": 94, "method": "persistent rider geometry + shared motion; audit only", "videos": {}}
    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise RuntimeError(f"Expected 13 videos; found {len(paths)}")
    for path in paths:
        found = inspect(path)
        report["videos"][path.stem] = found
        print(path.stem,
              "strict", len(found["strict"]), sum(row["observations"] for row in found["strict"]),
              "medium", len(found["medium"]), sum(row["observations"] for row in found["medium"]),
              flush=True)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()

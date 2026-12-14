"""Find sustained same-class track pairs where one box is nested in another.

This read-only audit applies the same conservative geometry/run criteria across
all annotated classes and videos. Its output is a review shortlist, not an
automatic deletion or identity merge decision.
"""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
OUTPUT = ROOT / "gap_redetection_review"
MIN_TRACK_OBSERVATIONS = 10
MIN_NESTED_FRAMES = 12
MIN_MATCH_SHARE = 0.50
MIN_LONGEST_RUN = 8
MIN_COVERAGE = 0.90
MIN_AREA_RATIO = 1.20
CLASSES = {"motorcycle", "bicycle", "car", "bus", "truck"}


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def coverage(inner, outer):
    width = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return width * height / max(area(inner), 1.0)


def longest_run(frames):
    best = run = 0
    previous = None
    for frame in frames:
        run = run + 1 if previous is not None and frame == previous + 1 else 1
        best = max(best, run)
        previous = frame
    return best


def median(values):
    values = sorted(values)
    n = len(values)
    return (values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2)


def inspect(path):
    tracks = defaultdict(dict)
    labels = {}
    frame_rows = []
    with path.open(encoding="utf-8") as stream:
        for frame_index, line in enumerate(stream):
            record = json.loads(line)
            if int(record["canonical_frame_index"]) != frame_index:
                raise AssertionError(f"Noncanonical frame in {path.name}:{frame_index}")
            rows = [row for row in record["detections"]
                    if row.get("class") in CLASSES and row.get("track_id") is not None]
            frame_rows.append(rows)
            for row in rows:
                track_id = row["track_id"]
                prior = labels.setdefault(track_id, row["class"])
                if prior != row["class"]:
                    raise AssertionError(f"Track {track_id} changes class in {path.stem}")
                if frame_index in tracks[track_id]:
                    raise AssertionError(f"Duplicate track ID {track_id} at {path.stem}:{frame_index}")
                tracks[track_id][frame_index] = row

    eligible = {track_id for track_id, rows in tracks.items()
                if len(rows) >= MIN_TRACK_OBSERVATIONS}
    pairs = defaultdict(lambda: {
        "co_frames": [], "matched_frames": [], "coverages": [], "ratios": [],
        "classes": set(),
    })
    for frame_index, rows in enumerate(frame_rows):
        active = [row for row in rows if row["track_id"] in eligible]
        for first, second in combinations(active, 2):
            if first["class"] != second["class"]:
                continue
            first_area, second_area = area(first["xyxy"]), area(second["xyxy"])
            if first_area <= second_area:
                small, big = first, second
                small_area, big_area = first_area, second_area
            else:
                small, big = second, first
                small_area, big_area = second_area, first_area
            if small_area <= 0:
                continue
            ratio = big_area / small_area
            cover = coverage(small["xyxy"], big["xyxy"])
            key = (big["track_id"], small["track_id"])
            item = pairs[key]
            item["co_frames"].append(frame_index)
            item["classes"].add(big["class"])
            if ratio >= MIN_AREA_RATIO and cover >= MIN_COVERAGE:
                item["matched_frames"].append(frame_index)
                item["coverages"].append(cover)
                item["ratios"].append(ratio)

    candidates = []
    for (big_id, small_id), item in pairs.items():
        matched, co = item["matched_frames"], item["co_frames"]
        share = len(matched) / max(len(co), 1)
        streak = longest_run(matched)
        if (len(matched) < MIN_NESTED_FRAMES or share < MIN_MATCH_SHARE
                or streak < MIN_LONGEST_RUN):
            continue
        candidates.append({
            "class": next(iter(item["classes"])),
            "larger_track_id": big_id,
            "smaller_track_id": small_id,
            "larger_track_observations": len(tracks[big_id]),
            "smaller_track_observations": len(tracks[small_id]),
            "co_present_frames": len(co),
            "nested_frames": len(matched),
            "nested_share": round(share, 4),
            "longest_nested_run": streak,
            "median_small_box_coverage": round(median(item["coverages"]), 4),
            "median_area_ratio": round(median(item["ratios"]), 4),
            "nested_frames_list": matched,
            "co_present_frames_list": co,
        })
    return sorted(candidates, key=lambda row: (
        -row["nested_frames"], -row["nested_share"], -row["longest_nested_run"]
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, required=True)
    args = parser.parse_args()
    source = ROOT / f"botsort_by_class_60_repaired_v{args.version}"
    paths = sorted(source.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 video files, found {len(paths)}")
    report = {path.stem: inspect(path) for path in paths}
    output = OUTPUT / f"nested_same_class_track_pairs_v{args.version}.json"
    output.write_text(json.dumps({
        "version": args.version,
        "classes": sorted(CLASSES),
        "criteria": {
            "minimum_track_observations": MIN_TRACK_OBSERVATIONS,
            "minimum_nested_frames": MIN_NESTED_FRAMES,
            "minimum_share_of_co_present_frames": MIN_MATCH_SHARE,
            "minimum_longest_consecutive_run": MIN_LONGEST_RUN,
            "minimum_small_box_coverage": MIN_COVERAGE,
            "minimum_area_ratio": MIN_AREA_RATIO,
        },
        "videos": report,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(len(rows) for rows in report.values())
    print(f"videos={len(paths)} candidates={total} output={output}")
    for video, rows in report.items():
        for row in rows:
            print(video, row["class"], row["larger_track_id"], row["smaller_track_id"],
                  "nested", row["nested_frames"], "/", row["co_present_frames"],
                  "share", row["nested_share"], "run", row["longest_nested_run"])


if __name__ == "__main__":
    main()

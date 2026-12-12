"""Measure which unmatched intervals have the same pseudo-ID annotated inside."""
import argparse
import csv
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from audit_tracking_gaps import GAP_BUCKETS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    times = defaultdict(list)
    for path in sorted(args.references.glob("*.jsonl")):
        with path.open(encoding="utf-8") as source:
            for idx, line in enumerate(source):
                row = json.loads(line)
                if row["frame_idx"] != idx:
                    raise ValueError(f"Non-contiguous reference frames: {path}")
                for box in row["detections"]:
                    track = box.get("track_id")
                    if isinstance(track, int) and track >= 0:
                        times[path.stem, box["class"], track].append(idx)
    counts = defaultdict(Counter)
    with args.events.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            gap = int(row["gap_frames"])
            if gap <= 0 or row["event"] not in {"changed_id", "recovered"}:
                continue
            clip, category, end = row["clip"], row["class"], int(row["frame"])
            start = end - gap - 1
            observations = times[clip, category, int(row["reference_id"])]
            lower = bisect_right(observations, start)
            upper = bisect_left(observations, end)
            if lower == 0 or upper == len(observations) or observations[lower - 1] != start or observations[upper] != end:
                raise ValueError(f"Gap endpoints not found for {clip}/{end}")
            inside = upper - lower
            support = "all" if inside == gap else "partial" if inside else "none"
            bucket = next((name for limit, name in zip((5, 10, 30, 60), GAP_BUCKETS) if gap <= limit), "61+")
            recovered = row["event"] == "recovered" and int(row["current_id"]) >= 0
            for group in ((clip, category), ("all", "all")):
                result = counts[row["method"], *group, bucket, support]
                result.update(opportunities=1, same_id=int(recovered), gap_frames=gap, reference_frames=inside)
    if not counts:
        raise ValueError("No gaps to audit")
    with args.output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        fields = ("opportunities", "same_id", "gap_frames", "reference_frames")
        writer.writerow(("method", "clip", "class", "gap_bucket", "interior_reference_support", *fields))
        for key, row in sorted(counts.items()):
            writer.writerow((*key, *(row[field] for field in fields)))


if __name__ == "__main__":
    main()

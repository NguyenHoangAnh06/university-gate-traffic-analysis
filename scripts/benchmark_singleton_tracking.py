"""Measure IDF1 of assigning a fresh ID to every frozen detection."""
import argparse
from collections import Counter
from pathlib import Path

from benchmark_tracking import CLASSES, identity, ratio, score_input, split, write
from report_tracking_benchmark import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dataset = Path(__file__).resolve().parents[1] / "data/final_v268_truck_bus_reviewed_25/labels/roi"
    counts = Counter()
    clips = {}
    for path in sorted(args.cache.glob("*.jsonl")):
        predictions, labels = [load(p) for p in (path, dataset / path.name)]
        if [r["frame_idx"] for r in predictions] != [r["frame_idx"] for r in labels]:
            raise ValueError(f"Frame mismatch: {path.name}")
        pred = [split(row["detections"]) for row in predictions]
        ref = [split(row["detections"]) for row in labels]
        groups = {}
        for cls in CLASSES:
            rows = [[dict(box, track_id=frame*1000000+i) for i,box in enumerate(row[cls])]
                    for frame,row in enumerate(pred)]
            data,ignored = score_input([row[cls] for row in ref], rows)
            totals = identity(data)
            counts.update(totals)
            groups[cls] = dict(**totals, **ratio(totals), ignored=ignored)
        clips[path.stem] = groups
        print(path.stem, flush=True)
    if len(clips) != 11:
        raise ValueError(f"Expected 11 benchmark clips, got {len(clips)}")
    write(args.output, dict(**counts, **ratio(counts), clips=clips))


if __name__ == "__main__":
    main()

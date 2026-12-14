"""Score box retention after tracking filters using the final detector's metric."""
import argparse
from collections import Counter
from pathlib import Path

from benchmark_tracking import CLASSES, split, write
from evaluate_campusflow_confirmation import remove_short_assigned
from probe_tracking_confirmation import filter_tracks
from report_tracking_benchmark import load
from score_frozen_campusflow import accumulate, row_from_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.predictions.glob("*.jsonl"))
    if len(paths) != 11:
        raise ValueError("Expected all 11 benchmark clips")
    variants = ("all", "online5", "assigned_length_gt5")
    totals = {variant: {cls: Counter() for cls in CLASSES} for variant in variants}
    for path in paths:
        raw, refs = load(path), load(args.labels / path.name)
        if [row["frame_idx"] for row in raw] != [row["frame_idx"] for row in refs]:
            raise ValueError(f"Frame mismatch: {path.name}")
        pred, ref = ([split(row["detections"]) for row in rows] for rows in (raw, refs))
        for cls in CLASSES:
            frames = [row[cls] for row in pred]
            targets = [row[cls] for row in ref]
            outputs = (frames, filter_tracks(frames, 5, "online"), remove_short_assigned(frames))
            for variant, output in zip(variants, outputs, strict=True):
                for reference, predictions in zip(targets, output, strict=True):
                    accumulate(reference, predictions, totals[variant][cls])
        print(f"{path.stem} complete", flush=True)
    final = {}
    for variant, counts in totals.items():
        final[variant] = {
            "micro": row_from_counts(variant, "all", sum(counts.values(), Counter())),
            "per_class": {cls: row_from_counts(variant, cls, row) for cls, row in counts.items()},
        }
    write(args.output, final)


if __name__ == "__main__":
    main()

"""Measure how publication filters affect HOTA at fixed detector and tracker settings."""
import argparse
import sys
from pathlib import Path

import numpy as np

from benchmark_tracking import CLASSES, score_input, split, write
from evaluate_campusflow_confirmation import remove_short_assigned
from probe_tracking_confirmation import filter_tracks
from report_tracking_benchmark import load
from tracking_sparse_hota import sparse_hota


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trackeval", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.trackeval.resolve()))
    from trackeval.metrics import HOTA

    metric = HOTA()
    paths = sorted(args.predictions.glob("*.jsonl"))
    if len(paths) != 11:
        raise ValueError("Expected all 11 benchmark clips")
    variants = ("all", "online5", "assigned_length_gt5")
    results = {variant: {cls: {} for cls in CLASSES} for variant in variants}
    for path in paths:
        predictions, references = load(path), load(args.labels / path.name)
        if [row["frame_idx"] for row in predictions] != [row["frame_idx"] for row in references]:
            raise ValueError(f"Frame mismatch: {path.name}")
        pred, ref = ([split(row["detections"]) for row in rows] for rows in (predictions, references))
        for cls in CLASSES:
            frames = [row[cls] for row in pred]
            targets = [row[cls] for row in ref]
            for variant, output in zip(
                variants, (frames, filter_tracks(frames, 5, "online"), remove_short_assigned(frames)), strict=True
            ):
                data, _ = score_input(targets, output)
                results[variant][cls][path.stem] = sparse_hota(metric, data)
        print(f"{path.stem} complete", flush=True)

    summary = {}
    for variant, by_class in results.items():
        combined = metric.combine_classes_class_averaged(
            {cls: metric.combine_sequences(clips) for cls, clips in by_class.items()},
            ignore_empty_classes=True,
        )
        summary[variant] = {key: float(np.mean(combined[key])) for key in ("HOTA", "DetA", "AssA", "LocA")}
    write(args.output, {"clips": [path.stem for path in paths], "metrics": summary})


if __name__ == "__main__":
    main()

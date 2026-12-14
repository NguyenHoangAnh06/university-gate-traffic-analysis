"""Score two preprocessing variants on identical external frames and labels."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from score_frozen_campusflow import accumulate, row_from_counts

CLASSES = ("person", "motorcycle", "car", "bus", "truck")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--roi", type=Path, help="JSON map of camera to normalized rectangular scoring region.")
    args = parser.parse_args()
    regions = json.loads(args.roi.read_text(encoding="utf-8-sig")) if args.roi else None
    counts = defaultdict(Counter)
    seen = set()
    with args.baseline.open(encoding="utf8") as baseline, args.candidate.open(encoding="utf8") as candidate:
        for left, right in zip(baseline, candidate, strict=True):
            original, changed = json.loads(left), json.loads(right)
            key = original["group"], original["frame"]
            if key in seen or key != (changed["group"], changed["frame"]) or original["truth"] != changed["truth"]:
                raise ValueError(f"Unpaired frame or reference: {key}")
            seen.add(key)
            for variant, sample in (("original", original), ("candidate", changed)):
                truth_boxes = sample["truth"]
                prediction_boxes = sample["predictions"]
                if regions is not None:
                    if original["shape"] != changed["shape"]:
                        raise ValueError(f"Different image shape on {key}")
                    height, width = sample["shape"]
                    left, top, right, bottom = regions[key[0]]

                    def inside(box):
                        x, y, u, v = box["xyxy"]
                        return left * width <= (x + u) / 2 <= right * width and (
                            top * height <= (y + v) / 2 <= bottom * height
                        )

                    truth_boxes = [box for box in truth_boxes if inside(box)]
                    prediction_boxes = [box for box in prediction_boxes if inside(box)]
                for label in CLASSES:
                    truth = [b for b in truth_boxes if b["label"] == label]
                    predictions = [b for b in prediction_boxes if b["label"] == label and b["conf"] >= .25]
                    tally = Counter()
                    accumulate(truth, predictions, tally)
                    for group in (key[0], "all"):
                        counts[variant, group, label].update(tally)
                        counts[variant, group, "all"].update(tally)
    if len(seen) != args.frames:
        raise ValueError(f"Expected {args.frames} frames, read {len(seen)}")
    rows = [dict(variant=variant, **row_from_counts(group, label, tally))
            for (variant, group, label), tally in sorted(counts.items())]
    args.output.write_text(json.dumps(dict(frames=len(seen), rows=rows), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

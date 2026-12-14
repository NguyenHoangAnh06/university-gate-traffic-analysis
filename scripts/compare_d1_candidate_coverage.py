"""Compare which reference objects two detectors recover on paired frames."""
import argparse
import csv
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np

from analyze_yolo_errors import overlaps


def matched_indices(truth, predictions, confidence):
    boxes = sorted((box for box in predictions if box["conf"] >= confidence),
                   key=lambda box: box["conf"], reverse=True)
    matched = set()
    for box, row in zip(boxes, overlaps(truth, boxes).T, strict=True):
        candidates = (i for i in np.flatnonzero(row >= .50)
                      if i not in matched and truth[i]["label"] == box["label"])
        index = max(candidates, key=lambda i: (row[i], i), default=None)
        if index is not None:
            matched.add(index)
    return matched


def compare(baseline, challenger, counts, camera):
    frames = 0
    with baseline.open(encoding="utf8") as left, challenger.open(encoding="utf8") as right:
        for a, b in zip_longest(left, right):
            if a is None or b is None:
                raise ValueError("Cache lengths differ")
            x, y = json.loads(a), json.loads(b)
            if any(x[key] != y[key] for key in ("frame", "group", "truth")):
                raise ValueError(f"Unpaired frame {x['frame']}")
            frames += 1
            for floor in (.01, .10, .25):
                truth = x["truth"]
                m = matched_indices(truth, x["predictions"], floor)
                n = matched_indices(truth, y["predictions"], floor)
                buckets = {"both": m & n, "baseline_only": m - n, "challenger_only": n - m,
                           "neither": set(range(len(truth))) - (m | n)}
                for name, indices in buckets.items():
                    for i in indices:
                        counts[camera or x["group"], floor, truth[i]["label"], name] += 1
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("challenger", type=Path)
    parser.add_argument("--baseline", type=Path,
                        help="Directory containing location_1 and locations_3_7 baseline caches.")
    args = parser.parse_args()
    counts = Counter()
    first_source = (args.baseline / "location_1/rlivit_d1.jsonl" if args.baseline else
                    args.report / "full1280/rlivit_d1.jsonl")
    second_source = (args.baseline / "locations_3_7/rlivit_d1.jsonl" if args.baseline else
                     args.report / "full1280/rlivit_more_cameras/rlivit_d1.jsonl")
    first = compare(first_source,
                    args.challenger / "location_1/rlivit_d1.jsonl", counts, "location_1")
    rest = compare(second_source,
                   args.challenger / "locations_3_7/rlivit_d1.jsonl", counts, None)
    if (first, rest) != (372, 564):
        raise ValueError(f"Unexpected frame support {first}, {rest}")
    with (args.challenger / "model_complementarity.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("camera", "confidence", "class", "match", "objects"))
        writer.writerows((*key, count) for key, count in sorted(counts.items()))


if __name__ == "__main__":
    main()

"""Optimize a shared confidence against exact cached prediction score breakpoints."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from analyze_yolo_errors import overlaps
from score_frozen_campusflow import row_from_counts


def summarize(group, counts):
    row = row_from_counts(group, "all", counts)
    return {key: value for key, value in row.items()
            if not key.startswith(("small_", "medium_", "large_"))}


def read_events(path, camera, ground_truth, events):
    with path.open(encoding="utf8") as source:
        for line in source:
            sample = json.loads(line)
            group = camera or sample["group"]
            refs = sample["truth"]
            boxes = sorted(sample["predictions"], key=lambda box: box["conf"], reverse=True)
            ground_truth[group] += len(refs)
            used = set()
            for box, row in zip(boxes, overlaps(refs, boxes).T, strict=True):
                candidates = (i for i in np.flatnonzero(row >= .50)
                              if i not in used and refs[i]["label"] == box["label"])
                index = max(candidates, key=lambda i: (row[i], i), default=None)
                event = events[group][box["conf"]]
                event["pred"] += 1
                if index is not None:
                    used.add(index)
                    event["tp"] += 1


def choose(events, support):
    counts = Counter()
    best = (0., 1.)
    for conf in sorted(events, reverse=True):
        counts.update(events[conf])
        score = 2 * counts["tp"] / (counts["pred"] + support)
        best = max(best, (score, conf))
    return best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    gt = Counter()
    events = defaultdict(lambda: defaultdict(Counter))
    for folder, name in (("location_1", "location_1"), ("locations_3_7", None)):
        read_events(args.directory / folder / "rlivit_d1.jsonl", name, gt, events)
    if set(gt) != {"location_1", "location_3", "location_7"} or sum(gt.values()) != 13160:
        raise ValueError("Unexpected ground-truth support")
    results = []
    pooled = Counter()
    for held_out in sorted(gt):
        training = defaultdict(Counter)
        for group, scores in events.items():
            if group != held_out:
                for conf, counts in scores.items():
                    training[conf].update(counts)
        threshold = choose(training, sum(gt.values()) - gt[held_out])
        counts = Counter(gt=gt[held_out])
        for conf, event in events[held_out].items():
            if conf >= threshold:
                counts.update(event)
        pooled.update(counts)
        results.append(dict(confidence=threshold, **summarize(held_out, counts)))
    out = dict(folds=results, pooled=summarize("pooled", pooled))
    (args.directory / "exact_shared_threshold.json").write_text(json.dumps(out, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

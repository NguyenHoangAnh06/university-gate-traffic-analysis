"""Compare confidence policies on held-out R-LiViT cameras using D1 caches."""
import argparse
import json
from pathlib import Path
from collections import Counter

from probe_d1_micro_f1_thresholds import REPORT, THRESHOLDS, CLASSES, accumulate, row_from_counts

OUT = REPORT / "next_e1"


def read_curves(path, prefix):
    curves = {}
    with path.open(encoding="utf8") as cache:
        for line in cache:
            sample = json.loads(line)
            camera = prefix or sample["group"]
            if camera not in curves:
                curves[camera] = {(label, c): Counter() for label in CLASSES for c in THRESHOLDS}
            for label in CLASSES:
                truth = [b for b in sample["truth"] if b["label"] == label]
                preds = [b for b in sample["predictions"] if b["label"] == label]
                for confidence in THRESHOLDS:
                    accumulate(truth, [b for b in preds if b["conf"] >= confidence],
                               curves[camera][label, confidence])
    return curves


def combine(curve, thresholds):
    return sum((curve[label, c] for label, c in thresholds.items()), Counter())


def calibrate(train, per_class):
    shared = max(THRESHOLDS, key=lambda c: row_from_counts(
        "train", "all", combine(train, dict.fromkeys(CLASSES, c)))["f1"])
    thresholds = dict.fromkeys(CLASSES, shared)
    if not per_class:
        return thresholds
    while True:
        f1 = row_from_counts("train", "all", combine(train, thresholds))["f1"]
        chosen = {}
        for label in CLASSES:
            def merit(c):
                row = train[label, c]
                return (2 * row["tp"] - f1 * (row["pred"] + row["gt"]), -abs(c - shared))
            chosen[label] = max(THRESHOLDS, key=merit)
        if row_from_counts("train", "all", combine(train, chosen))["f1"] <= f1 + 1e-12:
            return thresholds
        thresholds = chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--location-1", type=Path, default=REPORT / "full1280/rlivit_d1.jsonl")
    parser.add_argument("--locations-3-7", type=Path, default=REPORT / "full1280/rlivit_more_cameras/rlivit_d1.jsonl")
    parser.add_argument("--output", type=Path, default=OUT / "camera_thresholds.json")
    args = parser.parse_args()
    cameras = read_curves(args.location_1, "location_1")
    cameras.update(read_curves(args.locations_3_7, None))
    expected = {"location_1", "location_3", "location_7"}
    if set(cameras) != expected:
        raise ValueError(f"Unexpected cameras {set(cameras)}")
    folds = []
    pooled = {}
    for held_out, curve in sorted(cameras.items()):
        train = {key: sum((other[key] for name, other in cameras.items() if name != held_out), Counter())
                 for key in curve}
        policies = {"fixed": dict.fromkeys(CLASSES, .25),
                    "shared": calibrate(train, False), "per_class": calibrate(train, True)}
        for name, thresholds in policies.items():
            counts = combine(curve, thresholds)
            pooled.setdefault(name, Counter()).update(counts)
            folds.append(dict(policy=name, thresholds=thresholds,
                              **row_from_counts(held_out, "all", counts)))
    result = dict(folds=folds, pooled={name: row_from_counts("pooled", "all", counts)
                                     for name, counts in pooled.items()})
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    for name, row in result["pooled"].items():
        print(name, row["f1"], flush=True)


if __name__ == "__main__":
    main()

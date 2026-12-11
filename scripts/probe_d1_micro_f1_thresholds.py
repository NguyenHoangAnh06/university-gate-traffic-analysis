"""Measure shared and per-class thresholds on the external D1 cache."""
import argparse
import json
from collections import Counter

from inventory_campusflow_test import OUT
from predict_frozen_campusflow import CLASSES
from score_frozen_campusflow import accumulate, row_from_counts

REPORT = OUT / "micro_f1"
THRESHOLDS = (.001, .005, .01, .02, .03, .05, .075, .10, .15, .20,
              .25, .30, .40, .50, .65, .80, .95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full1280", action="store_true")
    parser.add_argument("--extra-band", action="store_true")
    parser.add_argument("--bdd-dark", action="store_true")
    parser.add_argument("--more-cameras", action="store_true")
    args = parser.parse_args()
    folder = REPORT / "full1280" if args.full1280 else REPORT
    if args.extra_band:
        folder = REPORT / "full1280_extra_band"
    if args.bdd_dark:
        folder = folder / "bdd_dark"
    if args.more_cameras:
        folder = folder / "rlivit_more_cameras"
    totals = {label: {conf: Counter() for conf in THRESHOLDS} for label in CLASSES}
    cameras = {}
    with (folder / "rlivit_d1.jsonl").open(encoding="utf-8") as cache:
        for line in cache:
            sample = json.loads(line)
            for label, curve in totals.items():
                truth = [box for box in sample["truth"] if box["label"] == label]
                preds = [box for box in sample["predictions"] if box["label"] == label]
                for conf, counts in curve.items():
                    kept = [box for box in preds if box["conf"] >= conf]
                    accumulate(truth, kept, counts)
                    if args.more_cameras and conf in (.10, .25):
                        key = sample["group"], conf
                        accumulate(truth, kept, cameras.setdefault(key, Counter()))

    def summarize(thresholds):
        counts = Counter()
        for label, conf in thresholds.items():
            counts.update(totals[label][conf])
        return dict(thresholds=thresholds, **row_from_counts("external_dev", "all", counts))

    baseline = summarize(dict.fromkeys(CLASSES, .25))
    if args.bdd_dark or args.more_cameras:
        result = dict(scope="Independent fixed-threshold comparison",
                      baseline=baseline, threshold_010=summarize(dict.fromkeys(CLASSES, .10)))
        if cameras:
            result["per_camera"] = [dict(confidence=conf, **row_from_counts(group, "all", counts))
                                    for (group, conf), counts in sorted(cameras.items())]
        (folder / "fixed_threshold_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return
    shared = max((summarize(dict.fromkeys(CLASSES, c)) for c in THRESHOLDS),
                 key=lambda row: row["f1"])
    current = shared
    while True:
        ratio = current["f1"]
        thresholds = {}
        for label, curve in totals.items():
            thresholds[label] = max(
                THRESHOLDS,
                key=lambda c: (2 * curve[c]["tp"] - ratio * (curve[c]["pred"] + curve[c]["gt"]),
                               -abs(c - .25)),
            )
        candidate = summarize(thresholds)
        if candidate["f1"] <= ratio + 1e-12:
            break
        current = candidate
    result = dict(scope="Exploratory in-sample calibration on one external R-LiViT camera",
                  baseline=baseline, shared=shared, per_class=current)
    (folder / "rlivit_threshold_probe.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

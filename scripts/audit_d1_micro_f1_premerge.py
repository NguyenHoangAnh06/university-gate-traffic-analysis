"""Attribute D1 misses using the pre- and post-merge external-camera cache."""
import argparse
import csv
import json
from collections import Counter

import numpy as np

from analyze_yolo_errors import overlaps
from inventory_campusflow_test import OUT
from score_frozen_campusflow import box_size
from predict_frozen_campusflow import CLASSES

REPORT = OUT / "micro_f1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full1280", action="store_true")
    parser.add_argument("--more-cameras", action="store_true")
    args = parser.parse_args()
    folder = REPORT / "full1280" if args.full1280 else REPORT
    counts = Counter()
    if args.more_cameras:
        folder /= "rlivit_more_cameras"
        fixed = json.loads((folder / "fixed_threshold_results.json").read_text())
        expected = {row["group"]: (row["tp"], row["fn"])
                    for row in fixed["per_camera"] if row["confidence"] == .25}
    else:
        baseline = json.loads((folder / "rlivit_threshold_probe.json").read_text())["baseline"]
        expected = {"all": (baseline["tp"], baseline["fn"])}
    totals = Counter()
    names_by_id = {cid: label for label, cid in CLASSES.items()}
    with (folder / "rlivit_d1.jsonl").open(encoding="utf-8") as cache:
        for line in cache:
            sample = json.loads(line)
            refs = sample["truth"]
            preds = sorted(sample["predictions"], key=lambda box: box["conf"], reverse=True)
            ious = overlaps(refs, preds)
            raw = sample["before_merge"]
            raw_ious = overlaps(refs, raw)
            raw_labels = np.asarray([names_by_id[box["class_id"]] for box in raw], dtype=str)
            raw_operating = np.asarray([box["conf"] >= .25 for box in raw], dtype=bool)
            ref_classes = np.asarray([box["label"] for box in refs], dtype=str)
            pred_classes = np.asarray([box["label"] for box in preds], dtype=str)
            threshold = np.asarray([box["conf"] >= .25 for box in preds], dtype=bool)
            used = set()
            for j in np.flatnonzero(threshold):
                candidates = np.flatnonzero((ref_classes == pred_classes[j]) & (ious[:, j] >= .5))
                index = max((i for i in candidates if i not in used), key=lambda i: (ious[i, j], i), default=None)
                if index is not None:
                    used.add(index)
            group = sample["group"] if args.more_cameras else "all"
            totals[group, "tp"] += len(used)
            for i, box in enumerate(refs):
                if i in used:
                    continue
                same = pred_classes == box["label"]
                scores = ious[i]
                if np.any(same & threshold & (scores >= .5)):
                    reason = "matching_competition"
                elif np.any((raw_labels == box["label"]) & raw_operating & (raw_ious[i] >= .5)):
                    reason = "removed_by_merge_at_operating_confidence"
                elif np.any(same & (scores >= .5)):
                    reason = "below_confidence"
                elif np.any((raw_labels == box["label"]) & (raw_ious[i] >= .5)):
                    reason = "removed_by_merge_below_confidence"
                elif np.any(~same & (scores >= .5)):
                    reason = "different_class_overlap"
                elif np.any(same & (scores >= .3)):
                    reason = "localization"
                else:
                    reason = "no_nearby_same_class_candidate"
                counts[sample["group"], box["label"], box_size(box), reason] += 1
                totals[group, "fn"] += 1
    observed = {group: (totals[group, "tp"], totals[group, "fn"]) for group in expected}
    if observed != expected or {group for group, _ in totals} != set(expected):
        raise ValueError(f"Audit differs from locked dev scoring: {observed} versus {expected}")
    with (folder / "rlivit_premerge_miss_audit.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("camera" if args.more_cameras else "lighting", "class", "size", "reason", "false_negatives"))
        writer.writerows((*key, count) for key, count in sorted(counts.items()))


if __name__ == "__main__":
    main()

"""Attribute D1 misses using the post-merge ranked external-camera cache."""
import csv
import json
from collections import Counter

import numpy as np

from analyze_yolo_errors import overlaps
from inventory_campusflow_test import OUT
from score_frozen_campusflow import box_size

REPORT = OUT / "micro_f1"


def main():
    counts = Counter()
    baseline = json.loads((REPORT / "rlivit_threshold_probe.json").read_text())["baseline"]
    total_tp = 0
    with (REPORT / "rlivit_d1.jsonl").open(encoding="utf-8") as cache:
        for line in cache:
            sample = json.loads(line)
            refs = sample["truth"]
            preds = sorted(sample["predictions"], key=lambda box: box["conf"], reverse=True)
            ious = overlaps(refs, preds)
            ref_classes = np.asarray([box["label"] for box in refs], dtype=str)
            pred_classes = np.asarray([box["label"] for box in preds], dtype=str)
            threshold = np.asarray([box["conf"] >= .25 for box in preds], dtype=bool)
            used = set()
            for j in np.flatnonzero(threshold):
                candidates = np.flatnonzero((ref_classes == pred_classes[j]) & (ious[:, j] >= .5))
                index = max((i for i in candidates if i not in used), key=lambda i: (ious[i, j], i), default=None)
                if index is not None:
                    used.add(index)
            total_tp += len(used)
            for i, box in enumerate(refs):
                if i in used:
                    continue
                same = pred_classes == box["label"]
                scores = ious[i]
                if np.any(same & threshold & (scores >= .5)):
                    reason = "matching_competition"
                elif np.any(same & (scores >= .5)):
                    reason = "below_confidence"
                elif np.any(~same & (scores >= .5)):
                    reason = "different_class_overlap"
                elif np.any(same & (scores >= .3)):
                    reason = "localization"
                else:
                    reason = "no_nearby_same_class_candidate"
                counts[sample["group"], box["label"], box_size(box), reason] += 1
    if total_tp != baseline["tp"] or sum(counts.values()) != baseline["fn"]:
        raise ValueError(f"Audit differs from locked dev scoring: TP {total_tp}, FN {sum(counts.values())}")
    with (REPORT / "rlivit_miss_audit.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("lighting", "class", "size", "reason", "false_negatives"))
        writer.writerows((*key, count) for key, count in sorted(counts.items()))


if __name__ == "__main__":
    main()

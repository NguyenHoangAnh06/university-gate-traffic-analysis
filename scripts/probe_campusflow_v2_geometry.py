"""Evaluate fixed-count full/crop geometry variants on external dev caches."""
import json
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from audit_campusflow_v2_baseline import (
    CACHE, CLASSES, OUTPUT, ROOT, attribute, box_key, progress, suppress_by_class,
)
from analyze_yolo_errors import overlaps
from score_frozen_campusflow import accumulate, row_from_counts

VARIANTS = list(product((.45, .60), (.25, .50, 1.0)))
BDD = ROOT / "next_e6/bdd_original_26x/rlivit_d1.jsonl"


def pair_evidence(kept, raw, raw_sources):
    matrix = overlaps(kept, raw)
    opposite = np.asarray([box["source"] for box in kept])[:, None] != raw_sources
    same_class = (np.asarray([CLASSES[box["class"]] for box in kept])[:, None]
                  == np.asarray([box["class_id"] for box in raw]))
    matches = np.where(opposite & same_class, matrix, 0)
    own_class = np.where(same_class, matrix, 0)
    pairs = {}
    for i, row in enumerate(matches):
        k = int(row.argmax())
        if row[k] < .45 or int(own_class[:, k].argmax()) != i:
            continue
        runner_up = np.partition(row, -2)[-2] if len(row) > 1 else 0
        if row[k] - runner_up < .05:
            continue
        pairs[i] = (row[k], raw[k]["xyxy"])
    return pairs


def evaluate(sample, aggregates, changed, camera):
    raw = sample["before_merge"]
    source_list = np.asarray(["crop" if "class" in box else "full" for box in raw])
    sources = {}
    for box, source in zip(raw, source_list, strict=True):
        sources.setdefault(box_key(box, box["class_id"]), source)
    candidates = []
    for box in sample["predictions"]:
        source = sources[box_key(box, CLASSES[box["label"]])]
        if box["conf"] >= (.10 if source == "full" else .50):
            candidates.append(dict(box, source=source, **{"class": box["label"]}))
    kept = suppress_by_class(candidates, .55)
    pairs = pair_evidence(kept, raw, source_list) if kept and raw else {}
    options = {"baseline": kept}
    for overlap, weight in VARIANTS:
        name = f"pair_{overlap:g}_weight_{weight:g}"
        amended = kept.copy()
        for i, (iou, partner) in pairs.items():
            if iou < overlap:
                continue
            box = kept[i]
            xyxy = [(1 - weight) * a + weight * b for a, b in zip(box["xyxy"], partner, strict=True)]
            if xyxy != box["xyxy"]:
                changed[camera, name, box["class"]] += 1
                amended[i] = dict(box, xyxy=xyxy)
        options[name] = amended
    for label in CLASSES:
        truth = [box for box in sample["truth"] if box["label"] == label]
        for name, boxes in options.items():
            predictions = [box for box in boxes if box["class"] == label]
            accumulate(truth, predictions, aggregates[camera, name, label])


def main():
    aggregate, changed, misses, raw_counts = defaultdict(Counter), Counter(), Counter(), Counter()
    paths = [CACHE / "location_1/rlivit_d1.jsonl", CACHE / "locations_3_7/rlivit_d1.jsonl", BDD]
    done = 0
    try:
        for i, path in enumerate(paths):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    sample = json.loads(line)
                    camera = "bdd_dark" if i == 2 else ("location_1" if i == 0 else sample["group"])
                    evaluate(sample, aggregate, changed, camera)
                    if i == 2:
                        raw_counts.update(attribute(sample, misses, camera))
                    done += 1
                    if done % 100 == 0:
                        progress("Running V2.1 geometry and BDD Dark miss audit", done, 1448)
        if done != 1448:
            raise ValueError(f"Unexpected number of dev frames: {done}")
        rows = []
        for camera, variant, label in sorted(aggregate):
            stats = aggregate[camera, variant, label]
            baseline = aggregate[camera, "baseline", label]
            if (stats["pred"], stats["gt"]) != (baseline["pred"], baseline["gt"]):
                raise ValueError("Geometry experiment changed count")
            rows.append(dict(row_from_counts(camera, label, stats), variant=variant,
                             changed=changed[camera, variant, label]))
        report = {
            "frames": done,
            "rows": rows,
            "bdd_miss_audit": [
                dict(camera=c, label=l, size=s, floor=f, reason=r, count=n)
                for (c, l, s, f, r), n in sorted(misses.items())
            ],
            "bdd_candidate_counts": [
                dict(source=s, floor=f, count=n) for (s, f), n in sorted(raw_counts.items())
            ],
        }
        (OUTPUT / "dev_geometry_scores.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        progress("Complete V2.1 geometry and BDD Dark miss audit", done, 1448)
    except Exception:
        progress("Failed V2.1 geometry. See stderr.log", done, 1448)
        raise


if __name__ == "__main__":
    main()

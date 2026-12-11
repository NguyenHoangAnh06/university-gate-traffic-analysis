"""Compare crop NMS with and without a preference for boxes clear of crop edges."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluate_d1_micro_f1_campusflow import suppress_by_class
from pilot_d1_far_crops import intersect_over_union
from predict_frozen_campusflow import CLASSES, supplemental_nms
from score_frozen_campusflow import accumulate, row_from_counts


def replay(sample, margin):
    audit = sample["filter_audit"]
    classes = {cid: label for label, cid in CLASSES.items()}
    base = [dict(box, **{"class": classes[box["class_id"]]})
            for box in sample["before_merge"][:audit["full_count"]] if box["conf"] >= .25]
    crops = defaultdict(list)
    for box in audit["crop_candidates"]:
        if box["filter"] == "kept":
            crops[box["class"]].append(box)
    combined = list(base)
    for label, boxes in crops.items():
        anchors = [box for box in base if box["class"] == label]
        unmatched = [box for box in boxes if box["conf"] >= .25 and all(
            intersect_over_union(box["xyxy"], anchor["xyxy"]) < .45 for anchor in anchors
        )]
        if margin:
            ranked = [dict(box, raw_conf=box["conf"],
                           conf=box["conf"] + int(box["crop_margin"] >= margin)) for box in unmatched]
            combined.extend(dict(box, conf=box["raw_conf"]) for box in supplemental_nms(ranked, .45))
        else:
            combined.extend(supplemental_nms(unmatched, .45))
    return [{**box, "xyxy": np.asarray(box["xyxy"], dtype=np.float32).tolist(),
             "conf": float(np.float32(box["conf"]))} for box in combined]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, required=True)
    args = parser.parse_args()
    counts = defaultdict(Counter)
    frames = 0
    with args.cache.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            reference = [(box["label"], box["conf"], box["xyxy"])
                         for box in record["predictions"] if box["conf"] >= .25]
            for margin in (0, 6, 12):
                replayed = replay(record, margin)
                if margin == 0 and [(b["class"], b["conf"], b["xyxy"]) for b in replayed] != reference:
                    raise ValueError(f"Baseline replay mismatch on frame {record['frame']}")
                result = suppress_by_class(replayed, .55)
                for label in CLASSES:
                    truth = [box for box in record["truth"] if box["label"] == label]
                    boxes = [box for box in result if box["class"] == label]
                    tally = Counter()
                    accumulate(truth, boxes, tally)
                    for group in (record["group"], "all"):
                        counts[margin, group, label].update(tally)
                        counts[margin, group, "all"].update(tally)
            frames += 1
    if frames != args.frames:
        raise ValueError(f"Read {frames} frames, expected {args.frames}")
    rows = [dict(crop_margin=margin, **row_from_counts(group, label, tally))
            for (margin, group, label), tally in sorted(counts.items())]
    args.output.write_text(json.dumps(dict(frames=frames, rows=rows), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

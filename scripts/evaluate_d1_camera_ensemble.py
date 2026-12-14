"""Select anchor and supplemental confidence on training cameras, score held-out."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path

from pilot_d1_far_crops import intersect_over_union
from predict_frozen_campusflow import CLASSES
from score_frozen_campusflow import accumulate, row_from_counts

ANCHOR = (.05, .075, .10, .15, .20, .25, .30, .40, .50)
EXTRA = (None, .10, .20, .30, .50, .65, .80, .90)


def score_pair(primary, secondary, camera, totals):
    with primary.open(encoding="utf8") as left, secondary.open(encoding="utf8") as right:
        for a, b in zip(left, right, strict=True):
            x, y = json.loads(a), json.loads(b)
            if any(x[k] != y[k] for k in ("frame", "group", "truth")):
                raise ValueError(f"Misaligned frame {x['frame']}")
            curves = totals[camera or x["group"]]
            for label in CLASSES:
                truth = [box for box in x["truth"] if box["label"] == label]
                anchors = [box for box in x["predictions"] if box["label"] == label]
                extra = sorted((box for box in y["predictions"] if box["label"] == label),
                               key=lambda box: box["conf"], reverse=True)
                for first, second in product(ANCHOR, EXTRA):
                    kept = [box for box in anchors if box["conf"] >= first]
                    if second is not None:
                        for box in extra:
                            if box["conf"] < second:
                                break
                            if all(intersect_over_union(box["xyxy"], k["xyxy"]) < .45 for k in kept):
                                kept.append(dict(box, conf=box["conf"] - 1))
                    accumulate(truth, kept, curves[first, second])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("secondary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    totals = defaultdict(lambda: defaultdict(Counter))
    for folder, camera in (("location_1", "location_1"), ("locations_3_7", None)):
        path = Path(folder) / "rlivit_d1.jsonl"
        score_pair(args.primary / path, args.secondary / path, camera, totals)
    if set(totals) != {"location_1", "location_3", "location_7"}:
        raise ValueError("Unexpected camera support")
    pooled = defaultdict(Counter)
    folds = []
    for camera, held in sorted(totals.items()):
        for name, extra_options in (("anchor", (None,)), ("ensemble", EXTRA[1:])):
            def training_f1(key):
                counts = sum((v[key] for c, v in totals.items() if c != camera), Counter())
                return row_from_counts("train", "all", counts)["f1"]
            best = max(product(ANCHOR, extra_options), key=training_f1)
            pooled[name].update(held[best])
            folds.append(dict(policy=name, anchor_conf=best[0], extra_conf=best[1],
                              **row_from_counts(camera, "all", held[best])))
    result = dict(folds=folds, pooled={k: row_from_counts("pooled", "all", v) for k, v in pooled.items()})
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

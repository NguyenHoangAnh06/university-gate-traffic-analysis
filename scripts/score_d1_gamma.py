"""Score night gamma variants against exact reference-frame pairs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from predict_frozen_campusflow import CLASSES
from score_frozen_campusflow import accumulate, row_from_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("variants", type=Path)
    args = parser.parse_args()
    totals = defaultdict(Counter)
    variants = ("0.70", "0.85")
    with args.reference.open(encoding="utf8") as original, (
        args.variants / f"gamma_{variants[0]}/rlivit_d1.jsonl"
    ).open(encoding="utf8") as first, (
        args.variants / f"gamma_{variants[1]}/rlivit_d1.jsonl"
    ).open(encoding="utf8") as second:
        for i, lines in enumerate(zip(original, first, second, strict=True), 1):
            samples = tuple(map(json.loads, lines))
            ref = samples[0]
            if any(sample[key] != ref[key] for sample in samples[1:] for key in ("frame", "group", "truth")):
                raise ValueError(f"Mismatched frame {i}")
            group = ref["group"]
            for label in CLASSES:
                truth = [box for box in ref["truth"] if box["label"] == label]
                for setting, sample in zip(("1.00", *variants), samples, strict=True):
                    proposals = [box for box in sample["predictions"]
                                 if box["label"] == label and box["conf"] >= .25]
                    accumulate(truth, proposals, totals[setting, group])
    if i != 564:
        raise ValueError(f"Expected 564 frames, saw {i}")
    results = []
    for setting in ("1.00", *variants):
        combined = Counter()
        for cam in ("location_3", "location_7"):
            totals_for_camera = totals[setting, cam]
            results.append(dict(gamma=setting, **row_from_counts(cam, "all", totals_for_camera)))
            combined.update(totals_for_camera)
        results.append(dict(gamma=setting, **row_from_counts("all", "all", combined)))
    (args.variants / "paired_gamma_scores.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

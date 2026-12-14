"""Measure incremental YOLOv8 proposals after class-wise duplicate suppression."""
import json
from collections import Counter, defaultdict

from pilot_d1_far_crops import intersect_over_union
from predict_frozen_campusflow import CLASSES
from probe_d1_micro_f1_thresholds import REPORT
from score_frozen_campusflow import accumulate, row_from_counts


def main():
    totals = defaultdict(Counter)
    frames = 0
    with (REPORT / "full1280" / "rlivit_d1.jsonl").open(encoding="utf-8") as d1, (
        REPORT / "yolov8m" / "rlivit_d1.jsonl"
    ).open(encoding="utf-8") as extra:
        for first, second in zip(d1, extra, strict=True):
            a, b = map(json.loads, (first, second))
            if (a["frame"], a["group"], a["truth"]) != (b["frame"], b["group"], b["truth"]):
                raise ValueError(f"Cache alignment mismatch for {a['frame']}")
            frames += 1
            for base_conf in (.10, .25):
                for label in CLASSES:
                    truth = [box for box in a["truth"] if box["label"] == label]
                    base = [box for box in a["predictions"] if box["label"] == label and box["conf"] >= base_conf]
                    accumulate(truth, base, totals[base_conf, None])
                    for extra_conf in (.10, .20, .30, .50):
                        kept = base.copy()
                        candidates = sorted((box for box in b["predictions"] if box["label"] == label
                                             and box["conf"] >= extra_conf),
                                            key=lambda box: box["conf"], reverse=True)
                        for candidate in candidates:
                            if all(intersect_over_union(candidate["xyxy"], box["xyxy"]) < .45 for box in kept):
                                kept.append(dict(candidate, conf=candidate["conf"] - 1))
                        accumulate(truth, kept, totals[base_conf, extra_conf])
    result = [dict(d1_conf=base, v8_conf=extra, **row_from_counts("all", "all", counts))
              for (base, extra), counts in totals.items()]
    (REPORT / "yolov8m" / "ensemble_probe.json").write_text(
        json.dumps(dict(frames=frames, results=result), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

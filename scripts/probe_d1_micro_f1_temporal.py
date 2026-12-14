"""Test two-sided support for low-score detections in stride-four dev sequences."""
import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

from analyze_yolo_errors import overlaps
from probe_d1_micro_f1_thresholds import REPORT
from predict_frozen_campusflow import CLASSES
from score_frozen_campusflow import accumulate, row_from_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, action="append")
    parser.add_argument("--output", type=Path, default=REPORT / "full1280/temporal_stride4_probe.json")
    parser.add_argument("--mode", choices=("bilateral", "causal", "velocity", "interpolate"), default="bilateral")
    parser.add_argument("--index-stride", type=int, default=4)
    parser.add_argument("--max-gap", type=int, choices=(1, 2), default=2)
    parser.add_argument("--vehicle-only", action="store_true",
                        help="Score a cache with one class-agnostic vehicle label.")
    args = parser.parse_args()
    if args.index_stride < 1:
        parser.error("--index-stride must be positive")
    groups = defaultdict(dict)
    for path in args.cache or [REPORT / "full1280/rlivit_d1.jsonl"]:
        with path.open(encoding="utf-8") as cache:
            for line in cache:
                sample = json.loads(line)
                sequence, index = sample["frame"].rsplit("_", 1)
                samples = groups[sample["group"], sequence]
                if int(index) in samples:
                    raise ValueError(f"Duplicate sample {sample['frame']}")
                sample["camera"] = path.parent.name if sample["group"] in {"day", "night"} else sample["group"]
                samples[int(index)] = sample

    totals = defaultdict(Counter)
    classes = ("vehicle",) if args.vehicle_only else CLASSES
    focus = {"vehicle"} if args.vehicle_only else {"person", "motorcycle"}
    supported_frames = 0
    for sequence in groups.values():
        for index, sample in sequence.items():
            before = sequence.get(index - args.index_stride)
            after = sequence.get(index + args.index_stride)
            older = sequence.get(index - 2 * args.index_stride)
            supported_frames += before is not None and after is not None
            for label in classes:
                truth = [box for box in sample["truth"] if box["label"] == label]
                candidates = [box for box in sample["predictions"] if box["label"] == label]
                for conf in (.10, .25):
                    base = [box for box in candidates if box["conf"] >= conf]
                    baseline = Counter()
                    accumulate(truth, base, baseline)
                    totals["all", conf, None].update(baseline)
                    totals[sample["camera"], conf, None].update(baseline)
                    rescued = []
                    has_support = before is not None and (after is not None or args.mode == "causal")
                    if args.mode != "interpolate" and has_support and label in focus:
                        low = [box for box in candidates if .02 <= box["conf"] < conf]
                        def anchors(neighbor):
                            return [box for box in neighbor["predictions"]
                                    if box["label"] == label and box["conf"] >= .25] if neighbor else []

                        a, b = anchors(before), anchors(after)
                        if args.mode == "velocity":
                            projected = projected_boxes(a, b, .5)
                            support = overlaps(low, projected).max(axis=1, initial=0)
                        elif args.mode == "causal":
                            projected = projected_boxes(anchors(older), a, 2.)
                            support = np.maximum(overlaps(low, a).max(axis=1, initial=0),
                                                 overlaps(low, projected).max(axis=1, initial=0))
                        else:
                            left = overlaps(low, a).max(axis=1, initial=0)
                            right = overlaps(low, b).max(axis=1, initial=0)
                            support = np.minimum(left, right)
                        duplicate = overlaps(low, base).max(axis=1, initial=0)
                        rescued = [(box, value) for box, value, z in zip(low, support, duplicate)
                                   if z < .45]
                    for support_iou in (.3, .5, .7):
                        extra = []
                        if args.mode == "interpolate" and label in focus:
                            extra = fill_gaps(sequence, index, label, conf, args.index_stride,
                                              args.max_gap, support_iou)
                        for box, support in sorted(rescued, key=lambda pair: pair[0]["conf"], reverse=True):
                            if support >= support_iou and overlaps([box], extra).max(initial=0) < .45:
                                extra.append(box)
                        measured = Counter()
                        accumulate(truth, base + extra, measured)
                        totals["all", conf, support_iou].update(measured)
                        totals[sample["camera"], conf, support_iou].update(measured)
    result = [dict(conf=conf, support_iou=support, **row_from_counts("all", "all", counts))
              for (camera, conf, support), counts in totals.items() if camera == "all"]
    per_camera = [dict(conf=conf, support_iou=support, **row_from_counts(camera, "all", counts))
                  for (camera, conf, support), counts in totals.items() if camera != "all"]
    args.output.write_text(json.dumps(
        dict(frames=sum(map(len, groups.values())), bilateral_frames=supported_frames,
             frame_index_stride=args.index_stride, mode=args.mode, results=result,
             per_camera=per_camera, max_gap=args.max_gap if args.mode == "interpolate" else None),
        indent=2), encoding="utf-8")


def projected_boxes(first, second, fraction, minimum_iou=.30):
    """Link reciprocal neighbors meeting the IoU threshold and project their coordinates."""
    if not first or not second:
        return []
    matrix = overlaps(first, second)
    best_after = matrix.argmax(axis=1)
    best_before = matrix.argmax(axis=0)
    result = []
    for i, j in enumerate(best_after):
        if best_before[j] != i or matrix[i, j] < minimum_iou:
            continue
        a, b = first[i]["xyxy"], second[j]["xyxy"]
        projected = [x + fraction * (y - x) for x, y in zip(a, b, strict=True)]
        if projected[0] < projected[2] and projected[1] < projected[3]:
            result.append({"xyxy": projected})
    return result


def fill_gaps(sequence, index, label, confidence, stride, max_gap, minimum_iou):
    def boxes_at(frame):
        return [box for box in sequence[frame]["predictions"]
                if box["label"] == label and box["conf"] >= confidence]

    proposals = []
    for gap in range(1, max_gap + 1):
        spans = [
            [index + stride * offset for offset in range(-position, gap + 2 - position)]
            for position in range(1, gap + 1)
        ]
        for span in spans:
            if any(frame not in sequence for frame in span):
                continue
            left, right = boxes_at(span[0]), boxes_at(span[-1])
            steps = [
                projected_boxes(left, right, step / (gap + 1), minimum_iou)
                for step in range(1, gap + 1)
            ]
            for track in zip(*steps, strict=True):
                if any(overlaps([box], boxes_at(frame)).max(initial=0) >= .45
                       for frame, box in zip(span[1:-1], track, strict=True)):
                    continue
                box = dict(track[span.index(index) - 1], label=label, conf=.02)
                if overlaps([box], proposals).max(initial=0) < .45:
                    proposals.append(box)
    return proposals


if __name__ == "__main__":
    main()

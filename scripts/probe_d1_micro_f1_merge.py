"""Replay cross-crop suppression on the external D1 1280 cache."""
import argparse
import json
import struct
from collections import Counter, defaultdict

from pilot_d1_far_crops import intersect_over_union
from predict_frozen_campusflow import CLASSES, supplemental_nms
from probe_d1_micro_f1_thresholds import REPORT
from score_frozen_campusflow import accumulate, row_from_counts

CUTOFFS = (.35, .45, .55, .65)
THRESHOLDS = (.10, .25)


def float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def replay(raw, cutoff, *, fuse=False, soft=False):
    base = [box.copy() for box in raw if "class" not in box]
    anchors = defaultdict(list)
    candidates = defaultdict(list)
    for box in base:
        if box["conf"] >= .25:
            anchors[box["class_id"]].append(box)
    if fuse:
        # Match each supplemental box against the original full-frame geometry.
        matches = defaultdict(list)
        for box in raw:
            if "class" not in box:
                continue
            options = anchors[box["class_id"]]
            if not options:
                continue
            anchor = max(options, key=lambda item: intersect_over_union(box["xyxy"], item["xyxy"]))
            if intersect_over_union(box["xyxy"], anchor["xyxy"]) >= cutoff:
                matches[id(anchor)].append(box)
        for anchor in base:
            matched = matches.get(id(anchor))
            if matched:
                best = max(matched, key=lambda item: item["conf"])
                anchor["fused_xyxy"] = [
                    (x * anchor["conf"] + y * best["conf"]) / (anchor["conf"] + best["conf"])
                    for x, y in zip(anchor["xyxy"], best["xyxy"], strict=True)
                ]
    for box in raw:
        if "class" not in box:
            continue
        overlap = max((intersect_over_union(box["xyxy"], anchor["xyxy"])
                       for anchor in anchors[box["class_id"]]), default=0)
        if overlap < cutoff:
            candidates[box["class_id"]].append(box)
        elif soft:
            candidates[box["class_id"]].append(dict(box, conf=box["conf"] * (1 - overlap)))
    proposed = [box for boxes in candidates.values() for box in supplemental_nms(boxes, cutoff)]
    stable = base + [box for box in proposed if box["conf"] >= .25]
    low = [box for box in proposed if box["conf"] < .25 and (soft or not any(
        anchor["class_id"] == box["class_id"] and anchor["conf"] >= box["conf"]
        and intersect_over_union(anchor["xyxy"], box["xyxy"]) >= cutoff for anchor in stable
    ))]
    names = {cid: name for name, cid in CLASSES.items()}
    return [dict(label=names[box["class_id"]],
                 conf=float32(box["conf"]),
                 xyxy=list(map(float32, box.get("fused_xyxy", box["xyxy"])))) for box in stable + low]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-cameras", action="store_true")
    parser.add_argument("--fuse", action="store_true")
    parser.add_argument("--soft", action="store_true")
    args = parser.parse_args()
    if args.soft and args.fuse:
        parser.error("Run fusion and score decay separately")
    folder = REPORT / "full1280"
    totals = defaultdict(Counter)
    samples = 0
    folders = [folder, folder / "rlivit_more_cameras"] if args.all_cameras else [folder]
    for source in folders:
        samples += score_cache(source, totals, args.all_cameras, args.fuse, args.soft)
    results = [dict(merge_iou=cutoff, confidence=conf, **row_from_counts(group, "all", counts))
               for (group, cutoff, conf), counts in totals.items()]
    destination = REPORT / "next_e1" / "merge_cameras.json" if args.all_cameras else folder / "merge_probe.json"
    if args.fuse:
        destination = destination.with_name(destination.stem + "_fused.json")
    if args.soft:
        destination = destination.with_name(destination.stem + "_soft.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(dict(frames=samples, results=results), indent=2), encoding="utf-8")


def score_cache(source, totals, per_camera, fuse, soft):
    samples = 0
    with (source / "rlivit_d1.jsonl").open(encoding="utf-8") as cache:
        for line in cache:
            sample = json.loads(line)
            group = "location_1" if source.name == "full1280" else sample["group"]
            groups = ("all", group) if per_camera else ("all",)
            samples += 1
            for cutoff in CUTOFFS:
                predictions = replay(sample["before_merge"], cutoff, fuse=fuse, soft=soft)
                if not (fuse or soft) and cutoff == .45 and predictions != sample["predictions"]:
                    raise ValueError(f"Original merge replay differs: {sample['frame']}")
                for name in CLASSES:
                    truth = [box for box in sample["truth"] if box["label"] == name]
                    proposed = [box for box in predictions if box["label"] == name]
                    for confidence in THRESHOLDS:
                        kept = [box for box in proposed if box["conf"] >= confidence]
                        counts = Counter()
                        accumulate(truth, kept, counts)
                        for key in groups:
                            totals[key, cutoff, confidence].update(counts)
    return samples


if __name__ == "__main__":
    main()

"""Test smoothing and real-box gap recovery on contiguous external 10 FPS clips."""
import argparse
import json
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import OUTPUT, ROOT, progress
from probe_d1_micro_f1_temporal import projected_boxes
from score_frozen_campusflow import accumulate, row_from_counts

CACHES = {"helmet_10fps": "motorcycle", "vietnam_vehicle_10fps": "vehicle"}


def blend(a, b, weight):
    return [(1 - weight) * x + weight * y for x, y in zip(a, b, strict=True)]


def reciprocal(first, second, minimum):
    if not first or not second:
        return []
    matrix = overlaps(first, second)
    return [(i, j) for i, j in enumerate(matrix.argmax(axis=1))
            if matrix[i, j] >= minimum and matrix[:, j].argmax() == i]


def smooth(base, left, right, weight):
    left_links = dict(reciprocal(base, left, .45))
    right_links = dict(reciprocal(base, right, .45))
    result = base.copy()
    for i in left_links.keys() & right_links.keys():
        middle = blend(left[left_links[i]]["xyxy"], right[right_links[i]]["xyxy"], .5)
        if overlaps([base[i]], [{"xyxy": middle}])[0, 0] >= .50:
            result[i] = dict(base[i], xyxy=blend(base[i]["xyxy"], middle, weight))
    return result


def positions(anchors, index, max_gap):
    expected = []
    for gap in range(1, max_gap + 1):
        for step in range(1, gap + 1):
            first = index - step
            last = first + gap + 1
            if any(frame not in anchors for frame in range(first - 1, last + 2)):
                continue
            left = [anchors[first][i]
                    for i, _ in reciprocal(anchors[first], anchors[first - 1], .40)]
            right = [anchors[last][i]
                     for i, _ in reciprocal(anchors[last], anchors[last + 1], .40)]
            tracks = [projected_boxes(left, right, k / (gap + 1), .35)
                      for k in range(1, gap + 1)]
            for track in zip(*tracks, strict=True):
                if any(overlaps([p], anchors[first + k]).max(initial=0) >= .40
                       for k, p in enumerate(track, 1)):
                    continue
                box = track[step - 1]
                if overlaps([box], expected).max(initial=0) < .40:
                    expected.append(box)
    return expected


def restore(expected, weak, base, minimum):
    matrix = overlaps(expected, weak)
    blocked = overlaps(weak, base).max(axis=1, initial=0) >= .40
    pairs = [(matrix[i, j], i, j)
             for i, j in np.argwhere((matrix >= minimum) & ~blocked)]
    used, added = set(), []
    for _, i, j in sorted(pairs, reverse=True):
        if i in used or overlaps([weak[j]], added).max(initial=0) >= .40:
            continue
        used.add(i)
        added.append(weak[j])
    return added


def confirmed_candidates(weak):
    by_source = {source: [b for b in weak if b["source"] == source]
                 for source in ("full", "crop")}
    agreements = overlaps(by_source["full"], by_source["crop"]) >= .45
    return [box for source, matches in (("full", agreements.any(axis=1)),
                                       ("crop", agreements.any(axis=0)))
            for box, matched in zip(by_source[source], matches, strict=True) if matched]


def deduplicate(base, left, right, containment, same_class=False):
    if len(base) < 2 or not left or not right:
        return base
    coords = np.asarray([b["xyxy"] for b in base])
    size = coords[:, 2:] - coords[:, :2]
    area = size.prod(axis=1)
    distances = (coords[:, :2] + coords[:, 2:]) / 2
    intersection = np.maximum(0, np.minimum(coords[:, None, 2:], coords[None, :, 2:])
                              - np.maximum(coords[:, None, :2], coords[None, :, :2])).prod(axis=2)
    close = (np.linalg.norm(distances[:, None] - distances[None, :], axis=2)
             <= .16 * np.minimum.outer(np.linalg.norm(size, axis=1), np.linalg.norm(size, axis=1)))
    tests = []
    quality = np.zeros(len(base))
    labels = np.array([b["class"] for b in base]) if same_class else None
    for neighbor in (left, right):
        matrix = overlaps(base, neighbor)
        if same_class:
            matrix *= labels[:, None] == np.asarray([b["class"] for b in neighbor])
        best = matrix.argmax(axis=1)
        support = matrix.max(axis=1)
        tests.append((best[:, None] == best[None, :])
                     & (support[:, None] >= .35) & (support[None, :] >= .35))
        quality += support
    duplicated = (intersection >= containment * np.minimum.outer(area, area)) & close & tests[0] & tests[1]
    if same_class:
        duplicated &= labels[:, None] == labels
    order = sorted(range(len(base)), key=lambda i: (-quality[i], -base[i]["conf"], i))
    keep = set()
    for i in order:
        if not any(duplicated[i, j] for j in keep):
            keep.add(i)
    return [b for i, b in enumerate(base) if i in keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--premerge", action="store_true")
    parser.add_argument("--separate-progress", action="store_true")
    args = parser.parse_args()
    mode = args.premerge
    progress_filename = "PREMERGE_EVAL_PROGRESS.md" if args.separate_progress else "PROGRESS.md"
    prefix = "premerge_eval." if mode else "temporal."
    totals, changes = defaultdict(Counter), Counter()
    done = 0
    try:
        for folder, label in CACHES.items():
            path = (OUTPUT / f"{folder}_premerge.jsonl" if mode
                    else ROOT / "next_e1" / folder / "predictions.jsonl")
            sequences = defaultdict(dict)
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    sample = json.loads(line)
                    sequence, index = sample["frame"].rsplit("_", 1)
                    group = sequences[sample["group"], sequence]
                    if int(index) in group:
                        raise ValueError(f"Duplicate frame {sample['frame']}")
                    group[int(index)] = sample
            for sequence in sequences.values():
                anchors = {index: [b for b in s["predictions"] if mode or b["conf"] >= .25]
                           for index, s in sequence.items()}
                for index, frame in sequence.items():
                    base = anchors[index]
                    weak = (frame["raw"] if mode else
                            [b for b in frame["predictions"] if .03 <= b["conf"] < .25])
                    confirmed = confirmed_candidates(weak) if mode else []
                    variants = {"baseline": base}
                    for span, weight in product((1, 2, 3), (.25, .50)):
                        if all(k in anchors for k in range(index - span, index + span + 1)):
                            adjusted = smooth(base, anchors[index - span], anchors[index + span], weight)
                        else:
                            adjusted = base
                        variants[f"smooth_span{span}_w{weight:g}"] = adjusted
                    for max_gap in (1, 2, 3):
                        expected = positions(anchors, index, max_gap)
                        invented = [dict(b, label=label, conf=.02) for b in expected]
                        variants[f"interpolate_gap{max_gap}"] = base + invented
                        for minimum in (.35, .50):
                            added = restore(expected, weak, base, minimum)
                            variants[f"restore_gap{max_gap}_iou{minimum:g}"] = base + added
                            if mode:
                                added = restore(expected, confirmed, base, minimum)
                                variants[f"confirmed_gap{max_gap}_iou{minimum:g}"] = base + added
                    if mode:
                        for containment in (.75, .85, .95):
                            variants[f"dedup_{containment:g}"] = deduplicate(
                                base, anchors.get(index - 1, []), anchors.get(index + 1, []), containment)
                            variants[f"dedup_same_class_{containment:g}"] = deduplicate(
                                base, anchors.get(index - 1, []), anchors.get(index + 1, []),
                                containment, same_class=True)
                    for variant, boxes in variants.items():
                        accumulate(frame["truth"], boxes, totals[folder, variant])
                        changes[folder, variant] += (abs(len(boxes) - len(base)) if variant.startswith("dedup")
                                                      else sum(a != b for a, b in zip(base, boxes))
                                                      + len(boxes) - len(base))
                    done += 1
                    if done % 50 == 0:
                        progress("Running V2.1/V2.2 external temporal experiments", done, 467,
                                 prefix, progress_filename)
        if done != 467:
            raise ValueError(f"Unexpected external clip coverage: {done}")
        results = [
            dict(row_from_counts(folder, CACHES[folder], stats), variant=variant,
                 changed=changes[folder, variant])
            for (folder, variant), stats in sorted(totals.items())
        ]
        name = "dev_temporal_premerge_scores.json" if mode else "dev_temporal_scores.json"
        (OUTPUT / name).write_text(json.dumps(results, indent=2), encoding="utf-8")
        progress("Complete V2.1/V2.2 external temporal experiments", done, 467,
                 prefix, progress_filename)
    except Exception:
        progress("Failed V2.1/V2.2 temporal experiments", done, 467,
                 prefix, progress_filename)
        raise


if __name__ == "__main__":
    main()

"""Classify extra unmatched detections on completed, paired CampusFlow clips."""
import argparse
import csv
import json
from collections import Counter

import numpy as np

import analyze_yolo_errors as visual
from analyze_yolo_errors import overlaps
from evaluate_d1_micro_f1_campusflow import suppress_by_class
from inventory_campusflow_test import DATA
from probe_d1_micro_f1_thresholds import REPORT
from score_frozen_campusflow import box_size, row_from_counts

RUN = REPORT / "campusflow_1280"


def classify(truth, proposals, counts, on_example=None, matched_sizes=None):
    preds = sorted(proposals, key=lambda d: d["conf"], reverse=True)
    ious = overlaps(truth, preds)
    labels = np.asarray([box["class"] for box in truth], dtype=str)
    matched = set()
    for j, box in enumerate(preds):
        same = labels == box["class"]
        hits = np.flatnonzero(same & (ious[:, j] >= .5))
        match = max((i for i in hits if i not in matched),
                    key=lambda i: (ious[i, j], i), default=None)
        if match is not None:
            matched.add(match)
            if matched_sizes is not None:
                matched_sizes[box["class"], box_size(truth[match])] += 1
            continue
        if hits.size:
            reason = "duplicate"
        elif np.any(~same & (ious[:, j] >= .5)):
            reason = "different_class_overlap"
        elif np.any(same & (ious[:, j] >= .3)):
            reason = "localization"
        else:
            reason = "other_unmatched"
        counts[box["class"], reason] += 1
        if on_example is not None:
            reference = truth[max(hits, key=lambda i: ious[i, j])] if hits.size else None
            on_example(reason, reference, box)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-transfer-video", help="Audit one completed source-threshold clip.")
    args = parser.parse_args()
    if args.source_transfer_video:
        audit_source_transfer(args.source_transfer_video)
        return
    clips = json.loads((RUN / "per_video.json").read_text())
    old = REPORT.parent / "d1_far_crop_all11" / "ranked"
    metrics = []
    examples = []
    visual.OUT = RUN
    (RUN / "examples").mkdir(exist_ok=True)
    baseline_file = old.parent / "summary.csv"
    with baseline_file.open(encoding="utf-8-sig") as handle:
        baseline = {r["group"]: int(r["fp"]) for r in csv.DictReader(handle)
                    if r["method"] == "D1" and r["detection_class"] == "all"}
    for clip in clips:
        name = clip["video"]
        counts = [Counter(), Counter()]
        rendered = set()

        def record_example(reason, truth, box):
            label = box["class"]
            selected = ((reason == "duplicate" and label in {"person", "motorcycle"})
                        or (reason == "other_unmatched" and label == "truck"))
            if label in rendered or not selected:
                return
            frame = ref["frame_idx"]
            path = visual.save_example("D1_1280", name, frame, f"{reason}_{label}", truth, box)
            examples.append(dict(video=name, frame=frame, label=label, reason=reason, image=f"examples/{path}"))
            rendered.add(label)
        with (DATA / "labels" / "roi" / f"{name}.jsonl").open(encoding="utf-8") as refs, (
            old / f"{name}.jsonl"
        ).open(encoding="utf-8") as originals, (RUN / f"{name}.jsonl").open(encoding="utf-8") as candidates:
            for a, b, c in zip(refs, originals, candidates, strict=True):
                ref, prior, candidate = map(json.loads, (a, b, c))
                if not ref["frame_idx"] == prior["frame_idx"] == candidate["frame_idx"]:
                    raise ValueError(f"Frame alignment mismatch in {name}")
                classify(ref["detections"], [d for d in prior["detections"] if d["conf"] >= .25], counts[0])
                classify(ref["detections"], candidate["detections"], counts[1], record_example)
        if [sum(c.values()) for c in counts] != [baseline[name], clip["metrics"]["fp"]]:
            raise ValueError(f"False positives do not reconcile in {name}")
        for label, reason in sorted(counts[0].keys() | counts[1].keys()):
            a, b = (c[label, reason] for c in counts)
            metrics.append((name, label, reason, a, b, b-a))
    with (RUN / "fp_audit.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("video", "class", "reason", "d1_fp", "d1_1280_fp", "delta_fp"))
        writer.writerows(metrics)
    (RUN / "fp_examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")


def audit_source_transfer(name):
    root = REPORT / "campusflow_next"
    output = root / "source_transfer"
    clips = json.loads((output / "run/per_video.json").read_text(encoding="utf-8"))
    current = next((row for row in clips if row["video"] == name), None)
    if current is None:
        raise ValueError(f"No completed source-threshold clip: {name}")
    with (root / "nms_055_clips.csv").open(encoding="utf-8-sig", newline="") as source:
        baseline_fp = next(int(row["fp"]) for row in csv.DictReader(source) if row["video"] == name)
    prior, changed = Counter(), Counter()
    support, predicted, matched = Counter(), Counter(), Counter()
    seen = 0
    with (DATA / "labels/roi" / f"{name}.jsonl").open(encoding="utf-8") as truth, (
        root / "run" / f"{name}.jsonl"
    ).open(encoding="utf-8") as baseline, (output / "run" / f"{name}.jsonl").open(encoding="utf-8") as candidate:
        for lines in zip(truth, baseline, candidate, strict=True):
            ref, old, new = map(json.loads, lines)
            if not ref["frame_idx"] == old["frame_idx"] == new["frame_idx"] == seen:
                raise ValueError(f"Frame index mismatch in {name}/{seen}")
            previous = suppress_by_class(old["detections"], .55)
            support.update((box["class"], box_size(box)) for box in ref["detections"])
            predicted.update(box["class"] for box in previous)
            classify(ref["detections"], previous, prior, matched_sizes=matched)
            classify(ref["detections"], new["detections"], changed)
            seen += 1
    if seen != current["frames"] or [sum(prior.values()), sum(changed.values())] != [
        baseline_fp, current["metrics"]["fp"]
    ]:
        raise ValueError(f"{name} FP audit did not reconcile with the paired comparison")
    class_deltas = {}
    for after in current["per_class"]:
        label = after["detection_class"]
        totals = Counter(pred=predicted[label])
        for size in ("small", "medium", "large"):
            totals[f"{size}_gt"] = support[label, size]
            totals[f"{size}_tp"] = matched[label, size]
            totals["gt"] += support[label, size]
            totals["tp"] += matched[label, size]
            if support[label, size] != after[f"{size}_gt"]:
                raise ValueError(f"{name}/{label}/{size} support differs from candidate")
        before = row_from_counts(name, label, totals)
        class_deltas[label] = dict(baseline_f1=before["f1"], candidate_f1=after["f1"], **{
            f"delta_{key}": after[key] - before[key]
            for key in ("tp", "fp", "fn", "small_tp", "medium_tp", "large_tp")
        })
    (output / f"{name}_class_deltas.json").write_text(json.dumps(class_deltas, indent=2), encoding="utf-8")
    with (output / f"{name}_fp_audit.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("class", "reason", "baseline_fp", "candidate_fp", "delta_fp"))
        for label, reason in sorted(prior.keys() | changed.keys()):
            before, after = prior[label, reason], changed[label, reason]
            writer.writerow((label, reason, before, after, after - before))


if __name__ == "__main__":
    main()

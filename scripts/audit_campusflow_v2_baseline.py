"""Reconcile the frozen benchmark and attribute misses on external development frames."""
import json
from collections import Counter
from datetime import datetime, timedelta, timezone

import numpy as np

from analyze_yolo_errors import overlaps
from evaluate_d1_micro_f1_campusflow import rescore_completed_clip, suppress_by_class
from inventory_campusflow_test import DATA, OUT
from probe_d1_source_calibration import CACHE, box_key
from predict_frozen_campusflow import CLASSES
from score_frozen_campusflow import box_size, row_from_counts

ROOT = OUT / "micro_f1"
OUTPUT = ROOT / "v2"
RUN = ROOT / "campusflow_next/source_transfer/run"
FLOORS = (.03, .06, .10)


def progress(stage, done, total, log_prefix="", filename="PROGRESS.md"):
    stamp = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    pending = OUTPUT / f"{filename}.tmp"
    pending.write_text(
        f"# CampusFlow V2\n\n{stage} · {done}/{total} · {stamp}\n\n"
        f"[Output]({log_prefix}stdout.log) · [Errors]({log_prefix}stderr.log)\n", encoding="utf-8")
    pending.replace(OUTPUT / filename)


def reconcile():
    videos = json.loads((OUT / "campusflow_test_lock.json").read_text(encoding="utf-8"))["videos"]
    expected = {row["video"]: row for row in json.loads((RUN / "per_video.json").read_text())}
    counts = {}
    for i, video in enumerate(videos, start=1):
        name = video["video"]
        totals = {(name, label): Counter() for label in CLASSES}
        frames = rescore_completed_clip(DATA / "labels/roi" / f"{name}.jsonl",
                                        RUN / f"{name}.jsonl", video, totals)
        observed = {label: row_from_counts(name, label, totals[name, label]) for label in CLASSES}
        if frames != expected[name]["frames"] or observed != {
            row["detection_class"]: row for row in expected[name]["per_class"]
        }:
            raise ValueError(f"Frozen score differs for {name}")
        counts[name] = {"frames": frames, "classes": observed}
        progress("Running baseline replay", i, len(videos))
    return counts


def attribute(sample, miss_counts, camera):
    raw = sample["before_merge"]
    refs = sample["truth"]
    sources = {}
    for box in raw:
        sources.setdefault(box_key(box, box["class_id"]), "crop" if "class" in box else "full")
    candidates = []
    for box in sample["predictions"]:
        source = sources[box_key(box, CLASSES[box["label"]])]
        if box["conf"] >= (.10 if source == "full" else .50):
            candidates.append(dict(box, **{"class": box["label"]}))
    final = suppress_by_class(candidates, .55)
    cache_stats = Counter(
        (("crop" if "class" in box else "full"), floor)
        for box in raw for floor in FLOORS if box["conf"] >= floor
    )
    for label, class_id in CLASSES.items():
        truth = [box for box in refs if box["label"] == label]
        if not truth:
            continue
        predictions = [box for box in final if box["class"] == label]
        matching_iou = overlaps(truth, predictions)
        matched = set()
        for column in matching_iou.T:
            idx = max((i for i in np.flatnonzero(column >= .5) if i not in matched),
                      key=lambda i: (column[i], i), default=None)
            if idx is not None:
                matched.add(idx)
        pool = [box for box in raw if box["class_id"] == class_id]
        candidate_iou = overlaps(truth, pool)
        scores = np.array([box["conf"] for box in pool])
        for i, box in enumerate(truth):
            if i in matched:
                continue
            key = (camera, label, box_size(box))
            for floor in FLOORS:
                best = candidate_iou[i, scores >= floor].max(initial=0)
                if (matching_iou[i] >= .5).any():
                    reason = "competing_match"
                elif best >= .5:
                    reason = "filtered_candidate"
                elif best >= .25:
                    reason = "localization"
                else:
                    reason = "missing_candidate"
                miss_counts[(*key, floor, reason)] += 1
    return cache_stats


def main():
    try:
        baseline = reconcile()
        (OUTPUT / "baseline_replay.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
        misses, raw_counts = Counter(), Counter()
        frames = 0
        for folder in ("location_1", "locations_3_7"):
            with (CACHE / folder / "rlivit_d1.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    sample = json.loads(line)
                    camera = folder if folder == "location_1" else sample["group"]
                    raw_counts.update(attribute(sample, misses, camera))
                    frames += 1
                    if frames % 100 == 0:
                        progress("Running external dev audit", frames, 936)
        if frames != 936:
            raise ValueError(f"Expected 936 external frames, got {frames}")
        report = {
            "frames": frames,
            "raw_counts": [{"source": s, "floor": f, "count": n} for (s, f), n in sorted(raw_counts.items())],
            "misses": [
                dict(camera=c, label=l, size=s, floor=f, reason=r, count=n)
                for (c, l, s, f, r), n in sorted(misses.items())
            ],
        }
        (OUTPUT / "dev_miss_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        progress("Complete baseline replay and external dev audit", frames, 936)
    except Exception:
        progress("Failed. See stderr.log", 0, 0)
        raise


if __name__ == "__main__":
    main()

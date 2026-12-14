"""Test full/crop logistic calibration with the evaluated camera held out."""
import json
from collections import Counter

import numpy as np

from analyze_yolo_errors import overlaps
from evaluate_d1_micro_f1_campusflow import suppress_by_class
from inventory_campusflow_test import OUT
from predict_frozen_campusflow import CLASSES
from score_frozen_campusflow import accumulate, row_from_counts

ROOT = OUT / "micro_f1"
CACHE = ROOT / "next_e4/yolo26x_1536"
THRESHOLDS = (.10, .15, .20, .25, .30, .35, .40, .45, .50, .60, .70)


def box_key(box, class_id):
    return class_id, tuple(np.asarray((*box["xyxy"], box["conf"]), dtype=np.float32))


def load():
    frames = []
    for folder in ("location_1", "locations_3_7"):
        with (CACHE / folder / "rlivit_d1.jsonl").open(encoding="utf8") as cache:
            for line in cache:
                sample = json.loads(line)
                camera = "location_1" if folder == "location_1" else sample["group"]
                sources = {}
                for box in sample["before_merge"]:
                    key = box_key(box, box["class_id"])
                    sources.setdefault(key, "crop" if "class" in box else "full")
                candidates = [
                    dict(box, source=sources[box_key(box, CLASSES[box["label"]])],
                         **{"class": box["label"]})
                    for box in sample["predictions"]
                ]
                frames.append((camera, sample["truth"], candidates))
    return frames


def logit(scores):
    clipped = np.clip(scores, .0001, .9999)
    return np.log(clipped / (1 - clipped))


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -30, 30)))


def samples(truth, candidates):
    for label in CLASSES:
        refs = [box for box in truth if box["label"] == label]
        boxes = sorted((box for box in candidates if box["label"] == label),
                       key=lambda box: -box["conf"])
        used = set()
        for box, row in zip(boxes, overlaps(refs, boxes).T, strict=True):
            index = max((i for i in np.flatnonzero(row >= .50) if i not in used),
                        key=lambda i: (row[i], i), default=None)
            if index is not None:
                used.add(index)
            yield box["source"], box["conf"], index is not None


def calibrate(rows):
    scores, matched = np.asarray(rows).T
    x = np.column_stack((np.ones(len(scores)), logit(scores)))
    beta = np.zeros(2)
    penalty = np.diag([1e-5, .01])
    for _ in range(30):
        probability = sigmoid(x @ beta)
        weights = probability * (1 - probability)
        step = np.linalg.solve((x.T * weights) @ x + penalty,
                               x.T @ (matched - probability) - penalty @ beta)
        beta += step
        if np.linalg.norm(step) < 1e-7:
            break
    return beta


def score(frames, models, thresholds):
    totals = {threshold: Counter() for threshold in thresholds}
    for _, truth, boxes in frames:
        if models:
            values = logit([box["conf"] for box in boxes])
            boxes = [dict(box, conf=float(sigmoid(models[box["source"]][0] +
                                                  models[box["source"]][1] * value)))
                     for box, value in zip(boxes, values, strict=True)]
        kept = suppress_by_class(boxes, .55)
        for label in CLASSES:
            refs = [box for box in truth if box["label"] == label]
            candidates = [box for box in kept if box["label"] == label]
            for threshold, counts in totals.items():
                accumulate(refs, [box for box in candidates if box["conf"] >= threshold], counts)
    return totals


def main():
    frames = load()
    training = {}
    for camera, truth, boxes in frames:
        cache = training.setdefault(camera, {"full": [], "crop": []})
        for source, confidence, matched in samples(truth, boxes):
            cache[source].append((confidence, matched))
    overall = {"baseline": Counter(), "candidate": Counter()}
    folds = []
    for camera in sorted(training):
        train = [frame for frame in frames if frame[0] != camera]
        test = [frame for frame in frames if frame[0] == camera]
        models = {source: calibrate([row for c in training if c != camera for row in training[c][source]])
                  for source in ("full", "crop")}
        grid = score(train, models, THRESHOLDS)
        threshold = max(grid, key=lambda t: row_from_counts("train", "all", grid[t])["f1"])
        baseline = score(test, None, (.25,))[.25]
        candidate = score(test, models, (threshold,))[threshold]
        overall["baseline"].update(baseline)
        overall["candidate"].update(candidate)
        folds.append(dict(camera=camera, frames=len(test), threshold=threshold,
                          models={name: values.tolist() for name, values in models.items()},
                          baseline=row_from_counts(camera, "all", baseline),
                          candidate=row_from_counts(camera, "all", candidate)))
    report = dict(frames=len(frames), folds=folds,
                  pooled={name: row_from_counts("all", "all", counts) for name, counts in overall.items()})
    (ROOT / "next_e1/source_logistic_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

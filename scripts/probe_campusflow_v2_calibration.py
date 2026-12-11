"""Nested camera holdouts for filtering already admitted boxes using spatial context."""
import json
from collections import Counter, defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import CACHE, CLASSES, OUTPUT, box_key, suppress_by_class
from probe_campusflow_v2_geometry import BDD
from score_frozen_campusflow import accumulate, row_from_counts

THRESHOLDS = (0., .10, .20, .30, .40, .50, .60)
LABELS = ("person", "motorcycle")


def load():
    frames = defaultdict(list)
    for i, path in enumerate((CACHE/"location_1/rlivit_d1.jsonl",
                              CACHE/"locations_3_7/rlivit_d1.jsonl", BDD)):
        with path.open(encoding="utf8") as stream:
            for line in stream:
                s = json.loads(line)
                group = ("location_1", s["group"], "bdd_dark")[i]
                raw = s["before_merge"]
                origins = {}
                for b in raw:
                    origins.setdefault(box_key(b, b["class_id"]), "crop" if "class" in b else "full")
                kept = suppress_by_class([
                    dict(b, source=source, **{"class":b["label"]})
                    for b in s["predictions"]
                    for source in (origins[box_key(b, CLASSES[b["label"]])],)
                    if b["conf"] >= (.1 if source == "full" else .5)
                ], .55)
                for label in LABELS:
                    boxes = [b for b in kept if b["class"] == label]
                    truth = [b for b in s["truth"] if b["label"] == label]
                    peers = [b for b in raw if b["class_id"] == CLASSES[label] and b["conf"] >= .03]
                    raw_iou = overlaps(boxes, peers)
                    self_iou = overlaps(boxes, boxes)
                    np.fill_diagonal(self_iou, 0)
                    match_iou = overlaps(boxes, truth)
                    claimed = set()
                    data, y = [], []
                    for j, b in enumerate(boxes):
                        x, q, u, v = b["xyxy"]
                        other = np.array([("class" in p) != (b["source"] == "crop") for p in peers], dtype=bool)
                        vals = raw_iou[j]
                        other_scores = [p["conf"] for p, k in zip(peers, other & (vals >= .35), strict=True) if k]
                        candidate = max((k for k, value in enumerate(match_iou[j])
                                         if value >= .50 and k not in claimed),
                                        key=lambda k: (match_iou[j,k], k), default=None)
                        if candidate is not None:
                            claimed.add(candidate)
                        data.append([b["conf"], b["source"] == "crop", np.log1p(u-x), np.log1p(v-q),
                                     vals[other].max(initial=0), max(other_scores, default=0),
                                     self_iou[j].max(initial=0), sum(self_iou[j] >= .15)])
                        y.append(candidate is not None)
                    frames[group,label].append((truth, boxes, np.asarray(data).reshape(-1, 8), y))
    return frames


def fit(frames, groups, label, method):
    train = [r for g in groups for r in frames[g,label] if len(r[2])]
    x = np.concatenate([r[2] for r in train])
    y = np.concatenate([r[3] for r in train])
    if y.sum() < 25 or (~y).sum() < 25:
        return None
    model = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)) if method == "logistic"
             else HistGradientBoostingClassifier(max_iter=85, max_leaf_nodes=15, random_state=0))
    return model.fit(x, y)


def score(frames, model, thresholds):
    totals = {t: Counter() for t in thresholds}
    rows = [r[2] for r in frames]
    n = sum(map(len, rows))
    probabilities = model.predict_proba(np.concatenate(rows))[:,1] if model is not None and n else np.ones(n)
    offset = 0
    for truth, boxes, _, _ in frames:
        p = probabilities[offset:offset+len(boxes)]
        for t in thresholds:
            accumulate(truth, [b for b, score in zip(boxes,p,strict=True) if score >= t], totals[t])
        offset += len(boxes)
    return totals


def main():
    frames = load()
    groups = sorted({g for g,_ in frames})
    rows = []
    for test in groups:
        training = [g for g in groups if g != test]
        print("Outer holdout", test, flush=True)
        for label in LABELS:
            for method in ("logistic","histogram"):
                inner = defaultdict(Counter)
                for validation in training:
                    model = fit(frames, [g for g in training if g != validation], label, method)
                    for t, c in score(frames[validation,label],model,THRESHOLDS).items():
                        inner[t].update(c)
                threshold = max(THRESHOLDS, key=lambda t: (row_from_counts("inner",label,inner[t])["f1"] or 0,-t))
                model = fit(frames, training,label,method)
                results = score(frames[test,label],model,tuple(dict.fromkeys((0.,threshold))))
                rows.append(dict(group=test,label=label,method=method,threshold=threshold,
                                 baseline=row_from_counts(test,label,results[0.]),
                                 result=row_from_counts(test,label,results[threshold])))
    (OUTPUT/"dev_context_holdouts.json").write_text(json.dumps(rows,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()

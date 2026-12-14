"""Learn to recover rejected YOLO candidates using only held-out external dev groups."""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import CLASSES, OUTPUT, box_key, progress
from audit_campusflow_v2_small_tile_recall import external_frames
from evaluate_d1_micro_f1_campusflow import verify_v2_context
from probe_campusflow_v2_calibration import fit
from probe_campusflow_v2_context import variants
from probe_campusflow_v2_small_tiles import sources
from score_frozen_campusflow import accumulate, box_size, row_from_counts

LABELS = ("person", "motorcycle")
THRESHOLDS = (.2, .35, .5, .65, .8, .9, 1.1)


def load(use_margin):
    frames = defaultdict(list)
    coverage = Counter()
    first, other_paths, dark = sources()
    for index, (group, sample) in enumerate(external_frames(), 1):
        policies = dict(variants(sample))
        frame = sample["frame"]
        path = (first[frame] if group == "location_1" else dark[frame]
                if group == "bdd_dark" else other_paths[group, frame])
        with Image.open(path) as image:
            w, h = image.size
        windows = [(round(w*l), round(h*.25), round(w*(l+.4)), round(h*.63), None)
                   for l in (0, .3, .6)]
        for label in LABELS:
            truth = [b for b in sample["truth"] if b["label"] == label]
            base = [b for b in policies["baseline"] if b["class"] == label]
            law = [b for b in policies["rescue_0.2_0.45"] if b["class"] == label]
            matched = set()
            for col in overlaps(truth, base).T:
                found = max((i for i in np.flatnonzero(col >= .5) if i not in matched),
                            key=lambda i: (col[i], i), default=None)
                if found is not None:
                    matched.add(found)
            missed = [box for i, box in enumerate(truth) if i not in matched]
            raw = [b for b in sample["before_merge"] if b["class_id"] == CLASSES[label] and b["conf"] >= .03]
            kept = [dict(b, class_id=CLASSES[label]) for b in base]
            full = {box_key(b, CLASSES[label]) for b in raw if "class" not in b}
            verified = verify_v2_context(kept, [b for b in kept if box_key(b, CLASSES[label]) in full],
                                         [b for b in raw if "class" in b], windows)
            near = overlaps(raw, base).max(axis=1, initial=0)
            pair = overlaps(raw, raw)
            crop = np.asarray(["class" in b for b in raw], dtype=bool)
            scores = np.asarray([b["conf"] for b in raw])
            candidate_iou = overlaps(raw, missed)
            candidates, features, target = [], [], []
            for j, b in enumerate(raw):
                if near[j] >= .35:
                    continue
                x, y, u, v = b["xyxy"]
                other = crop != crop[j]
                support = other & (pair[j] >= .35)
                candidates.append(dict(b, **{"class": label}))
                feature = [b["conf"], crop[j], np.log1p(u-x), np.log1p(v-y),
                           pair[j,other].max(initial=0), scores[support].max(initial=0),
                           near[j], int((pair[j] >= .15).sum())-1]
                if use_margin:
                    margins = [min(x-l, y-t, right-u, bottom-v)
                               for l,t,right,bottom,_ in windows]
                    feature.append(max(margins) / max(u-x, v-y, 1))
                features.append(feature)
                target.append(candidate_iou[j].max(initial=0) >= .5)
            reachable = candidate_iou[near < .35].max(axis=0, initial=0)
            for b, iou in zip(missed, reachable, strict=True):
                k = group, label, box_size(b)
                coverage[*k, "missed"] += 1
                coverage[*k, "reachable"] += int(iou >= .5)
            frames[group,label].append((truth, base, np.asarray(features).reshape(-1,9 if use_margin else 8),
                                        target, candidates, law, verified))
        if index % 200 == 0:
            progress("Building rejected candidate features", index, 1448, "recovery.")
    return frames, coverage


def evaluate(rows, model, thresholds, filtered=False):
    thresholds = tuple(dict.fromkeys(thresholds))
    totals = {t: Counter() for t in thresholds}
    features = np.concatenate([row[2] for row in rows])
    scores = model.predict_proba(features)[:,1] if model is not None and len(features) else np.zeros(len(features))
    offset = 0
    for truth, base, data, _, candidates, law, verified in rows:
        probability = scores[offset:offset+len(data)]
        offset += len(data)
        ranking = np.argsort(-probability, kind="stable")
        duplicate = overlaps(candidates, candidates) >= .35
        for t in thresholds:
            if t == "rule":
                accumulate(truth, law, totals[t])
                continue
            selected = []
            for idx in ranking:
                if probability[idx] < t:
                    break
                if not duplicate[idx,selected].any():
                    selected.append(idx)
            # Match all baseline predictions first, then additions by learned rank.
            added = [dict(candidates[idx], conf=-(rank+1)) for rank,idx in enumerate(selected)]
            accumulate(truth, (verified if filtered else base) + added, totals[t])
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop-margin", action="store_true")
    use_margin = parser.parse_args().crop_margin
    frames, coverage = load(use_margin)
    groups = sorted({g for g,_ in frames})
    result = []
    for i, test in enumerate(groups,1):
        training = [g for g in groups if g != test]
        for label in LABELS:
            for method in ("logistic","histogram"):
                inner = defaultdict(Counter)
                for val in training:
                    model = fit(frames, [g for g in training if g != val],label,method)
                    for threshold,c in evaluate(frames[val,label],model,THRESHOLDS).items():
                        inner[threshold].update(c)
                threshold = max(THRESHOLDS,key=lambda t: (row_from_counts("inner",label,inner[t])["f1"] or 0,t))
                model = fit(frames,training,label,method)
                held = evaluate(frames[test,label],model,(1.1,"rule",threshold))
                combined = evaluate(frames[test,label],model,(1.1,threshold),filtered=True)
                result.append(dict(group=test,label=label,method=method,threshold=threshold,
                                   trained=model is not None,
                                   filtered=row_from_counts(test,label,combined[1.1]),
                                   combined=row_from_counts(test,label,combined[threshold]),
                                   **{k:row_from_counts(test,label,held[t])
                                      for k,t in (("baseline",1.1),("rule","rule"),("recovery",threshold))}))
        progress("Completed held-out recovery folds",i,len(groups),"recovery.")
    report = dict(rows=result,coverage=[
        dict(group=g,label=l,size=s,reason=r,count=c) for (g,l,s,r),c in sorted(coverage.items())])
    name = "dev_learned_recovery_margin.json" if use_margin else "dev_learned_recovery.json"
    (OUTPUT/name).write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()

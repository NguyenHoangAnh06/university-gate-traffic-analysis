"""Select a truck-specific YOLO confidence on external groups and replay locked V2."""
import argparse
import json
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import DATA, OUTPUT, ROOT, progress, suppress_by_class
from audit_campusflow_v2_small_tile_recall import external_frames
from evaluate_d1_micro_f1_campusflow import filter_truck_confidence
from inventory_campusflow_test import OUT
from score_frozen_campusflow import accumulate, row_from_counts

FLOORS = (.25, .30, .35, .40, .45, .50, .55, .60, .65, .70, .75, .80, .85, .90, .95)
TRIAL = OUTPUT / "campusflow_context_run"
RULES = tuple(product((.25,.40,.50,.60), (.50,.70), (1.0,1.5,2.0)))
BASELINE = (.25, None, None)
REFERENCE = (.60, None, None)
NMS_GRID = (.55,.50,.45,.40,.35,.30,.25,.20,.15,.10)
JOINT = ((.60,.55), *(r for r in product(FLOORS,NMS_GRID) if r != (.60,.55)))
FINE = ((.60,.55), *((k/100,.55) for k in range(25,96) if k!=60))


def pick(curves, rules=FLOORS):
    return max(rules, key=lambda t: row_from_counts("dev", "truck", curves[t])["f1"] or 0)


def competition(trucks, rivals):
    return overlaps(trucks, rivals), np.asarray([b["conf"] for b in rivals])


def filter_trucks(trucks, rule, evidence):
    floor, iou, ratio = rule
    if iou is None:
        return [b for b in trucks if b["conf"] >= floor]
    matrix, scores = evidence
    return [b for b, row in zip(trucks, matrix, strict=True) if b["conf"] >= floor
            and not np.any((row >= iou) & (scores >= ratio*b["conf"]))]


def external(use_rivals, joint=False, fine=False):
    counts = defaultdict(Counter)
    rules = FINE if fine else JOINT if joint else (REFERENCE, BASELINE, *RULES) if use_rivals else FLOORS
    baseline = JOINT[0] if joint else REFERENCE if use_rivals else .25
    for i, (group, frame) in enumerate(external_frames(), 1):
        truth = [b for b in frame["truth"] if b["label"] == "truck"]
        kept = suppress_by_class([dict(b, **{"class": "truck"}) for b in frame["predictions"]
                                 if b["label"] == "truck" and b["conf"] >= .25], .55)
        rivals = suppress_by_class([dict(b, **{"class": b["label"]}) for b in frame["predictions"]
                                    if b["label"] in ("car","bus")
                                    and b["conf"] >= (.10 if b["label"] == "car" else .25)], .55)
        evidence = competition(kept, rivals) if use_rivals else None
        by_nms = ({iou:suppress_by_class(kept,iou) for iou in ({.55} if fine else NMS_GRID)}
                  if joint else {})
        for t in rules:
            filtered = (filter_truck_confidence(by_nms[t[1]],t[0]) if joint else
                        filter_trucks(kept,t,evidence) if use_rivals else
                        [b for b in kept if b["conf"] >= t])
            accumulate(truth, filtered, counts[group,t])
        if i % 200 == 0:
            progress("Running truck confidence on external dev", i, 1448, "truck.")
    if i != 1448:
        raise ValueError("Unexpected external frame count")
    groups = sorted({g for g,_ in counts})
    folds = []
    pooled = {t:sum((counts[g,t] for g in groups), Counter()) for t in rules}
    for held in groups:
        t = pick({x:pooled[x]-counts[held,x] for x in rules}, rules)
        folds.append(dict(group=held, threshold=t,
                          baseline=row_from_counts(held,"truck",counts[held,baseline]),
                          candidate=row_from_counts(held,"truck",counts[held,t])))
    return dict(threshold=pick(pooled,rules), folds=folds,
                curves=[dict(row_from_counts(g,"truck",counts[g,t]), threshold=t)
                        for g in groups for t in rules])


def benchmark(threshold, use_rivals, joint=False):
    lock = json.loads((OUT/"campusflow_test_lock.json").read_text())["videos"]
    previous = {x["video"]:x for x in json.loads((TRIAL/"per_video.json").read_text())}
    rows, error = [], Counter()
    for index, clip in enumerate(lock,1):
        name = clip["video"]
        stats = defaultdict(Counter)
        with (DATA/"labels/roi"/f"{name}.jsonl").open(encoding="utf8") as a, (
                TRIAL/f"{name}.jsonl").open(encoding="utf8") as b:
            for i,(x,y) in enumerate(zip(a,b,strict=True)):
                x,y = json.loads(x),json.loads(y)
                if x["frame_idx"] != i or y["frame_idx"] != i:
                    raise ValueError(f"Frame mismatch {name}/{i}")
                truth = x["detections"]
                pred = y["detections"]
                refs = [box for box in truth if box["class"] == "truck"]
                trucks = sorted([box for box in pred if box["class"] == "truck"], key=lambda b:-b["conf"])
                accumulate(refs,trucks,stats["baseline"])
                predictions = [b for b in pred if b["class"] in ("car","bus")]
                adjusted = (filter_truck_confidence(suppress_by_class(trucks,threshold[1]),threshold[0])
                            if joint else filter_trucks(trucks,threshold,competition(trucks,predictions)) if use_rivals else
                            filter_truck_confidence(trucks,threshold))
                accumulate(refs,adjusted,stats["candidate"])
                matched = set()
                matrix = overlaps(refs,trucks)
                rivals = [b for b in truth if b["class"] in ("car","bus")]
                rival_iou = overlaps(rivals,trucks)
                for j,col in enumerate(matrix.T):
                    k = max((k for k in np.flatnonzero(col >= .5) if k not in matched),
                            key=lambda k:(col[k],k), default=None)
                    if k is not None:
                        matched.add(k)
                    elif col.max(initial=0) >= .5:
                        error[name,"duplicate"] += 1
                    elif rival_iou[:,j].max(initial=0) >= .5:
                        error[name,"truck_on_"+rivals[int(rival_iou[:,j].argmax())]["class"]] += 1
                    elif col.max(initial=0) >= .25:
                        error[name,"truck_localization"] += 1
                    else:
                        error[name,"other_unmatched_truck"] += 1
        if i+1 != clip["frames"]:
            raise ValueError(f"Frame support changed for {name}")
        old = row_from_counts(name,"truck",stats["baseline"])
        archived = next(v for v in previous[name]["per_class"] if v["detection_class"]=="truck")
        if any(old[k] != archived[k] for k in ("tp","fp","fn")):
            raise ValueError(f"Baseline parity failed for {name}")
        candidate = row_from_counts(name,"truck",stats["candidate"])
        rows.append(dict(video=name, lighting=clip["lighting"], frames=i+1, baseline=old, candidate=candidate))
        progress("Comparing frozen threshold on CampusFlow",index,len(lock),"truck.")
    return dict(clips=rows,errors=[dict(video=v,reason=r,count=n) for (v,r),n in sorted(error.items())])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--cross-class",action="store_true")
    modes.add_argument("--joint-nms",action="store_true")
    modes.add_argument("--fine-confidence",action="store_true")
    args=parser.parse_args()
    use_rivals=args.cross_class
    joint = args.joint_nms or args.fine_confidence
    name=("truck_fine_confidence" if args.fine_confidence else "truck_joint_nms" if joint
          else "truck_cross_class" if use_rivals else "truck_threshold")
    dev = external(use_rivals,joint,args.fine_confidence)
    (OUTPUT/f"{name}_frozen.json").write_text(json.dumps(dev,indent=2),encoding="utf8")
    report = benchmark(dev["threshold"],use_rivals,joint)
    (OUTPUT/f"{name}_campusflow.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    progress("Complete truck threshold and error audit",11,11,"truck.")


if __name__ == "__main__":
    main()

"""Diagnostic matched-precision small-object recall on audited CampusFlow clips."""
import argparse
import json
from collections import Counter

import numpy as np

from analyze_yolo_errors import overlaps
from inventory_campusflow_test import DATA, OUT
from score_bdd_small_recall import FOCUS, matched_precision


def curves(folder, videos):
    bins = {label:Counter() for label in FOCUS}
    totals = Counter()
    small_totals = Counter()
    for vid in videos:
        with (folder/f"{vid}.jsonl").open(encoding="utf-8") as predictions, \
                (DATA/"labels/roi"/f"{vid}.jsonl").open(encoding="utf-8") as labels:
            for p,r in zip(predictions,labels,strict=True):
                pred,ref = json.loads(p),json.loads(r)
                if pred["frame_idx"] != ref["frame_idx"] or pred["video_id"] != vid:
                    raise ValueError(f"Frame alignment mismatch {vid}/{ref['frame_idx']}")
                for label in FOCUS:
                    truth = [d for d in ref["detections"] if d["class"] == label]
                    boxes = sorted((d for d in pred["detections"] if d["class"] == label),
                                   key=lambda d:d["conf"],reverse=True)
                    small = [(u-x)*(v-y)<32**2 for x,y,u,v in (d["xyxy"] for d in truth)]
                    totals[label] += len(truth)
                    small_totals[label] += sum(small)
                    used = set()
                    for box, ious in zip(boxes,overlaps(truth,boxes).T,strict=True):
                        confidence = box["conf"]
                        counts = bins[label]
                        counts[confidence,"pred"] += 1
                        index = max((i for i in np.flatnonzero(ious>=.50) if i not in used),
                                    key=lambda i:(ious[i],i),default=None)
                        if index is not None:
                            used.add(index)
                            counts[confidence,"tp"] += 1
                            counts[confidence,"small"] += small[index]
    result = {}
    for label, counts in bins.items():
        predicted = tp = small_tp = 0
        points = []
        for score in sorted({score for score,_ in counts}|{.25},reverse=True):
            predicted += counts[score,"pred"]
            tp += counts[score,"tp"]
            small_tp += counts[score,"small"]
            points.append(dict(conf=score,precision=tp/predicted if predicted else None,
                               recall=tp/totals[label] if totals[label] else None,
                               small_recall=small_tp/small_totals[label] if small_totals[label] else None,
                               small_tp=small_tp,small_refs=small_totals[label],
                               tp=tp,predictions=predicted))
        result[label] = points
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos",nargs="+")
    args = parser.parse_args()
    folder = OUT/"d1_far_crop_all11/ranked"
    audit = json.loads((folder/"operating_point_audit.json").read_text())
    if any(v not in audit for v in args.videos) or len(set(args.videos)) != len(args.videos):
        parser.error("Expected distinct clips with verified ranked outputs")
    baseline = curves(OUT/"campusflow_final_predictions/a0_960_exploratory",args.videos)
    d1 = curves(folder,args.videos)
    result = {label:matched_precision(baseline[label],d1[label]) for label in FOCUS}
    summary = dict(videos=args.videos,scope="Exploratory on viewed test clips. Do not carry thresholds into tuning.",
                   comparison=result)
    payload = json.dumps(summary,indent=2)
    (folder/f"matched_precision_{'_'.join(args.videos)}.json").write_text(payload,encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()

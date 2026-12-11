"""Score frozen CampusFlow operating points and AP from a complete prediction run."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict

import numpy as np

import evaluate_yolo_default_families as benchmark
from analyze_yolo_errors import overlaps
from inventory_campusflow_test import DATA, OUT
from score_reviewed25_sparse import evaluate_class


def box_size(box):
    x,y,u,v=box["xyxy"]
    area=(u-x)*(v-y)
    return "small" if area<32**2 else "medium" if area<96**2 else "large"


def accumulate(reference, predictions, counts):
    counts["pred"]+=len(predictions)
    counts["gt"]+=len(reference)
    for box in reference:
        counts[box_size(box)+"_gt"]+=1
    matrix=overlaps(reference,sorted(predictions,key=lambda d:d["conf"],reverse=True)).T
    used=set()
    for overlaps_row in matrix:
        matches=np.flatnonzero(overlaps_row>=.50)
        idx=max((i for i in matches if i not in used),key=lambda i:(overlaps_row[i],i),default=None)
        if idx is not None:
            used.add(idx)
            counts["tp"]+=1
            counts[box_size(reference[idx])+"_tp"]+=1


def row_from_counts(group,name,x):
    tp,pred,gt=(x[k] for k in ("tp","pred","gt"))
    return dict(group=group,detection_class=name,tp=tp,fp=pred-tp,fn=gt-tp,
                precision=tp/pred if pred else None,recall=tp/gt if gt else None,
                f1=2*tp/(pred+gt) if pred+gt else None,
                **{f"{s}_{k}":x[f"{s}_{k}"] for s in ("small","medium","large") for k in ("gt","tp")},
                **{f"{s}_recall":x[f"{s}_tp"]/x[f"{s}_gt"] if x[f"{s}_gt"] else None for s in ("small","medium","large")})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--diagnostic-conf",type=float)
    args=parser.parse_args()
    if args.diagnostic_conf is not None and not .001 <= args.diagnostic_conf <= 1:
        parser.error("Diagnostic confidence must be between .001 and 1")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",args.run_id):
        raise ValueError("Invalid run ID")
    root=OUT/"campusflow_final_predictions"/args.run_id
    lock=json.loads((OUT/"campusflow_test_lock.json").read_text(encoding="utf-8"))
    timing=json.loads((root/"timing.json").read_text(encoding="utf-8"))
    classes={i:c for i,c in benchmark.CLASSES.items() if c!="bicycle"}
    counts=defaultdict(Counter)
    for video in lock["videos"]:
        vid=video["video"]
        with (DATA/"labels/roi"/f"{vid}.jsonl").open(encoding="utf-8") as gt, (root/f"{vid}.jsonl").open(encoding="utf-8") as pred:
            for a,b in zip(gt,pred,strict=True):
                a,b=json.loads(a),json.loads(b)
                assert a["frame_idx"]==b["frame_idx"] and b["video_id"]==vid
                predictions=b["operating_detections"] if args.diagnostic_conf is None else [
                    d for d in b["detections"] if d["conf"] >= args.diagnostic_conf]
                for name in classes.values():
                    refs=[d for d in a["detections"] if d["class"]==name]
                    boxes=[d for d in predictions if d["class"]==name]
                    accumulate(refs,boxes,counts[vid,name])
        for name in classes.values():
            for group in (video["lighting"],"all"):
                counts[group,name].update(counts[vid,name])
        print("Scored operating points:",vid,flush=True)
    assert sum(counts["all",c]["gt"] for c in classes.values())==lock["label_boxes"]
    rows=[row_from_counts(group,name,x) for (group,name),x in sorted(counts.items())]
    filename="operating_metrics.csv" if args.diagnostic_conf is None else f"diagnostic_conf_{args.diagnostic_conf:g}.csv"
    with (root/filename).open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if args.diagnostic_conf is not None:
        return
    benchmark.DATASET=DATA
    benchmark.CLASSES=classes
    benchmark.evaluate_class=evaluate_class
    slices={group:[v["video"] for v in lock["videos"] if group=="all" or v["lighting"]==group] for group in ("all","day","dark")}
    ap={}
    for group,videos in slices.items():
        print("Scoring AP:",group,flush=True)
        detail=benchmark.evaluate_predictions(args.run_id,root,videos)
        ap[group]={"map50":detail["map50"],"map50_95":detail["map50_95"],
                   "per_class":{c:{"ap50":d["ap50"],"ap50_95":d["ap50_95"]} for c,d in detail["per_class"].items()}}
    (root/"average_precision.json").write_text(json.dumps(ap,indent=2),encoding="utf-8")
    assert sum(t["frames"] for t in timing)==sum(v["frames"] for v in lock["videos"])
    print("Saved operating metrics and AP.")


if __name__=="__main__":
    main()

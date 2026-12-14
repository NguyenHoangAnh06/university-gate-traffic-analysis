"""Test low-score detector observations as updates to existing external tracks."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BOTSORT, BYTETracker

from benchmark_tracking import identity, iou, matches, ratio, score_input, write
from tune_bytetrack_yangon import read_sequences


def replay(data, source, method, floor):
    size, frames, reference = data
    cfg = get_cfg(str(Path(ultralytics.__file__).parent / f"cfg/trackers/{method}.yaml"))
    if method == "botsort":
        cfg.gmc_method, cfg.with_reid = "none", False
    cfg.track_low_thresh = floor
    tracker = (BOTSORT if method=="botsort" else BYTETracker)(cfg)
    regular, recovered = [], []
    for idx,(strong,candidates) in enumerate(zip(frames,source,strict=True)):
        candidates = sorted((b for b in candidates if floor < b["conf"] < cfg.track_high_thresh),
                            key=lambda box: -box["conf"])
        weak = []
        for box in candidates:
            if iou([box], strong+weak).max(initial=0) < .55:
                weak.append(box)
        boxes = strong + weak
        matrix = np.asarray([[*b["xyxy"],b["conf"],0] for b in boxes],dtype=np.float32).reshape(-1,6)
        tracks = tracker.update(Boxes(matrix,size))
        assigned = {int(row[-1]):int(row[4]) for row in tracks}
        if len(assigned)!=len(tracks) or any(not 0<=j<len(boxes) for j in assigned):
            raise ValueError(f"Incorrect detection indices at frame {idx}")
        regular.append([dict(b,track_id=assigned.get(j,-(idx*1000000+j+1))) for j,b in enumerate(strong)])
        recovered.append(regular[-1] + [dict(boxes[j],track_id=i) for j,i in assigned.items() if j>=len(strong)])
    results = {}
    for name,rows in (("state_only",regular),("export_matched_weak",recovered)):
        data, _ = score_input(reference,rows)
        counts = identity(data)
        tp = sum(len(matches(scores,.5)) for scores in data["similarity_scores"])
        predicted = data["num_tracker_dets"]
        reference_count = data["num_gt_dets"]
        results[name] = dict(**counts,**ratio(counts),boxes=sum(map(len,rows)),
                             detection_tp=tp,detection_fp=predicted-tp,detection_fn=reference_count-tp,
                             detection_recall=tp/max(1,reference_count))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    raw = defaultdict(list)
    with args.cache.open(encoding="utf-8") as stream:
        for row in map(json.loads,stream):
            raw[row["frame"].rsplit("_",1)[0]].append(row["raw"])
    out = {}
    for name,data in read_sequences(args.cache,args.dataset).items():
        out[name] = {}
        for method in ("bytetrack","botsort"):
            out[name][method] = {str(floor):replay(data,raw[name],method,floor) for floor in (.25,.15,.10)}
        print(name,flush=True)
    dev = ("Yangon_II_12", "Yangon_II_23")
    holdout = "Yangon_II_34"
    selection = {}
    for method in ("botsort","bytetrack"):
        scores = {}
        for threshold in ("0.25","0.15","0.1"):
            for mode in ("state_only","export_matched_weak"):
                counts = sum((Counter({key:out[clip][method][threshold][mode][key]
                                       for key in ("IDTP","IDFP","IDFN")}) for clip in dev),Counter())
                scores[threshold,mode] = ratio(counts)["IDF1"]
        baseline = ("0.25","state_only")
        best = max(scores,key=lambda key:(scores[key],key==baseline))
        selected = best if scores[best]-scores[baseline]>=.005 else baseline
        selection[method] = dict(best=best,selected=selected,dev_baseline=scores[baseline],
                                 dev_selected=scores[selected],
                                 holdout_baseline=out[holdout][method][baseline[0]][baseline[1]],
                                 holdout_selected=out[holdout][method][selected[0]][selected[1]])
    write(args.output,dict(scope="Yangon external weak-candidate pilot",dev=dev,holdout=holdout,results=out,
                           selection=selection))


if __name__=="__main__":
    main()

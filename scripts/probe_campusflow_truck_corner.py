"""Measure exploratory suppression of recurring truck boxes pinned to image corners."""
import json
from collections import Counter
from itertools import product

import numpy as np
from PIL import Image

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import DATA, OUTPUT, progress
from inventory_campusflow_test import OUT
from probe_campusflow_truck import TRIAL
from score_frozen_campusflow import accumulate, row_from_counts

GUARDS=tuple(product((.60,.70,.80),(20,40)))
PRIMARY=(.70,20)
MIN_SPAN_FRAMES=100
PREFIX="truck_corner."


def corner(box,w,h):
    x,y,u,v=box["xyxy"]
    horizontal=0 if x<=4 else 1 if u>=w-4 else None
    vertical=0 if y<=4 else 1 if v>=h-4 else None
    return None if horizontal is None or vertical is None else (horizontal,vertical)


def candidates(frames,w,h):
    groups={}
    for i,row in enumerate(frames):
        for j,box in enumerate(row):
            key=corner(box,w,h)
            if key is not None:
                groups.setdefault(key,[]).append((i,j,box))
    return groups


def suppressed(groups,rule):
    iou,min_count=rule
    excluded=set()
    for neighbors in groups.values():
        boxes=[b for _,_,b in neighbors]
        indices=np.array([i for i,_,_ in neighbors])
        matrix=overlaps(boxes,boxes)
        for (i,j,_),row in zip(neighbors,matrix,strict=True):
            occurrences=np.unique(indices[row>=iou])
            if len(occurrences)>=min_count and occurrences[-1]-occurrences[0]>=MIN_SPAN_FRAMES:
                excluded.add((i,j))
    return excluded


def main():
    lock=json.loads((OUT/"campusflow_test_lock.json").read_text())["videos"]
    reference={r["video"]:r["candidate"] for r in json.loads(
        (OUTPUT/"truck_threshold_campusflow.json").read_text())["clips"]}
    report=[]
    try:
        for index,clip in enumerate(lock,1):
            name=clip["video"]
            with Image.open(DATA/"frames"/name/"000000.jpg") as image:
                w,h=image.size
            frames=[]
            refs=[]
            with (TRIAL/f"{name}.jsonl").open(encoding="utf8") as a, (
                    DATA/"labels/roi"/f"{name}.jsonl").open(encoding="utf8") as b:
                for i,(x,y) in enumerate(zip(a,b,strict=True)):
                    x,y=json.loads(x),json.loads(y)
                    if x["frame_idx"]!=i or y["frame_idx"]!=i:
                        raise ValueError(f"Invalid frame alignment {name}/{i}")
                    frames.append([b for b in x["detections"] if b["class"]=="truck" and b["conf"]>=.60])
                    refs.append([b for b in y["detections"] if b["class"]=="truck"])
            if len(frames)!=clip["frames"]:
                raise ValueError(f"Incomplete clip {name}")
            grouped=candidates(frames,w,h)
            for rule in (None,*GUARDS):
                excluded=suppressed(grouped,rule) if rule else set()
                totals=Counter()
                for i,(boxes,truth) in enumerate(zip(frames,refs,strict=True)):
                    accumulate(truth,[b for j,b in enumerate(boxes) if (i,j) not in excluded],totals)
                row=row_from_counts(name,"truck",totals)
                if rule is None and any(row[k]!=reference[name][k] for k in ("tp","fp","fn")):
                    raise ValueError(f"Anchor differs {name}")
                report.append(dict(video=name,frames=len(frames),lighting=clip["lighting"],
                                   rule=rule,removed=len(excluded),**row))
            progress("Running recurring corner truck ablation",index,len(lock),PREFIX)
        data=dict(primary_rule=PRIMARY,min_span_frames=MIN_SPAN_FRAMES,rows=report,
                  scope="Exploratory rule motivated by a diagnosed error in the known CampusFlow benchmark.")
        (OUTPUT/"truck_corner_campusflow.json").write_text(json.dumps(data,indent=2),encoding="utf8")
        progress("Complete recurring corner truck ablation",len(lock),len(lock),PREFIX)
    except Exception:
        progress("Recurring truck ablation failed",0,len(lock),PREFIX)
        raise


if __name__=="__main__":
    main()

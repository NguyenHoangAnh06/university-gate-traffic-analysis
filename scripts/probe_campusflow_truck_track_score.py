"""Compare truck track confidence aggregation against independent frame filtering."""
import json
from collections import Counter, defaultdict
from itertools import product

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import DATA, OUTPUT, progress, suppress_by_class
from audit_campusflow_v2_small_tile_recall import external_frames
from inventory_campusflow_test import OUT
from probe_campusflow_truck import TRIAL
from probe_campusflow_truck_corner import PRIMARY, candidates, suppressed
from score_frozen_campusflow import accumulate, row_from_counts

BASE=(0,.60)
RULES=(BASE,*product((.25,.50,.75),( .55,.60,.65,.70,.75)))
PREFIX="truck_track_score."


def tracks(frames):
    active={}
    groups=[]
    for frame,boxes in enumerate(frames):
        ids=[i for i,history in active.items() if frame-history[-1][0]<=2]
        active={i:active[i] for i in ids}
        matrix=overlaps([active[i][-1][2] for i in ids],boxes)
        a,b=linear_sum_assignment(np.where(matrix>=.30,-matrix,1))
        chosen={j:ids[i] for i,j in zip(a,b,strict=True) if matrix[i,j]>=.30}
        for j,box in enumerate(boxes):
            if j not in chosen:
                chosen[j]=len(groups)
                groups.append([])
            idx=chosen[j]
            groups[idx].append((frame,j,box))
            active[idx]=groups[idx]
    return groups


def select_truck_indices(groups, rule, excluded=None):
    weight,floor=rule
    rejected=excluded or set()
    chosen=defaultdict(list)
    for track in groups:
        representative=float(np.median([item[2]["conf"] for item in track]))
        for frame,j,box in track:
            if ((frame,j) not in rejected and
                    (1-weight)*box["conf"]+weight*representative>=floor):
                chosen[frame].append(j)
    return chosen


def score(frames,truth,groups,rule,excluded=None):
    chosen=select_truck_indices(groups,rule,excluded)
    total=Counter()
    for i,ref in enumerate(truth):
        accumulate(ref,[frames[i][j] for j in chosen[i]],total)
    return total


def external():
    seq=defaultdict(dict)
    for g,s in external_frames():
        if g=="bdd_dark":
            continue
        seqname,i=s["frame"].rsplit("_",1)
        det=suppress_by_class([dict(b,**{"class":"truck"}) for b in s["predictions"]
                               if b["label"]=="truck" and b["conf"]>=.25],.55)
        seq[g,seqname][int(i)]=(det,[b for b in s["truth"] if b["label"]=="truck"])
    totals=defaultdict(Counter)
    for (g,_),s in seq.items():
        timeline=list(range(min(s),max(s)+1,4))
        frames,refs=zip(*(s.get(i,([],[])) for i in timeline))
        linked=tracks(frames)
        for rule in RULES:
            totals[g,rule].update(score(frames,refs,linked,rule))
    groups=sorted({g for g,_ in totals})
    def select(held=None):
        return max(RULES,key=lambda r:row_from_counts("dev","truck",
                   sum((totals[g,r] for g in groups if g!=held),Counter()))["f1"] or 0)
    folds=[]
    for g in groups:
        r=select(g)
        folds.append(dict(group=g,rule=r,baseline=row_from_counts(g,"truck",totals[g,BASE]),
                          candidate=row_from_counts(g,"truck",totals[g,r])))
    result=dict(selected=select(),folds=folds,rows=[dict(row_from_counts(g,"truck",c),rule=r)
                                                  for (g,r),c in totals.items()])
    (OUTPUT/"truck_track_score_dev.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    return result["selected"]


def campus(rule):
    lock=json.loads((OUT/"campusflow_test_lock.json").read_text())["videos"]
    archive=json.loads((OUTPUT/"truck_threshold_campusflow.json").read_text())
    expected={r["video"]:r["candidate"] for r in archive["clips"]}
    rows=[]
    for i,v in enumerate(lock,1):
        name=v["video"]
        with Image.open(DATA/"frames"/name/"000000.jpg") as im:
            w,h=im.size
        frames,truth=[],[]
        with (TRIAL/f"{name}.jsonl").open(encoding="utf8") as a,(
             DATA/"labels/roi"/f"{name}.jsonl").open(encoding="utf8") as b:
            for j,(x,y) in enumerate(zip(a,b,strict=True)):
                x,y=json.loads(x),json.loads(y)
                if x["frame_idx"]!=j or y["frame_idx"]!=j:
                    raise ValueError(f"Frame mismatch {name}/{j}")
                frames.append([z for z in x["detections"] if z["class"]=="truck" and z["conf"]>=.25])
                truth.append([z for z in y["detections"] if z["class"]=="truck"])
        if len(frames)!=v["frames"]:raise ValueError(f"Incomplete {name}")
        linked=tracks(frames)
        corner=suppressed(candidates(frames,w,h),PRIMARY)
        cases=(("baseline",BASE,None),("same_floor",(0,rule[1]),None),
               ("corner_only",BASE,corner),("corner_same_floor",(0,rule[1]),corner),
               ("track",rule,None),("corner_and_track",rule,corner))
        for tag,r,excluded in cases:
            counts=score(frames,truth,linked,r,excluded)
            s=row_from_counts(name,"truck",counts)
            if tag=="baseline" and any(s[k]!=expected[name][k] for k in ("tp","fp","fn")):
                raise ValueError(f"Anchor mismatch {name}")
            rows.append(dict(video=name,frames=len(frames),variant=tag,**s))
        progress("Testing frozen track-score rule on CampusFlow",i,len(lock),PREFIX)
    (OUTPUT/"truck_track_score_campusflow.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    progress("Complete truck track-score audit",len(lock),len(lock),PREFIX)


if __name__=="__main__":
    campus(external())

"""Score trajectory-based car/truck class votes on external sequences."""
import json
from collections import Counter, defaultdict
from itertools import product

from audit_campusflow_v2_baseline import DATA, OUTPUT, progress, suppress_by_class
from audit_campusflow_v2_small_tile_recall import external_frames
from inventory_campusflow_test import OUT
from probe_campusflow_truck import TRIAL
from probe_campusflow_truck_track_score import tracks
from score_frozen_campusflow import accumulate, row_from_counts

ANCHOR=("anchor",1.,99)
POLICIES=(ANCHOR,*product(("promote","demote","both"),(.65,.80,.90),(2,3)))
PREFIX="truck_track_class."


def variants(frames,groups,rule):
    mode,minimum,minimum_count=rule
    result=defaultdict(list)
    for group in groups:
        tally=Counter()
        count=Counter()
        for _,_,b in group:
            if b["conf"]>=.60:
                tally[b["class"]]+=b["conf"]
                count[b["class"]]+=1
        total=sum(tally.values())
        for frame,_,b in group:
            label=b["class"]
            if label=="car" and mode in ("promote","both") and total and count["truck"]>=minimum_count and tally["truck"]/total>=minimum:
                label="truck"
            elif label=="truck" and mode in ("demote","both") and total and count["car"]>=minimum_count and tally["car"]/total>=minimum:
                label="car"
            if (label=="truck" and b["conf"]<.60 and b["class"]==label):
                continue
            result[frame].append(dict(b,**{"class":label}))
    return [suppress_by_class(result[i],.55) for i in range(len(frames))]


def main():
    seq=defaultdict(dict)
    for group,s in external_frames():
        if group=="bdd_dark":
            continue
        camera,step=s["frame"].rsplit("_",1)
        boxes=suppress_by_class([dict(b,**{"class":b["label"]}) for b in s["predictions"]
                                 if b["label"] in ("car","truck") and
                                 b["conf"]>=(.10 if b["label"]=="car" else .25)],.55)
        seq[group,camera][int(step)]=(boxes,s["truth"])
    totals=defaultdict(Counter)
    for i,((group,_),data) in enumerate(seq.items(),1):
        idx=range(min(data),max(data)+1,4)
        frames,truth=zip(*(data.get(i,([],[])) for i in idx),strict=True)
        groups=tracks(frames)
        for rule in POLICIES:
            output=variants(frames,groups,rule)
            for gt,boxes in zip(truth,output,strict=True):
                for label in ("truck","car"):
                    accumulate([b for b in gt if b["label"]==label],
                               [b for b in boxes if b["class"]==label],totals[group,rule,label])
        if i%10==0:
            progress("Testing vehicle track labels on external clips",i,len(seq),PREFIX,
                     "TRUCK_TRACK_CLASS_PROGRESS.md")
    cameras=sorted({g for g,_,_ in totals})
    def choose(held=None):
        def scores(r):
            return tuple(row_from_counts("dev",label,sum(
                (totals[g,r,label] for g in cameras if g!=held),Counter()))["f1"] or 0
                         for label in ("truck","car"))
        return max(POLICIES,key=scores)
    folds=[]
    for g in cameras:
        rule=choose(g)
        folds.append(dict(group=g,rule=rule,metrics={
            label:dict(baseline=row_from_counts(g,label,totals[g,ANCHOR,label]),
                       candidate=row_from_counts(g,label,totals[g,rule,label]))
            for label in ("truck","car")}))
    (OUTPUT/"truck_track_class_dev.json").write_text(json.dumps(dict(
        chosen=choose(),folds=folds,rows=[dict(row_from_counts(g,l,c),rule=r)
                                        for (g,r,l),c in totals.items()]),indent=2),encoding="utf8")
    progress("Complete vehicle track-label check",len(seq),len(seq),PREFIX,"TRUCK_TRACK_CLASS_PROGRESS.md")


def campus(rule):
    lock=json.loads((OUT/"campusflow_test_lock.json").read_text())["videos"]
    old={r["video"]:r["candidate"] for r in json.loads(
        (OUTPUT/"truck_threshold_campusflow.json").read_text())["clips"]}
    rows=[]
    for index,clip in enumerate(lock,1):
        name=clip["video"]
        frames,truth=[],[]
        with (TRIAL/f"{name}.jsonl").open(encoding="utf8") as a,(
                DATA/"labels/roi"/f"{name}.jsonl").open(encoding="utf8") as b:
            for i,(x,y) in enumerate(zip(a,b,strict=True)):
                x,y=json.loads(x),json.loads(y)
                if x["frame_idx"]!=i or y["frame_idx"]!=i:
                    raise ValueError(f"Frame mismatch {name}/{i}")
                frames.append([z for z in x["detections"] if z["class"] in ("car","truck")])
                truth.append([z for z in y["detections"] if z["class"] in ("car","truck")])
        if len(frames)!=clip["frames"]:
            raise ValueError(f"Incomplete clip {name}")
        groups=tracks(frames)
        for mode,r in (("baseline",ANCHOR),("vote",rule)):
            actual=variants(frames,groups,r)
            totals=defaultdict(Counter)
            for refs,boxes in zip(truth,actual,strict=True):
                for label in ("car","truck"):
                    accumulate([b for b in refs if b["class"]==label],
                               [b for b in boxes if b["class"]==label],totals[label])
            for label,c in totals.items():
                row=row_from_counts(name,label,c)
                if mode=="baseline" and label=="truck" and any(row[k]!=old[name][k] for k in ("tp","fp","fn")):
                    raise ValueError(f"Anchor differs {name}")
                rows.append(dict(video=name,mode=mode,**row))
        progress("Testing frozen vehicle track rule on CampusFlow",index,len(lock),PREFIX,
                 "TRUCK_TRACK_CLASS_PROGRESS.md")
    (OUTPUT/"truck_track_class_campusflow.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    progress("Complete paired vehicle track rule",len(lock),len(lock),PREFIX,"TRUCK_TRACK_CLASS_PROGRESS.md")


if __name__=="__main__":
    import sys
    if "--campusflow" in sys.argv:
        campus(json.loads((OUTPUT/"truck_track_class_dev.json").read_text())["chosen"])
    else:
        main()

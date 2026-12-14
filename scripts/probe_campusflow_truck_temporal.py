"""Evaluate temporal support for YOLO truck boxes on sequence-held-out dev."""
import json
from collections import Counter, defaultdict
from itertools import product

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import DATA, OUTPUT, progress, suppress_by_class
from audit_campusflow_v2_small_tile_recall import external_frames
from inventory_campusflow_test import OUT
from probe_campusflow_truck import TRIAL
from score_frozen_campusflow import accumulate, row_from_counts

RULES = (("anchor",.60,0), *product(("rescue","verify","both"),(.45,.60),(1,2)))


def evidence(boxes, neighbors):
    track = [b for b in boxes if b["class"]=="truck"]
    support = []
    for neigh in neighbors:
        trucks = [b for b in neigh if b["class"]=="truck" and b["conf"]>=.60]
        rivals = [b for b in neigh if b["class"] in ("car","bus") and b["conf"]>=.45]
        support.append((overlaps(track,trucks).max(axis=1,initial=0),
                        overlaps(track,rivals).max(axis=1,initial=0)))
    return track, support


def select(trucks,support,rule):
    mode,iou,votes = rule
    result=[]
    for i,b in enumerate(trucks):
        strong=b["conf"]>=.60
        good=sum(t[i]>=iou for t,_ in support)
        rival=sum(r[i]>=iou and t[i]<iou for t,r in support)
        if strong and (mode not in ("verify","both") or good>0 or rival<votes):
            result.append(b)
        if not strong and mode in ("rescue","both") and good>=votes and rival==0:
            result.append(b)
    return result


def external():
    seq=defaultdict(dict)
    for group,s in external_frames():
        if group=="bdd_dark":
            continue
        key,index=s["frame"].rsplit("_",1)
        index=int(index)
        boxes=suppress_by_class([dict(b, **{"class":b["label"]}) for b in s["predictions"]
                                 if b["label"] in ("truck","car","bus") and b["conf"]>=.25],.55)
        seq[group,key][index]=(boxes,[b for b in s["truth"] if b["label"]=="truck"])
    totals=defaultdict(Counter)
    for (g,_),frames in seq.items():
        for i,(boxes,refs) in frames.items():
            near=[frames[j][0] for j in (i-4,i+4) if j in frames]
            trucks,support=evidence(boxes,near)
            for rule in RULES:
                accumulate(refs,select(trucks,support,rule),totals[g,rule])
    groups=sorted({g for g,_ in totals})
    def choose(held=None):
        return max(RULES,key=lambda rule:row_from_counts("dev","truck",
                   sum((totals[g,rule] for g in groups if g!=held),Counter()))["f1"] or 0)
    folds=[]
    for g in groups:
        rule=choose(g)
        folds.append(dict(group=g,rule=rule,anchor=row_from_counts(g,"truck",totals[g,RULES[0]]),
                          variant=row_from_counts(g,"truck",totals[g,rule])))
    return dict(selected=choose(), folds=folds, curves=[
        dict(row_from_counts(g,"truck",totals[g,rule]),rule=rule) for g in groups for rule in RULES])


def campus(rule):
    lock=json.loads((OUT/"campusflow_test_lock.json").read_text())["videos"]
    previous=json.loads((OUTPUT/"truck_threshold_campusflow.json").read_text())
    expected={r["video"]:r["candidate"] for r in previous["clips"]}
    result=[]
    for i,v in enumerate(lock,1):
        name=v["video"]
        counters=defaultdict(Counter)
        with (TRIAL/f"{name}.jsonl").open(encoding="utf8") as p:
            boxes=[json.loads(line) for line in p]
        if len(boxes)!=v["frames"]:
            raise ValueError(f"Incomplete predictions: {name}")
        with (DATA/"labels/roi"/f"{name}.jsonl").open(encoding="utf8") as p:
            for j,(line,frame) in enumerate(zip(p,boxes,strict=True)):
                ref=json.loads(line)
                if ref["frame_idx"]!=j or frame["frame_idx"]!=j:
                    raise ValueError(f"Frame mismatch: {name}/{j}")
                refs=[b for b in ref["detections"] if b["class"]=="truck"]
                near=[boxes[k]["detections"] for k in (j-1,j+1) if 0<=k<len(boxes)]
                trucks,support=evidence(frame["detections"],near)
                for tag,r in (("anchor",RULES[0]),("variant",rule)):
                    accumulate(refs,select(trucks,support,r),counters[tag])
        scores={k:row_from_counts(name,"truck",counters[k]) for k in ("anchor","variant")}
        if any(scores["anchor"][k]!=expected[name][k] for k in ("tp","fn","fp")):
            raise ValueError(f"Anchor scoring mismatch: {name}")
        result.append(dict(video=name,frames=len(boxes),lighting=v["lighting"],**scores))
        progress("Running locked temporal truck comparison",i,len(lock),"truck_temporal.")
    return result


def main():
    dev=external()
    (OUTPUT/"truck_temporal_frozen.json").write_text(json.dumps(dev,indent=2),encoding="utf8")
    held=campus(dev["selected"])
    (OUTPUT/"truck_temporal_campusflow.json").write_text(json.dumps(held,indent=2),encoding="utf8")
    progress("Complete temporal truck comparison",11,11,"truck_temporal.")


if __name__ == "__main__":
    main()

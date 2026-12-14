"""Evaluate bidirectional car/truck relabeling with a frozen external visual verifier."""
import json
from collections import Counter, defaultdict
from itertools import product

import joblib
import torch
from torchvision.models import ResNet18_Weights, resnet18

from audit_campusflow_v2_baseline import OUTPUT, progress, suppress_by_class
from audit_campusflow_v2_small_tile_recall import external_frames
from probe_campusflow_v2_small_tiles import sources
from probe_campusflow_truck_visual import crop, encode, image_at
from score_frozen_campusflow import accumulate, row_from_counts

POLICIES=tuple(product((None,.80,.90,.95,.98),(None,.10,.20,.30)))
ANCHOR=(None,None)
PREFIX="truck_relabel."


def apply_rule(boxes, rule):
    promote,demote=rule
    changed=[]
    for b in boxes:
        label=b["class"]
        score=b["truck_probability"]
        if label=="truck":
            if b["conf"]<.60:
                continue
            new="car" if demote is not None and score<=demote else label
            confidence=b["conf"] if new==label else 1-score
        else:
            new="truck" if promote is not None and score>=promote else label
            confidence=b["conf"] if new==label else score
        changed.append(dict(b, **{"class":new,"conf":confidence}))
    return suppress_by_class(changed,.55)


def main():
    done=0
    try:
        model=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc=torch.nn.Identity()
        model=model.eval().cuda()
        head=joblib.load(OUTPUT/"truck_visual_resnet18.joblib")
        first,other,dark=sources()
        totals=defaultdict(Counter)
        with (OUTPUT/"truck_relabel_dev_cache.jsonl").open("w",encoding="utf8") as out:
            for done,(group,s) in enumerate(external_frames(),1):
                frame=s["frame"]
                pred=suppress_by_class([dict(b,**{"class":b["label"]}) for b in s["predictions"]
                                        if b["label"] in ("car","truck")
                                        and b["conf"] >= (.10 if b["label"]=="car" else .60)],.55)
                if pred:
                    path=first[frame] if group=="location_1" else dark[frame] if group=="bdd_dark" else other[group,frame]
                    image=image_at(path)
                    embed=encode(model,[crop(image,b["xyxy"]) for b in pred])
                    for b,p in zip(pred,head.predict_proba(embed)[:,1],strict=True):
                        b["truck_probability"]=float(p)
                out.write(json.dumps(dict(group=group,frame=frame,detections=pred))+"\n")
                refs={label:[b for b in s["truth"] if b["label"]==label] for label in ("car","truck")}
                for rule in POLICIES:
                    adjusted=apply_rule(pred,rule)
                    for label,truth in refs.items():
                        accumulate(truth,[b for b in adjusted if b["class"]==label],totals[group,rule,label])
                if done%80==0:
                    out.flush()
                    progress("Evaluating car and truck relabeling",done,1448,PREFIX)
        if done!=1448:raise ValueError("Unexpected dev coverage")
        groups=sorted({g for g,_,_ in totals})
        def choose(held=None):
            def score(rule):
                c=[sum((totals[g,rule,label] for g in groups if g!=held),Counter()) for label in ("truck","car")]
                return tuple(row_from_counts("select","vehicle",x)["f1"] or 0 for x in c)
            return max(POLICIES,key=score)
        folds=[]
        for group in groups:
            rule=choose(group)
            folds.append(dict(group=group,rule=rule,metrics={
                label:dict(anchor=row_from_counts(group,label,totals[group,ANCHOR,label]),
                           vehicle_relabel=row_from_counts(group,label,totals[group,rule,label]))
                for label in ("truck","car")}))
        report=dict(frames=done,selected=choose(),folds=folds,rows=[
            dict(row_from_counts(g,l,c),rule=r) for (g,r,l),c in totals.items()])
        (OUTPUT/"truck_relabel_dev_results.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        progress("Complete car and truck relabeling",done,1448,PREFIX)
    except Exception:
        progress("Car and truck relabeling failed",done,1448,PREFIX)
        raise


if __name__=="__main__":
    main()

"""Cross-validate a truck-only confidence rescoring model using external cameras."""
import json
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import OUTPUT, progress, suppress_by_class
from audit_campusflow_v2_small_tile_recall import external_frames
from probe_campusflow_v2_calibration import fit
from probe_campusflow_v2_small_tiles import sources
from score_frozen_campusflow import accumulate, row_from_counts

THRESHOLDS = (.20,.30,.40,.50,.60,.70,.80,.90)
PROXY = "truck"


def sample(truth, trucks, rivals, width, height):
    pos = overlaps(trucks,truth)
    rival_iou = overlaps(trucks,rivals)
    scores = np.array([b["conf"] for b in rivals])
    used = set()
    x,y = [],[]
    for j,b in enumerate(trucks):
        x1,y1,x2,y2=b["xyxy"]
        w,h=max(x2-x1,1),max(y2-y1,1)
        cover = rival_iou[j] >= .35
        x.append([b["conf"], w/width, h/height, np.log(w/h),
                  (x1+x2)/(2*width), (y1+y2)/(2*height),
                  rival_iou[j].max(initial=0),scores[cover].max(initial=0)])
        idx=max((i for i in np.flatnonzero(pos[j]>=.50) if i not in used),
                key=lambda i:(pos[j,i],i),default=None)
        y.append(idx is not None)
        if idx is not None:
            used.add(idx)
    return truth,trucks,np.asarray(x).reshape(-1,8),y


def load():
    first,other,dark=sources()
    frames=defaultdict(list)
    for i,(g,s) in enumerate(external_frames(),1):
        f=s["frame"]
        path=first[f] if g=="location_1" else dark[f] if g=="bdd_dark" else other[g,f]
        with Image.open(path) as im:
            width,height=im.size
        truth=[b for b in s["truth"] if b["label"]=="truck"]
        pred=suppress_by_class([dict(b,**{"class":b["label"]}) for b in s["predictions"]
                                if b["label"] in ("truck","car","bus") and
                                b["conf"] >= (.10 if b["label"]=="car" else .25)],.55)
        frames[g,PROXY].append(sample(truth,[b for b in pred if b["class"]=="truck"],
                                      [b for b in pred if b["class"]!="truck"],width,height))
        if i%200==0:progress("Building truck shape and competitor features",i,1448,"truck_learned.")
    if i!=1448:raise ValueError("Unexpected external support")
    return frames


def score(rows,model):
    totals={t:Counter() for t in (None,*THRESHOLDS)}
    data=np.concatenate([r[2] for r in rows])
    probs=model.predict_proba(data)[:,1] if model is not None and len(data) else np.zeros(len(data))
    offset=0
    for truth,trucks,feat,_ in rows:
        p=probs[offset:offset+len(feat)]
        offset+=len(feat)
        for t,c in totals.items():
            kept=([b for b in trucks if b["conf"]>=.60] if t is None or model is None
                  else [b for b,prob in zip(trucks,p,strict=True) if prob>=t])
            accumulate(truth,kept,c)
    return totals


def main():
    frames=load()
    groups=sorted({g for g,_ in frames})
    folds=[]
    for i,test in enumerate(groups,1):
        train=[g for g in groups if g!=test]
        for method in ("logistic","histogram"):
            inner=defaultdict(Counter)
            for val in train:
                model=fit(frames,[g for g in train if g!=val],PROXY,method)
                for t,c in score(frames[val,PROXY],model).items():
                    inner[t].update(c)
            t=max(inner,key=lambda z:row_from_counts("inner",PROXY,inner[z])["f1"] or 0)
            model=fit(frames,train,PROXY,method)
            held=score(frames[test,PROXY],model)
            folds.append(dict(group=test,method=method,selection=t,trained=model is not None,
                              baseline=row_from_counts(test,PROXY,held[None]),
                              candidate=row_from_counts(test,PROXY,held[t])))
        progress("Completed truck classifier held-out groups",i,len(groups),"truck_learned.")
    (OUTPUT/"truck_learned_dev.json").write_text(json.dumps(folds,indent=2),encoding="utf8")


if __name__=="__main__":
    main()

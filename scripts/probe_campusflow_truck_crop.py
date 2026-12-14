"""Measure additive truck-only crops against the saved external YOLO26x anchor."""
import json
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import OUTPUT, ROOT, progress, suppress_by_class
from audit_campusflow_v2_small_tile_recall import external_frames
from pilot_d1_far_crops import crops
from predict_frozen_campusflow import sha256
from probe_campusflow_v2_small_tiles import sources
from score_frozen_campusflow import accumulate, row_from_counts

RULES=(None,.25,.40,.50,.60,.70,.80,.90)


def detections(model,image,truck_id):
    tiles=list(crops(image,band=(.20,.75)))
    results=model.predict([x[-1] for x in tiles],imgsz=960,classes=[truck_id],
                          conf=.2499,iou=.70,max_det=300,device=0,verbose=False)
    boxes=[]
    for (l,t,r,b,_),result in zip(tiles,results,strict=True):
        for x,y,u,v,c,_ in result.boxes.data.cpu().tolist():
            if (l and x<5) or (r<image.shape[1] and u>r-l-5) or y<5 or v>b-t-5:
                continue
            boxes.append(dict(xyxy=[x+l,y+t,u+l,v+t],conf=c,**{"class":"truck"}))
    return suppress_by_class(boxes,.45)


def main():
    started=time.perf_counter()
    weight=ROOT.parents[3]/"yolo26x.pt"
    frozen=json.loads((ROOT/"campusflow_next/source_transfer/run/frozen_config.json").read_text())
    if sha256(weight)!=frozen["weights_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    model=YOLO(str(weight))
    truck_id=next(i for i,name in model.names.items() if name=="truck")
    first,other,dark=sources()
    counts=defaultdict(Counter)
    done=0
    try:
        with (OUTPUT/"truck_crop_dev_candidates.jsonl").open("w",encoding="utf8") as output:
            for done,(g,s) in enumerate(external_frames(),1):
                f=s["frame"]
                path=first[f] if g=="location_1" else dark[f] if g=="bdd_dark" else other[g,f]
                image=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Cannot read {path}")
                extra=detections(model,image,truck_id)
                output.write(json.dumps(dict(group=g,frame=f,detections=extra))+"\n")
                truth=[b for b in s["truth"] if b["label"]=="truck"]
                anchor=suppress_by_class([dict(b,**{"class":"truck"}) for b in s["predictions"]
                                          if b["label"]=="truck" and b["conf"]>=.60],.55)
                mask=overlaps(extra,anchor).max(axis=1,initial=0)<.45
                for rule in RULES:
                    supplement=([dict(b,conf=b["conf"]-1) for b,ok in zip(extra,mask,strict=True)
                                 if ok and b["conf"]>=rule] if rule is not None else [])
                    accumulate(truth,anchor+supplement,counts[g,rule])
                if done%20==0:
                    output.flush()
                    fps=done/(time.perf_counter()-started)
                    progress(f"Running truck crop GPU at {fps:.2f} FPS",done,1448,"truck_crop.")
        if done!=1448:
            raise ValueError(f"Unexpected frame coverage {done}")
        groups=sorted({g for g,_ in counts})
        def pick(held=None):
            def f(rule):
                c=sum((counts[g,rule] for g in groups if g!=held),Counter())
                return row_from_counts("dev","truck",c)["f1"] or 0
            return max(RULES,key=f)
        folds=[]
        for g in groups:
            t=pick(g)
            folds.append(dict(group=g,threshold=t,baseline=row_from_counts(g,"truck",counts[g,None]),
                              candidate=row_from_counts(g,"truck",counts[g,t])))
        report=dict(frames=done,elapsed=time.perf_counter()-started,selected=pick(),folds=folds,
                    rows=[dict(row_from_counts(g,"truck",counts[g,t]),threshold=t) for g in groups for t in RULES])
        (OUTPUT/"truck_crop_dev_results.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        progress("Complete truck crop GPU",done,1448,"truck_crop.")
    except Exception:
        progress("Truck crop GPU failed",done,1448,"truck_crop.")
        raise


if __name__=="__main__":
    main()

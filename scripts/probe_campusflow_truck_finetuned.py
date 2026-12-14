"""Evaluate the BDD/VisDrone truck challenger and fusion on matched external frames."""
import json
from collections import Counter, defaultdict
from itertools import islice, product

from ultralytics import YOLO

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import OUTPUT, progress, suppress_by_class
from audit_campusflow_v2_small_tile_recall import external_frames
from predict_frozen_campusflow import sha256
from probe_campusflow_v2_small_tiles import sources
from score_frozen_campusflow import accumulate, row_from_counts

RUN=OUTPUT/"truck_finetune"
ANCHOR=("anchor",.60)
RULES=(ANCHOR,*product(("specialist","add"),(.10,.20,.30,.40,.50,.60,.70,.80,.90)))


def main():
    ckpt=RUN/"training/weights/best.pt"
    model=YOLO(str(ckpt))
    truck_id=next(i for i,n in model.names.items() if n=="truck")
    first,other,dark=sources()
    frames=iter(external_frames())
    counts=defaultdict(Counter)
    done=0
    with (RUN/"dev_candidates.jsonl").open("w",encoding="utf8") as out:
        while batch:=list(islice(frames,4)):
            images=[]
            for g,s in batch:
                f=s["frame"]
                images.append(first[f] if g=="location_1" else dark[f] if g=="bdd_dark" else other[g,f])
            predictions=model.predict(images,classes=[truck_id],imgsz=960,conf=.09999,max_det=300,
                                      iou=.70,device=0,verbose=False)
            for (group,s),p,result in zip(batch,images,predictions,strict=True):
                if p.replace("\\","/").rsplit("/",1)[-1] != result.path.replace("\\","/").rsplit("/",1)[-1]:
                    raise ValueError("Mismatched inference batch")
                refs=[b for b in s["truth"] if b["label"]=="truck"]
                anchor=suppress_by_class([dict(b,**{"class":"truck"}) for b in s["predictions"]
                                          if b["label"]=="truck" and b["conf"]>=.60],.55)
                specialist=suppress_by_class([
                    dict(xyxy=[x,y,u,v],conf=c,**{"class":"truck"})
                    for x,y,u,v,c,_ in result.boxes.data.cpu().tolist()],.55)
                mask=overlaps(specialist,anchor).max(axis=1,initial=0)<.45
                out.write(json.dumps(dict(group=group,frame=s["frame"],detections=specialist))+"\n")
                for rule in RULES:
                    mode,t=rule
                    if mode=="anchor":
                        pred=anchor
                    elif mode=="specialist":
                        pred=[b for b in specialist if b["conf"]>=t]
                    else:
                        pred=anchor+[dict(b,conf=b["conf"]-1) for b,ok in zip(specialist,mask,strict=True)
                                     if ok and b["conf"]>=t]
                    accumulate(refs,pred,counts[group,rule])
                done+=1
                if done%40==0:
                    out.flush()
                    progress("Evaluating truck fine-tune on external dev",done,1448,"dev.", "TRUCK_FINE_DEV_PROGRESS.md")
    if done!=1448:raise ValueError("Unexpected dev frame coverage")
    groups=sorted({g for g,_ in counts})
    def choose(held=None):
        return max(RULES,key=lambda r:row_from_counts("dev","truck",
                   sum((counts[g,r] for g in groups if g!=held),Counter()))["f1"] or 0)
    folds=[]
    for group in groups:
        rule=choose(group)
        folds.append(dict(group=group,rule=rule,
                          baseline=row_from_counts(group,"truck",counts[group,ANCHOR]),
                          candidate=row_from_counts(group,"truck",counts[group,rule])))
    (RUN/"dev_results.json").write_text(json.dumps(dict(frames=done,weight_sha256=sha256(ckpt),
        selected=choose(),folds=folds,rows=[dict(row_from_counts(g,"truck",c),rule=r)
                     for (g,r),c in counts.items()]),indent=2),encoding="utf8")
    progress("Complete truck fine-tune external dev",done,1448,"dev.","TRUCK_FINE_DEV_PROGRESS.md")


if __name__=="__main__":
    main()

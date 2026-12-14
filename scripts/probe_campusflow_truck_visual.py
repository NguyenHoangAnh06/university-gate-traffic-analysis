"""Fit a visual truck verifier on BDD100K and evaluate on external detector caches."""
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torchvision.models import ResNet18_Weights, resnet18

from audit_campusflow_v2_baseline import OUTPUT, progress, suppress_by_class
from audit_campusflow_v2_small_tile_recall import external_frames
from probe_campusflow_v2_small_tiles import sources
from score_frozen_campusflow import accumulate, row_from_counts

BDD=Path(os.environ["LOCALAPPDATA"])/"CampusFlowMOT/bdd100k/pilot_4096_512"
RULES=(None,(.25,.65),(.25,.80),(.40,.55),(.40,.70),(.60,.35),(.60,.50),(.60,.65))
PREFIX="truck_visual."


def crops_from_bdd(split,neg_per_class):
    labels={2:[],3:[],4:[]}
    for p in sorted((BDD/"labels"/split).glob("*.txt")):
        path=(BDD/"images"/split/p.name).with_suffix(".jpg")
        for line in p.read_text().splitlines():
            cat,x,y,w,h=map(float,line.split())
            if cat in labels:
                labels[cat].append((path,(x-w/2,y-h/2,x+w/2,y+h/2),int(cat==4)))
    rng=random.Random(42)
    rows=[]
    for cat,pool in labels.items():
        rows.extend(pool if cat==4 else rng.sample(pool,min(len(pool),neg_per_class)))
    if not labels[4] or not labels[2]:
        raise ValueError("BDD crop classes are missing")
    return sorted(rows,key=lambda r:r[0])


def crop(image,box):
    h,w=image.shape[:2]
    x,y,u,v=box
    pad_x,pad_y=.08*(u-x),.08*(v-y)
    l,t=max(0,int(x-pad_x)),max(0,int(y-pad_y))
    r,b=min(w,int(np.ceil(u+pad_x))),min(h,int(np.ceil(v+pad_y)))
    if r<=l or b<=t:
        raise ValueError(f"Invalid vehicle crop {box}")
    region=image[t:b,l:r]
    ratio=144/max(region.shape[:2])
    target=tuple(max(1,round(dim*ratio)) for dim in region.shape[:2])
    resized=cv2.resize(region,target[::-1],interpolation=cv2.INTER_LINEAR)
    canvas=np.full((160,160,3),114,dtype=np.uint8)
    i,j=(160-target[0])//2,(160-target[1])//2
    canvas[i:i+target[0],j:j+target[1]]=resized[:,:,::-1]
    return canvas


def image_at(path):
    img=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Missing image {path}")
    return img


@torch.inference_mode()
def encode(model,pixels):
    if not pixels:
        return np.empty((0,512),dtype=np.float32)
    inp=torch.from_numpy(np.stack(pixels)).permute(0,3,1,2).to("cuda",dtype=torch.float32)/255
    mean=inp.new_tensor((.485,.456,.406))[None,:,None,None]
    std=inp.new_tensor((.229,.224,.225))[None,:,None,None]
    return model((inp-mean)/std).cpu().numpy()


def embed_bdd(model,split,rows):
    features=[]
    batch=[]
    last=None
    count=0
    for path,xyxy,_ in rows:
        if path!=last:
            img=image_at(path)
            last=path
        h,w=img.shape[:2]
        batch.append(crop(img,[v*k for v,k in zip(xyxy,(w,h,w,h),strict=True)]))
        count+=1
        if len(batch)==64:
            features.append(encode(model,batch))
            batch=[]
            if count%256==0:
                progress(f"Embedding BDD {split} vehicle crops",count,len(rows),PREFIX)
    if batch:features.append(encode(model,batch))
    return np.concatenate(features),np.asarray([y for _,_,y in rows])


def dev(model,clf):
    paths0,paths1,paths2=sources()
    scores=defaultdict(Counter)
    done=0
    out=OUTPUT/"truck_visual_dev_predictions.jsonl"
    with out.open("w",encoding="utf8") as stream:
        for done,(g,s) in enumerate(external_frames(),1):
            name=s["frame"]
            truth=[b for b in s["truth"] if b["label"]=="truck"]
            points=suppress_by_class([dict(b,**{"class":"truck"}) for b in s["predictions"]
                                       if b["label"]=="truck" and b["conf"]>=.25],.55)
            if points:
                path=paths0[name] if g=="location_1" else paths2[name] if g=="bdd_dark" else paths1[g,name]
                image=image_at(path)
                f=encode(model,[crop(image,b["xyxy"]) for b in points])
                probability=clf.predict_proba(f)[:,1]
            else:
                probability=[]
            stream.write(json.dumps(dict(group=g,frame=name,truth=truth,detections=[
                dict(b,truck_probability=float(p)) for b,p in zip(points,probability,strict=True)]))+"\n")
            for rule in RULES:
                pred=([b for b in points if b["conf"]>=.60] if rule is None else
                      [b for b,p in zip(points,probability,strict=True) if b["conf"]>=rule[0] and p>=rule[1]])
                accumulate(truth,pred,scores[g,rule])
            if done%80==0:
                stream.flush()
                progress("Scoring visual truck verifier on external dev",done,1448,PREFIX)
    if done!=1448:raise ValueError("Incomplete dev replay")
    return scores


def main():
    import joblib
    try:
        model=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc=torch.nn.Identity()
        model=model.eval().cuda()
        train=crops_from_bdd("train",3500)
        val=crops_from_bdd("val",700)
        x,y=embed_bdd(model,"train",train)
        clf=LogisticRegression(max_iter=400).fit(x,y)
        u,v=embed_bdd(model,"val",val)
        classification=dict(train=len(y),validation=len(v),train_trucks=int(y.sum()),
                            validation_trucks=int(v.sum()),val_accuracy=clf.score(u,v))
        joblib.dump(clf,OUTPUT/"truck_visual_resnet18.joblib")
        scores=dev(model,clf)
        groups=sorted({g for g,_ in scores})
        def choose(held=None):
            return max(RULES,key=lambda r:row_from_counts("training","truck",
                       sum((scores[g,r] for g in groups if g!=held),Counter()))["f1"] or 0)
        folds=[]
        for g in groups:
            r=choose(g)
            folds.append(dict(group=g,rule=r,baseline=row_from_counts(g,"truck",scores[g,None]),
                              candidate=row_from_counts(g,"truck",scores[g,r])))
        report=dict(classifier=classification,selected=choose(),folds=folds,
                    rows=[dict(row_from_counts(g,"truck",c),rule=r) for (g,r),c in scores.items()])
        (OUTPUT/"truck_visual_dev_results.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        progress("Complete truck visual verifier",1448,1448,PREFIX)
    except Exception:
        progress("Truck visual verifier failed. See stderr",0,0,PREFIX)
        raise


if __name__=="__main__":
    main()

"""Compare resolution and tiling for small-object detections on NEU_001."""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
import torch

import evaluate_yolo_default_families as bench
from analyze_yolo_errors import overlaps
from tune_reviewed25_extra_nms import match

VIDEO = "neu_001"
OUT = bench.PROJECT / "reports/yolo_reviewed25_5class"
PRED = bench.PROJECT / "predictions/default_yolo_v8_v11_v26_m_20261207"
CLASSES = {0:"person",3:"motorcycle"}


def detections(result, regions, dx=0, dy=0):
    for x1, y1, x2, y2, conf, cid in result.boxes.data.cpu().tolist():
        d = dict(class_name=CLASSES[int(cid)], conf=round(conf,6),
                 xyxy=[round(v,3) for v in (x1+dx,y1+dy,x2+dx,y2+dy)])
        if bench.roi_contains(d, regions):
            yield d


def tile_predictions(model, paths, opts, roi):
    for i, path in enumerate(paths):
        img = cv2.imread(str(path))
        h,w = img.shape[:2]
        tw,th = round(w*.60),round(h*.60)
        origins = [(x,y) for y in (0,h-th) for x in (0,w-tw)]
        tiles = [img[y:y+th,x:x+tw].copy() for x,y in origins]
        results = model.predict(tiles,imgsz=640,**opts)
        yield i,[d for result,(x,y) in zip(results,origins,strict=True)
                 for d in detections(result,bench.active_regions(roi,i),x,y)]


def full_predictions(model, folder, opts, roi, imgsz=960):
    for result in model.predict(str(folder),stream=True,batch=4,imgsz=imgsz,**opts):
        i=int(Path(result.path).stem)
        yield i,list(detections(result,bench.active_regions(roi,i)))


def saved_predictions(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            yield row["frame_idx"],[dict(d,class_name=d["class"]) for d in row["detections"] if d["class"] in CLASSES.values()]


def size(d):
    x,y,u,v=d["xyxy"]
    area=(u-x)*(v-y)
    return "small" if area<32**2 else "medium" if area<96**2 else "large"


def score(refs, preds, settings, raw_path):
    counts=Counter()
    with raw_path.open("w",encoding="utf-8") as f:
        for ref,(i,ds) in zip(refs,preds,strict=True):
            assert i==ref["frame_idx"], (i,ref["frame_idx"])
            f.write(json.dumps(dict(frame_idx=i,detections=ds),separators=(",",":"))+"\n")
            for c,(conf,nms) in settings.items():
                gt=[d for d in ref["detections"] if d["class"]==c]
                pp=sorted((d for d in ds if d["class_name"]==c and d["conf"]>=conf),key=lambda d:d["conf"],reverse=True)
                boxes=[[x,y,u-x,v-y] for x,y,u,v in (d["xyxy"] for d in pp)]
                keep=list(range(len(pp))) if not boxes or nms=="off" else sorted(map(int,cv2.dnn.NMSBoxes(boxes,[d["conf"] for d in pp],0.,float(nms))))
                kept=[pp[j] for j in keep]
                ovs=overlaps(gt,kept).T
                candidates=[sorted(np.flatnonzero(row>=.5),key=lambda k:(row[k],k),reverse=True) for row in ovs]
                used=set()
                for row in candidates:
                    for g in row:
                        if g not in used:
                            used.add(g)
                            break
                counts[c,"pred"]+=len(kept)
                counts[c,"tp"]+=len(used)
                for g,d in enumerate(gt):
                    counts[c,size(d),"gt"]+=1
                    counts[c,size(d),"tp"]+=g in used
            if (i+1)%300==0:
                print(raw_path.stem,i+1,flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matched-baseline', action='store_true')
    args = parser.parse_args()
    root=OUT/"neu001_resolution_pilot"
    root.mkdir(exist_ok=True)
    roi=json.loads((bench.DATASET/"roi_config.json").read_text(encoding="utf-8"))["videos"][VIDEO]
    folder=bench.DATASET/"frames"/VIDEO
    paths=sorted(folder.glob("*.jpg"))
    refs=[json.loads(line) for line in (bench.DATASET/"labels/roi"/f"{VIDEO}.jsonl").open(encoding="utf-8")]
    assert len(refs)==len(paths)==1809
    torch.empty(1,device="cuda")
    with (OUT/"best_f1_by_class.csv").open(encoding="utf-8-sig") as f:
        tuning={(r["model"],r["detection_class"]):(float(r["conf"]),r["extra_nms_iou"]) for r in csv.DictReader(f)}
    rows=[]
    if args.matched_baseline:
        with (root/'comparison.csv').open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        rows=[row for row in rows if row['variant']!='full640']
    for name,weights in bench.MODEL_SPECS:
        if name not in ("yolov8m","yolo26m"):
            continue
        model=YOLO(str(weights))
        settings={c:tuning[name,c] for c in CLASSES.values()}
        opts=dict(conf=min(v[0] for v in settings.values()), iou=.7,max_det=300,classes=list(CLASSES),device=0,verbose=False)
        for variant in (("full640",) if args.matched_baseline else ("saved640","full960","tiles640")):
            start=time.perf_counter()
            if variant=="saved640":
                predictions=saved_predictions(PRED/name/f"{VIDEO}.jsonl")
            elif variant in ("full640","full960"):
                predictions=full_predictions(model,folder,opts,roi, int(variant[4:]))
            else:
                predictions=tile_predictions(model,paths,opts,roi)
            stats=score(refs,predictions,settings,root/f"{name}_{variant}.jsonl")
            for c in settings:
                tp,p=stats[c,"tp"],stats[c,"pred"]
                gt=sum(stats[c,s,"gt"] for s in ("small","medium","large"))
                row=dict(model=name,variant=variant,detection_class=c,tp=tp,fp=p-tp,fn=gt-tp,
                         precision=tp/p if p else 0,recall=tp/gt,f1=2*tp/(p+gt),
                         seconds=round(time.perf_counter()-start,1))
                for s in ("small","medium","large"):
                    n=stats[c,s,"gt"]
                    row[f"{s}_gt"]=n
                    row[f"{s}_recall"]=stats[c,s,"tp"]/n if n else None
                rows.append(row)
                print(row,flush=True)
            with (root/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)


if __name__=="__main__":
    main()


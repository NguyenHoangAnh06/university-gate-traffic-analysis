"""Compare C2 with A0 on the audited MIO-TCD fixed-camera sample."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

from inventory_campusflow_test import OUT, PROJECT
from pilot_d1_far_crops import intersect_over_union
from predict_frozen_campusflow import CLASSES, resolve_model_ids, sha256
from score_frozen_campusflow import row_from_counts

ROOT = OUT/"c2_bdd_exploratory"
IMAGES = Path(os.environ["LOCALAPPDATA"])/"CampusFlowMOT/mio_tcd_audit"
MAP = {"pedestrian":"person","motorcycle":"motorcycle","car":"car","bus":"bus",
       "single_unit_truck":"truck","articulated_truck":"truck"}
AMBIGUOUS = {"motorized_vehicle","pickup_truck","work_van"}


def match_image(boxes, annotations, counts, errors):
    truth = [(MAP[label],coords) for label,*coords in annotations if label in MAP]
    ignore = [coords for label,*coords in annotations if label in AMBIGUOUS]
    remaining = set(range(len(truth)))
    for name,_ in truth:
        counts[name]["gt"] += 1
    unassigned = []
    for name, coords, _ in sorted(boxes,key=lambda b:b[2],reverse=True):
        matching = [(intersect_over_union(coords,truth[i][1]),-i)
                    for i in remaining if truth[i][0] == name]
        iou,neg_index = max(matching,default=(0,0))
        if iou >= .5:
            remaining.remove(-neg_index)
            counts[name]["tp"] += 1
        else:
            unassigned.append((name,coords))
            continue
        counts[name]["pred"] += 1

    for name,coords in unassigned:
        overlaps = [(intersect_over_union(coords,truth[i][1]),-i)
                    for i in remaining if truth[i][0] != name]
        iou,neg_index = max(overlaps,default=(0,0))
        if iou >= .5:
            label,_ = truth[-neg_index]
            errors[label,name] += 1
            remaining.remove(-neg_index)
        elif name in {"car","truck","bus","motorcycle"} and any(
                intersect_over_union(coords,region) >= .5 for region in ignore):
            counts[name]["ignored"] += 1
            continue
        counts[name]["pred"] += 1


def evaluate(weights,entries):
    model = YOLO(str(weights))
    ids = resolve_model_ids(model)
    names = {cid:name for name,cid in CLASSES.items()}
    counts = {name:Counter() for name in CLASSES}
    errors = Counter()
    for i in range(0,len(entries),4):
        batch = entries[i:i+4]
        files = [str(IMAGES/e["file"]) for e in batch]
        results = model.predict(files,imgsz=960,batch=4,device=0,conf=.25,iou=.70,
                                classes=sorted(ids),max_det=300,verbose=False)
        for result,entry in zip(results,batch,strict=True):
            if Path(result.path).name != entry["file"]:
                raise ValueError(f"Prediction alignment mismatch for {entry['file']}")
            boxes = [(names[ids[int(cls)]],(x,y,u,v),conf)
                     for x,y,u,v,conf,cls in result.boxes.data.cpu().tolist() if u>x and v>y]
            match_image(boxes,entry["labels"],counts,errors)
        print(f"{weights.parent.parent.name} MIO-TCD {min(i+4,len(entries))}/{len(entries)}",flush=True)
    rows = {}
    for name,total in counts.items():
        row = row_from_counts("mio_tcd_sample",name,total)
        rows[name] = {k:row[k] for k in ("tp","fp","fn","precision","recall","f1")}
        rows[name]["ignored_predictions"] = total["ignored"]
    return dict(weights_sha256=sha256(weights),metrics=rows,misclassifications=[
        dict(reference=a,prediction=b,count=n) for (a,b),n in sorted(errors.items())])


def main():
    manifest = OUT/"mio_tcd_camera_audit.json"
    entries = json.loads(manifest.read_text())["images"]
    for entry in entries:
        if hashlib.sha256((IMAGES/entry["file"]).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Audit sample changed: {entry['file']}")
    weights = {"a0":PROJECT.parent/"yolo26m.pt",**{
        role:ROOT/role/"weights/best.pt" for role in ("control","treatment")
    }}
    result = dict(scope="Exploratory enriched North American fixed-camera sample, moving-object labels.",
                  images=len(entries),confidence=.25,match_iou=.50,models={})
    for name,checkpoint in weights.items():
        result["models"][name] = evaluate(checkpoint,entries)
        (ROOT/"mio_tcd_comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

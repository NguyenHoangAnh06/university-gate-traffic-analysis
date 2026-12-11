"""Generate final CampusFlow predictions from a frozen model configuration."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from assemble_final_data_v268 import active_regions, roi_contains
from inventory_campusflow_test import DATA, OUT, PROJECT

CLASSES = {"person":0,"motorcycle":1,"car":3,"bus":4,"truck":5}
SCORE_FLOOR = .001


def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda:stream.read(1024*1024),b""):
            digest.update(data)
    return digest.hexdigest()


def resolve_model_ids(model):
    mapping={idx:CLASSES[name] for idx,name in model.names.items() if name in CLASSES}
    if set(mapping.values())!=set(CLASSES.values()):
        raise ValueError(f"Checkpoint lacks a class: {model.names}")
    return mapping


def supplemental_nms(boxes, cutoff):
    if cutoff is None or not boxes:
        return boxes
    rects=[[x,y,u-x,v-y] for x,y,u,v in (d["xyxy"] for d in boxes)]
    indices=cv2.dnn.NMSBoxes(rects,[d["conf"] for d in boxes],0.,cutoff)
    return [boxes[int(i)] for i in sorted(indices)]


def read_config(path):
    config=json.loads(path.read_text(encoding="utf-8"))
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",config["run_id"]):
        raise ValueError("run_id must contain only letters, digits, dash or underscore")
    if config["imgsz"] not in (640,960) or not config["selection_evidence"]:
        raise ValueError("Expected an approved size and calibration evidence.")
    if set(config["operating_points"])!=set(CLASSES):
        raise ValueError("Missing frozen thresholds for the five benchmark classes.")
    for name,point in config["operating_points"].items():
        if not SCORE_FLOOR<=point["confidence"]<=1:
            raise ValueError(f"Invalid confidence for {name}")
        nms=point.get("extra_nms_iou")
        if nms is not None and not 0<nms<=1:
            raise ValueError(f"Invalid supplemental NMS for {name}")
    if not 0<config["inference_iou"]<=1 or config["batch"]<1 or config["max_det"]<1:
        raise ValueError("Invalid inference settings")
    return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("--output-dir", type=Path)
    args=parser.parse_args()
    config=read_config(args.config)
    checkpoint=(PROJECT/config["weights"]).resolve()
    if sha256(checkpoint)!=config["weights_sha256"]:
        raise ValueError("Checkpoint hash differs from frozen configuration.")
    subprocess.run([sys.executable,str(Path(__file__).with_name("inventory_campusflow_test.py")),"--verify"],check=True)
    lock=json.loads((OUT/"campusflow_test_lock.json").read_text(encoding="utf-8"))
    roi=json.loads((DATA/"roi_config.json").read_text(encoding="utf-8"))["videos"]
    model=YOLO(str(checkpoint))
    mapping=resolve_model_ids(model)
    names={i:c for c,i in CLASSES.items()}
    root=args.output_dir or OUT/"campusflow_final_predictions"/config["run_id"]
    root.mkdir(parents=True,exist_ok=False)
    (root/"frozen_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    timings=[]
    for video in lock["videos"]:
        vid=video["video"]
        start=time.perf_counter()
        source=DATA/"frames"/vid
        reference=DATA/"labels/roi"/f"{vid}.jsonl"
        predictions=model.predict(str(source),stream=True,imgsz=config["imgsz"],batch=config["batch"],
                                  classes=sorted(mapping),device=0,conf=SCORE_FLOOR,iou=config["inference_iou"],
                                  max_det=config["max_det"],verbose=False)
        count=0
        path=root/f"{vid}.jsonl"
        temporary=path.with_suffix(".partial")
        with reference.open(encoding="utf-8") as refs, temporary.open("w",encoding="utf-8") as stream:
            for line,result in zip(refs,predictions,strict=True):
                i=int(Path(result.path).stem)
                if json.loads(line)["frame_idx"]!=i:
                    raise ValueError(f"Prediction/frame mismatch: {vid}/{i}")
                regions=active_regions(roi[vid],i)
                groups={c:[] for c in CLASSES}
                for x,y,u,v,confidence,cls in result.boxes.data.cpu().tolist():
                    cid=mapping[int(cls)]
                    name=names[cid]
                    d={"class":name,"class_id":cid,"conf":round(confidence,6),"xyxy":[round(z,3) for z in (x,y,u,v)]}
                    if roi_contains(d,regions):
                        groups[name].append(d)
                proposals=[]
                accepted=[]
                for name,boxes in groups.items():
                    op=config["operating_points"][name]
                    kept=supplemental_nms(boxes,op.get("extra_nms_iou"))
                    proposals.extend(kept)
                    accepted.extend(d for d in kept if d["conf"]>=op["confidence"])
                stream.write(json.dumps(dict(video_id=vid,frame_idx=i,detections=proposals,operating_detections=accepted),separators=(",",":"))+"\n")
                count+=1
        if count!=video["frames"]:
            raise ValueError(f"Unexpected frame count for {vid}")
        temporary.replace(path)
        timings.append(dict(video=vid,frames=count,elapsed_seconds=time.perf_counter()-start))
        print(config["run_id"],vid,count,flush=True)
    (root/"timing.json").write_text(json.dumps(timings,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

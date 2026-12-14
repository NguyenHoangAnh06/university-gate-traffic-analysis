"""Summarize recurring confident truck false positives for diagnosis only."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import DATA, OUTPUT
from probe_campusflow_truck import TRIAL


def reason(truck, truth):
    trucks=[b for b in truth if b["class"]=="truck"]
    cars=[b for b in truth if b["class"]=="car"]
    if overlaps([truck],trucks).max(initial=0)>=.5:
        return "truck"
    if overlaps([truck],cars).max(initial=0)>=.5:
        return "car"
    return "unmatched"


def main():
    expected=json.loads((OUTPUT/"truck_threshold_campusflow.json").read_text())
    report={}
    for v in expected["clips"]:
        name=v["video"]
        tracks=[]
        active={}
        with (TRIAL/f"{name}.jsonl").open(encoding="utf8") as a, (
            DATA/"labels/roi"/f"{name}.jsonl"
        ).open(encoding="utf8") as b:
            for i,(x,y) in enumerate(zip(a,b,strict=True)):
                x,y=json.loads(x),json.loads(y)
                if y["frame_idx"]!=i or x["frame_idx"]!=i:
                    raise ValueError(f"Frame mismatch {name}/{i}")
                detections=[d for d in x["detections"] if d["class"]=="truck" and d["conf"]>=.60]
                ids=[k for k,track in active.items() if i-track["last"]<=3]
                active={k:active[k] for k in ids}
                matrix=overlaps([active[k]["box"] for k in ids],detections)
                left,right=linear_sum_assignment(np.where(matrix>=.30,-matrix,1))
                assignments={j:ids[k] for k,j in zip(left,right,strict=True) if matrix[k,j]>=.30}
                for j,box in enumerate(detections):
                    if j not in assignments:
                        assignments[j]=len(tracks)
                        tracks.append(dict(first=i,last=i,box=box,types=Counter(),peak=0.,centers=[]))
                    k=assignments[j]
                    track=tracks[k]
                    track["last"]=i
                    track["box"]=box
                    track["peak"]=max(track["peak"],box["conf"])
                    x1,y1,x2,y2=box["xyxy"]
                    track["centers"].append(((x1+x2)/2,(y1+y2)/2))
                    track["types"][reason(box,y["detections"])]+=1
                    active[k]=track
        if i+1!=v["frames"] or sum(sum(t["types"].values()) for t in tracks)!=v["candidate"]["tp"]+v["candidate"]["fp"]:
            raise ValueError(f"Track counts differ {name}")
        rows=[]
        for track in tracks:
            n=sum(track["types"].values())
            rows.append(dict(first=track["first"],last=track["last"],length=n,
                             classes=track["types"],peak=track["peak"],
                             displacement=float(np.linalg.norm(np.ptp(track["centers"],axis=0)))))
        report[name]=sorted(rows,key=lambda t:t["length"],reverse=True)
    (OUTPUT/"truck_track_error_audit.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    main()

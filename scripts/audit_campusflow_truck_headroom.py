"""Audit truck misses and oracle candidate coverage without selecting on test."""
import json
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import DATA, OUTPUT, progress
from inventory_campusflow_test import OUT
from probe_campusflow_truck import TRIAL
from score_frozen_campusflow import box_size


def ceiling(matrix):
    if not matrix.size:
        return 0
    return int((maximum_bipartite_matching(csr_matrix(matrix >= .50)) >= 0).sum())


def audit(truth, predictions, counts, detail):
    refs = [b for b in truth if b["class"] == "truck"]
    vehicles = [b for b in predictions if b["class"] in ("truck", "car", "bus")]
    truck = sorted((b for b in vehicles if b["class"] == "truck"),
                   key=lambda b:-b["conf"])
    strong = [b for b in truck if b["conf"] >= .60]
    matrix = overlaps(refs, strong)
    raw = overlaps(refs, truck)
    all_vehicles = overlaps(refs, vehicles)
    counts.update(dict(gt=len(refs), pred=len(strong),
                       oracle_truck_060=ceiling(matrix), oracle_truck_025=ceiling(raw),
                       oracle_any_vehicle=ceiling(all_vehicles)))
    matched = set()
    for col in matrix.T:
        idx = max((i for i in np.flatnonzero(col >= .50) if i not in matched),
                  key=lambda i:(col[i],i), default=None)
        if idx is not None:
            matched.add(idx)
    counts["tp"] += len(matched)
    for i,b in enumerate(refs):
        if i in matched:
            continue
        if matrix[i].max(initial=0) >= .50:
            reason = "matching_competition"
        elif raw[i].max(initial=0) >= .50:
            reason = "truck_below_060"
        elif all_vehicles[i].max(initial=0) >= .50:
            reason = "confused_as_" + vehicles[int(all_vehicles[i].argmax())]["class"]
        elif all_vehicles[i].max(initial=0) >= .25:
            reason = "vehicle_localization"
        else:
            reason = "no_nearby_vehicle"
        detail[box_size(b),reason] += 1


def main():
    lock=json.loads((OUT/"campusflow_test_lock.json").read_text())["videos"]
    prev=json.loads((OUTPUT/"truck_threshold_campusflow.json").read_text())
    expected={r["video"]:r["candidate"] for r in prev["clips"]}
    results=[]
    for i,clip in enumerate(lock,1):
        name=clip["video"]
        counts,detail=Counter(),Counter()
        with (DATA/"labels/roi"/f"{name}.jsonl").open(encoding="utf8") as a, (
            TRIAL/f"{name}.jsonl"
        ).open(encoding="utf8") as b:
            for j,(left,right) in enumerate(zip(a,b,strict=True)):
                truth,pred=json.loads(left),json.loads(right)
                if truth["frame_idx"]!=j or pred["frame_idx"]!=j:
                    raise ValueError(f"Frame mismatch {name}/{j}")
                audit(truth["detections"],pred["detections"],counts,detail)
        if j+1!=clip["frames"]:
            raise ValueError(f"Clip coverage differs {name}")
        actual=(counts["tp"],counts["pred"]-counts["tp"],counts["gt"]-counts["tp"])
        if actual!=tuple(expected[name][k] for k in ("tp","fp","fn")):
            raise ValueError(f"Baseline parity failed {name}: {actual}")
        if sum(detail.values())!=actual[2]:
            raise ValueError(f"Miss total differs {name}")
        results.append(dict(video=name,frames=j+1,lighting=clip["lighting"],counts=counts,
                            misses=[dict(size=s,reason=r,count=n) for (s,r),n in sorted(detail.items())]))
        progress("Auditing truck candidate coverage",i,len(lock),"truck_headroom.")
    totals=Counter()
    for row in results:totals.update(row["counts"])
    result=dict(clips=results,totals=totals,iou=.50,
                note="Oracle coverage is an upper bound using reference labels, never a deployable rule.")
    (OUTPUT/"truck_headroom_audit.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    progress("Complete truck candidate audit",len(lock),len(lock),"truck_headroom.")


if __name__=="__main__":
    main()

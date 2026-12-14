"""Operating points for small-object recall at matched all-size precision."""
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_yolo_errors import overlaps

FOCUS = ("person", "motorcycle")
SOURCE_FIVE = ("person", "motorcycle", "car", "bus", "truck")


def lighting_curves(detector, source, group, resolution, prediction_stream=None,
                    *, filelist=None, label_dir=None):
    """Match once per class in confidence order, then derive every tied cutoff."""
    names = {i: ("motorcycle" if name == "motorbike" else name) for i,name in detector.names.items()}
    selected = {i: name for i,name in names.items() if name in FOCUS}
    assert set(selected.values()) == set(FOCUS), selected
    filelist = filelist if filelist is not None else source/f"val_{group}.txt"
    label_dir = label_dir if label_dir is not None else source/"labels/val"
    files = [(source / line.removeprefix("./")).as_posix()
             for line in filelist.read_text().splitlines() if line.strip()]
    if prediction_stream is None:
        absolute_list=filelist.with_name(filelist.stem+"_absolute.txt")
        absolute_list.write_text("\n".join(files)+"\n",encoding="utf-8")
        predictions = detector.predict(
            str(absolute_list), stream=True, imgsz=resolution,
            batch=2, device=0, conf=.001, classes=list(selected), max_det=300, verbose=False)
    else:
        predictions = prediction_stream(files,selected)
    bins = {c:Counter() for c in FOCUS}
    small_totals = Counter()
    total_refs = Counter()
    expected = {Path(file).name for file in files}
    seen = set()
    for result in predictions:
        name = Path(result.path).name
        assert name in expected and name not in seen, name
        seen.add(name)
        h,w = result.orig_shape
        refs = {c:[] for c in FOCUS}
        for line in (label_dir/f"{Path(name).stem}.txt").read_text().splitlines():
            k,x,y,bw,bh = map(float,line.split())
            klass = SOURCE_FIVE[int(k)]
            if klass in refs:
                refs[klass].append(dict(xyxy=[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h],
                                        small=bw*w*bh*h<32**2))
        pred_boxes = result.boxes.data.cpu().tolist()
        for cid,c in selected.items():
            reference = refs[c]
            small_totals[c] += sum(d["small"] for d in reference)
            total_refs[c] += len(reference)
            boxes = sorted((b for b in pred_boxes if int(b[5])==cid),key=lambda b:b[4],reverse=True)
            ious = overlaps(reference,[{"xyxy":b[:4]} for b in boxes]).T
            used = set()
            for b,row in zip(boxes,ious,strict=True):
                score = round(float(b[4]),6)
                bins[c][score,"pred"] += 1
                candidates = np.flatnonzero(row>=.5)
                i = max((i for i in candidates if i not in used),key=lambda i:(row[i],i),default=None)
                if i is not None:
                    used.add(i)
                    bins[c][score,"tp"] += 1
                    bins[c][score,"small_tp"] += reference[i]["small"]
    assert seen==expected
    curves={}
    for c in FOCUS:
        pred=tp=small_tp=0
        rows=[]
        for score in sorted({k for k,_ in bins[c]}|{.25},reverse=True):
            pred+=bins[c][score,"pred"]
            tp+=bins[c][score,"tp"]
            small_tp+=bins[c][score,"small_tp"]
            rows.append(dict(conf=score,precision=tp/pred if pred else None,recall=tp/total_refs[c] if total_refs[c] else None,
                             small_recall=small_tp/small_totals[c] if small_totals[c] else None,
                             small_tp=small_tp,small_refs=small_totals[c],tp=tp,predictions=pred))
        curves[c]=rows
    return curves


def matched_precision(control, candidate):
    anchor=next(r for r in control if r["conf"]==.25)
    floor=anchor["precision"]
    if floor is None or anchor["small_recall"] is None:
        return {"precision_floor":floor,"applicable":False}
    valid=[r for r in candidate if r["precision"] is not None and r["precision"]>=floor]
    best=max(valid,key=lambda r:(r["small_recall"],r["recall"],r["precision"],r["conf"]),default=None)
    return {"precision_floor":floor,"control":anchor,"candidate":best,
            "small_recall_delta":None if best is None else best["small_recall"]-anchor["small_recall"]}


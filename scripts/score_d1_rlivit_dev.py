"""Evaluate frozen A0 and D1 on the held-out R-LiViT RGB camera."""
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ultralytics import YOLO

from inventory_campusflow_test import OUT
from predict_frozen_campusflow import resolve_model_ids, sha256
from prepare_b3_rlivit_audit import ROOT
from score_bdd_small_recall import FOCUS, SOURCE_FIVE, lighting_curves, matched_precision
from score_d1_bdd_dark import stream
from score_reviewed25_sparse import evaluate_class

REPORT = ROOT/"dev_a0_d1"


def progress(stage, done, total):
    now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    (REPORT/"PROGRESS.md").write_text(f"# A0 và D1 · Dev R-LiViT RGB\n\n{stage} · {done}/{total} frame-lượt · {now}\n\n"
                                     "[Log pipeline B3](../train_stdout.log)\n",encoding="utf-8")


def score(predictions, selected, labels):
    truth = defaultdict(lambda:defaultdict(list))
    proposed = defaultdict(list)
    for result in predictions:
        frame = Path(result.path).stem
        height,width = result.orig_shape
        for line in (labels/f"{frame}.txt").read_text().splitlines():
            category,x,y,w,h = map(float,line.split())
            truth[SOURCE_FIVE[int(category)]][frame].append(
                [(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height])
        for x,y,u,v,conf,cid in result.boxes.data.cpu().tolist():
            proposed[selected[int(cid)]].append((conf,frame,[x,y,u,v]))
    metrics = {label:evaluate_class(proposed[label],truth[label]) for label in SOURCE_FIVE}
    support = [m for m in metrics.values() if m["gt"]>0]
    tp,fp,fn = (sum(m[f"{k}_at_iou50_conf_0_25"] for m in metrics.values()) for k in ("tp","fp","fn"))
    return dict(per_class=metrics,map50_95=sum(m["ap50_95"] for m in support)/len(support),
                micro_f1=2*tp/(2*tp+fp+fn),tp=tp,fp=fp,fn=fn)


def main():
    evidence = json.loads((ROOT/"materialized.json").read_text())
    data = Path(evidence["dataset"]).parent
    filelists = {group:data/f"dev_{group}.txt" for group in ("day","night")}
    files = {group:path.read_text().splitlines() for group,path in filelists.items()}
    labels = data/"labels/dev"
    REPORT.mkdir(exist_ok=True)
    config = json.loads((OUT/"campusflow_final_predictions/a0_960_exploratory/frozen_config.json").read_text())
    weight = Path(config["weights"])
    if sha256(weight)!=config["weights_sha256"]:
        raise ValueError("Unexpected A0 checkpoint")
    model = YOLO(str(weight))
    selected = {cid:model.names[cid] for cid in resolve_model_ids(model)}
    result = dict(scope="Held-out R-LiViT RGB location split, no CampusFlow threshold tuning",
                  frames={k:len(v) for k,v in files.items()},models={})
    done = 0
    total = 2*(len(files["day"])+2*len(files["night"]))
    try:
        for tag in ("A0","D1"):
            per_group = {}
            tiled = tag=="D1"
            for group,paths in files.items():
                stage = f"Đang chấm {tag} · {group}"
                progress(stage,done,total)
                results = stream(model,paths,selected,tiled,on_batch=lambda n:progress(stage,done+n,total))
                per_group[group] = score(results,selected,labels)
                done += len(paths)
            stage = f"Đang tính recall box nhỏ ban đêm · {tag}"
            progress(stage,done,total)
            per_group["night_curve"] = lighting_curves(
                model,data,"night",960,filelist=filelists["night"],label_dir=labels,
                prediction_stream=lambda paths,classes:stream(
                    model,paths,classes,tiled,on_batch=lambda n:progress(stage,done+n,total)))
            done += len(files["night"])
            result["models"][tag] = per_group
        a0,d1 = (result["models"][k] for k in ("A0","D1"))
        result["night_matched_precision"] = {
            label:matched_precision(a0["night_curve"][label],d1["night_curve"][label]) for label in FOCUS}
        (REPORT/"comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        progress("Hoàn tất",done,total)
    except Exception:
        progress("Dừng do lỗi",done,total)
        raise


if __name__ == "__main__":
    main()

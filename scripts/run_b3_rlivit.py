"""Train B3 from COCO and compare with A0 and B1 on held-out R-LiViT."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ultralytics import YOLO

from inventory_campusflow_test import OUT
from materialize_b3_rlivit_mix import NAMES, link
from predict_frozen_campusflow import CLASSES, resolve_model_ids, sha256
from prepare_b3_rlivit_audit import ROOT
from score_bdd_small_recall import FOCUS, lighting_curves, matched_precision

RUN = ROOT/"training"


def progress(stage, epochs_done, epochs_total):
    now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    tmp = ROOT/"TRAIN_PROGRESS.tmp"
    tmp.write_text(f"# B3 · BDD100K + R-LiViT RGB\n\n{stage} · {epochs_done}/{epochs_total} epoch · {now}\n\n"
                   "[Log chạy](train_stdout.log) · [Log lỗi](train_stderr.log)\n",encoding="utf-8")
    for attempt in range(8):
        try:
            tmp.replace(ROOT/"TRAIN_PROGRESS.md")
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.15)
    print(stage,flush=True)


def validate(weights, tag, root, callback):
    model = YOLO(str(weights))
    names = {cid:name for name,cid in CLASSES.items()}
    mapping = resolve_model_ids(model)
    validation_root = root
    if tag=="A0":
        # Native YOLO validation expects dataset IDs to index the checkpoint head.
        validation_root = root/"coco_dev"
        for folder in ("images/dev","labels/dev"):
            (validation_root/folder).mkdir(parents=True,exist_ok=True)
        inverse = {names[cid]:index for index,cid in mapping.items()}
        for group in ("day","night"):
            files = []
            for line in (root/f"dev_{group}.txt").read_text().splitlines():
                image = Path(line)
                dest = validation_root/"images/dev"/image.name
                link(image,dest)
                files.append(dest.as_posix())
                source = root/"labels/dev"/(image.stem+".txt")
                labels = [f"{inverse[NAMES[int(cls)]]} {box}" for cls,box in
                          (row.split(maxsplit=1) for row in source.read_text().splitlines() if row.strip())]
                (validation_root/"labels/dev"/source.name).write_text("\n".join(labels),encoding="utf-8")
            val = validation_root/f"dev_{group}.txt"
            val.write_text("\n".join(files)+"\n",encoding="utf-8")
            yaml = f"path: {json.dumps(validation_root.as_posix())}\ntrain: {val.name}\nval: {val.name}\n"
            (validation_root/f"dev_{group}.yaml").write_text(yaml+f"names: {json.dumps(list(model.names.values()))}\n",
                                                            encoding="utf-8")
    report = {}
    for size in (640,960):
        for group in ("day","night"):
            callback(f"Đang chấm {tag} · {group} · {size}")
            result = model.val(data=str(validation_root/f"dev_{group}.yaml"),imgsz=size,
                               classes=sorted(mapping),batch=2,device=0,workers=2,plots=False,
                               project=str(RUN),name=f"eval_{tag}_{group}_{size}")
            class_ap = {
                names[mapping[int(cid)]]:float(ap)
                for cid,ap in zip(result.box.ap_class_index,result.box.ap,strict=True)
                if int(cid) in mapping
            }
            report[f"{group}_{size}"] = dict(metrics=result.results_dict,ap_by_class=class_ap)
    callback(f"Đang tính recall box nhỏ ban đêm · {tag}")
    report["night_curves"] = lighting_curves(model,root,"night",960,filelist=root/"dev_night.txt",
                                             label_dir=root/"labels/dev")
    report["weights_sha256"] = sha256(weights)
    (RUN/f"{tag}.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--batch",type=int,default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("epochs and batch must be positive")
    evidence = json.loads((ROOT/"materialized.json").read_text())
    dataset = Path(evidence["dataset"])
    config = json.loads((OUT/"campusflow_final_predictions/a0_960_exploratory/frozen_config.json").read_text())
    checkpoint = Path(config["weights"])
    if sha256(checkpoint)!=config["weights_sha256"] or evidence["train_slots"]!=4096:
        raise ValueError("Unexpected base checkpoint or train budget")
    RUN.mkdir(exist_ok=True)
    if (RUN/"fit").exists():
        raise FileExistsError("Training artifacts already exist; inspect before restarting")
    params = dict(data=str(dataset),epochs=args.epochs,batch=args.batch,imgsz=640,device=0,
                  workers=2,amp=True,seed=42,deterministic=True,optimizer="AdamW",
                  lr0=.001,close_mosaic=min(5,args.epochs-1),patience=args.epochs+1,
                  project=str(RUN),name="fit",exist_ok=False,plots=False)
    recipe = dict(checkpoint=str(checkpoint),checkpoint_sha256=config["weights_sha256"],
                  dataset_sha256=sha256(dataset),parameters=params,source=evidence)
    (RUN/"recipe.json").write_text(json.dumps(recipe,indent=2),encoding="utf-8")
    done = 0

    def publish(stage):
        progress(stage,done,args.epochs)

    def after_epoch(trainer):
        nonlocal done
        done = min(args.epochs, trainer.epoch+1)
        publish("Đang train B3")

    try:
        publish("Đang đo A0/D1 trên dev R-LiViT · xem dev_a0_d1/PROGRESS.md")
        probe_script = Path(__file__).with_name("score_d1_rlivit_dev.py")
        dev_probe = subprocess.run([sys.executable,"-u",str(probe_script)])
        if dev_probe.returncode:
            print("A0/D1 dev probe failed; inspect dev_a0_d1/PROGRESS.md and stderr.",flush=True)
        publish("Đang khởi tạo B3 từ YOLO26m COCO")
        model = YOLO(str(checkpoint))
        model.add_callback("on_fit_epoch_end",after_epoch)
        model.train(**params)
        reports = {}
        for tag,weights in (("A0",checkpoint),("B1",OUT/"b1/weights/best.pt"),("B3",RUN/"fit/weights/best.pt")):
            reports[tag] = validate(weights,tag,dataset.parent,publish)
        a0 = reports["A0"]
        candidates = {}
        gate = json.loads((OUT/"candidate_selection/bdd_screen.json").read_text())
        baseline_day = a0["day_960"]["metrics"]["metrics/mAP50-95(B)"]
        for tag in ("B1","B3"):
            candidate = reports[tag]
            points = {c:matched_precision(a0["night_curves"][c],candidate["night_curves"][c]) for c in FOCUS}
            day_ap = candidate["day_960"]["metrics"]["metrics/mAP50-95(B)"]
            failed = [f"{c}_small_recall" for c,point in points.items()
                      if point.get("small_recall_delta") is None
                      or point["small_recall_delta"] < gate["minimum_small_recall_gain"]]
            if day_ap-baseline_day < -gate["max_day_ap_drop"]:
                failed.append("day_map50_95")
            candidates[tag] = dict(
                night_matched_precision=points, day_ap50_95=day_ap,
                a0_day_ap50_95=baseline_day, day_delta_vs_a0=day_ap-baseline_day,
                failed=failed, passes_dev_screen=not failed)
        (RUN/"dev_comparison.json").write_text(json.dumps(candidates,indent=2),encoding="utf-8")
        publish("Hoàn tất · xem dev_comparison.json")
    except Exception:
        publish("Dừng do lỗi")
        raise


if __name__ == "__main__":
    main()

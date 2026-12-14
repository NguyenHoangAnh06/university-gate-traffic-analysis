"""Run BDD pilot validation or training from the project checkpoint."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from ultralytics import YOLO
from score_bdd_small_recall import lighting_curves, matched_precision

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ["LOCALAPPDATA"]) / "CampusFlowMOT/bdd100k/pilot_4096_512"
OUT = PROJECT / "reports" / "finetune_bdd_pilot"
COCO = (0,3,2,5,7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",choices=("a0","smoke","b1","b2","resume_b1","eval_b1","eval_b2","lighting_a0","lighting_b1","lighting_b2"))
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    args=parser.parse_args()
    if args.run=="resume_b1":
        # The training launcher and watchers must have stopped before resuming.
        processes = subprocess.check_output(
            ["powershell.exe","-NoProfile","-Command",
             "Get-Process -Name python -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id"],
            text=True)
        active={int(i) for i in processes.split() if i.isdecimal()}
        for name in ("b1","b1_eval","b2_queue"):
            pidfile=OUT/f"{name}.pid"
            if pidfile.exists() and int(pidfile.read_text().strip()) in active:
                raise RuntimeError(f"{name} is still active. Check the running job before resuming.")
        folder=OUT/"b1"
        with (folder/"results.csv").open(encoding="utf-8-sig",newline="") as stream:
            epochs=sum(1 for _ in csv.DictReader(stream))
        if not 0<epochs<20:
            raise RuntimeError(f"Expected an incomplete B1 run with saved epochs, got {epochs}.")
        overrides = {key: value for key, value in {"batch":args.batch,"workers":args.workers}.items() if value is not None}
        checkpoint = YOLO(folder/"weights/last.pt")
        print("B1 resume checkpoint loaded.", flush=True)
        checkpoint.train(resume=True, save_dir=str(folder), **overrides)
        return
    model=YOLO(PROJECT.parent/"yolo26m.pt")
    OUT.mkdir(parents=True,exist_ok=True)
    if args.run=="a0":
        root=SOURCE/"coco_control"
        images=root/"images"/"val"
        labels=root/"labels"/"val"
        images.mkdir(parents=True,exist_ok=True)
        labels.mkdir(parents=True,exist_ok=True)
        for src in (SOURCE/"images"/"val").glob("*.jpg"):
            dest=images/src.name
            if not dest.exists():
                os.link(src,dest)
            rows=(SOURCE/"labels"/"val"/f"{src.stem}.txt").read_text().splitlines()
            mapped=[]
            for row in rows:
                cls,box=row.split(maxsplit=1)
                mapped.append(f"{COCO[int(cls)]} {box}")
            (labels/f"{src.stem}.txt").write_text("\n".join(mapped),encoding="utf-8")
        yaml=root/"dataset.yaml"
        # YAML accepts JSON flow sequences; using a list preserves integer indices.
        yaml.write_text(f"path: {root.as_posix()}\ntrain: images/val\nval: images/val\nnames: {json.dumps(list(model.names.values()))}\n",encoding="utf-8")
        for resolution in (640,960):
            result=model.val(data=str(yaml),imgsz=resolution,batch=2,device=0,workers=0,classes=list(COCO),project=str(OUT),name=f"a0_{resolution}",plots=False)
            detail=dict(metrics=result.results_dict,classes=result.box.ap_class_index.tolist(),ap=result.box.ap.tolist(),ap50=result.box.ap50.tolist())
            (OUT/f"a0_{resolution}.json").write_text(json.dumps(detail,indent=2),encoding="utf-8")
    elif args.run.startswith("lighting_"):
        run = args.run.removeprefix("lighting_")
        control = run == "a0"
        detector = model if control else YOLO(OUT / run / "weights" / "best.pt")
        root = SOURCE / "coco_control" if control else SOURCE
        classes = list(COCO) if control else list(range(5))
        for resolution in (640, 960):
            for group in ("day", "dark"):
                name = f"{run}_{group}_{resolution}"
                result = detector.val(data=str(root/f"val_{group}.yaml"), imgsz=resolution,
                                      batch=2, device=0, workers=0, classes=classes,
                                      project=str(OUT), name=name, plots=False)
                details = {
                    "metrics": result.results_dict,
                    "classes": [detector.names[int(i)] for i in result.box.ap_class_index],
                    "ap": result.box.ap.tolist(),
                    "ap50": result.box.ap50.tolist(),
                }
                (OUT/f"{name}.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
                curves = lighting_curves(detector, SOURCE, group, resolution)
                (OUT/f"{name}_curves.json").write_text(json.dumps(curves), encoding="utf-8")
                if not control:
                    baseline_path = OUT / f"a0_{group}_{resolution}_curves.json"
                    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
                    comparison = {c: matched_precision(baseline[c], curve) for c, curve in curves.items()}
                    (OUT/f"{name}_small_recall.json").write_text(
                        json.dumps(comparison, indent=2), encoding="utf-8")
    elif args.run.startswith("eval_"):
        run = args.run.removeprefix("eval_")
        trained = YOLO(OUT / run / "weights" / "best.pt")
        for resolution in (640, 960):
            result = trained.val(data=str(SOURCE/"dataset.yaml"), imgsz=resolution,
                                 batch=2, device=0, workers=0, project=str(OUT),
                                 name=f"{run}_eval_{resolution}", plots=False)
            detail = dict(metrics=result.results_dict, classes=result.box.ap_class_index.tolist(),
                          ap=result.box.ap.tolist(), ap50=result.box.ap50.tolist(),
                          class_names=list(trained.names.values()))
            (OUT/f"{run}_eval_{resolution}.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
        for phase in (("lighting_a0", "lighting_b1") if run == "b1" else ("lighting_b2",)):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), phase], check=True)
        subprocess.run([sys.executable, str(Path(__file__).with_name("summarize_bdd_finetune.py"))], check=True)
        if run == "b2":
            subprocess.run([sys.executable, str(Path(__file__).with_name("select_campusflow_candidates.py"))], check=True)
            subprocess.run([sys.executable, str(Path(__file__).with_name("confirm_bdd_dark_thresholds.py"))], check=True)
    else:
        smoke=args.run=="smoke"
        dataset = SOURCE.with_name("pilot_bdd_visdrone_screened_4096_512") if args.run=="b2" else SOURCE
        model.train(data=str(dataset/"dataset.yaml"),epochs=1 if smoke else 20,
                    fraction=.0625 if smoke else 1.,imgsz=640,batch=args.batch or 2,device=0,workers=args.workers or 0,
                    amp=True,seed=42,optimizer="AdamW",lr0=.001,close_mosaic=0 if smoke else 5,
                    project=str(OUT),name=args.run,plots=False)


if __name__=="__main__":
    main()









"""Run controlled 640 and 960 continuations from one fine-tuned checkpoint."""
import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from inventory_campusflow_test import OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", required=True,type=int)
    parser.add_argument("--batch",default=2,type=int)
    parser.add_argument("--workers",default=2,type=int)
    parser.add_argument("--dry-run",action="store_true")
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_","").replace("-","").isalnum():
        parser.error("Use an ASCII run name containing letters, digits, underscores or hyphens")
    if not args.checkpoint.is_file() or not args.dataset.is_file():
        parser.error("Checkpoint and dataset YAML must exist")
    if args.epochs < 1 or args.batch < 1 or args.workers < 0:
        parser.error("Epochs and batch must be positive and workers non-negative")
    folder = OUT/args.name
    params = dict(data=str(args.dataset.resolve()),epochs=args.epochs,batch=args.batch,
                  workers=args.workers,device=0,amp=True,seed=42,deterministic=True,
                  optimizer="AdamW",lr0=.001,close_mosaic=min(5,args.epochs-1),
                  patience=args.epochs+1,project=str(folder),plots=False,exist_ok=False)
    manifest = dict(checkpoint=str(args.checkpoint.resolve()),training=params,
                    resolutions=[640,960],evaluation_resolution=960)
    if args.dry_run:
        print(json.dumps(manifest,indent=2))
        return

    from ultralytics import YOLO
    from predict_frozen_campusflow import sha256

    folder.mkdir(exist_ok=False)
    manifest["checkpoint_sha256"] = sha256(args.checkpoint)
    manifest["dataset_yaml_sha256"] = sha256(args.dataset)
    (folder/"recipe.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    def status(stage, done):
        now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
        target = folder/"C1_PROGRESS.md"
        temp = target.with_suffix(".tmp")
        temp.write_text(f"# C1 · Đối chứng 640 và 960\n\n{stage} · {done}/{args.epochs*2} epoch · {now}\n",
                        encoding="utf-8")
        for attempt in range(8):
            try:
                temp.replace(target)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(.15)
        print(stage,flush=True)

    done = 0
    try:
        for index,resolution in enumerate(manifest["resolutions"]):
            tag = str(resolution)
            status(f"Đang khởi tạo train {tag}",done)
            detector = YOLO(str(args.checkpoint))

            def after_epoch(trainer):
                nonlocal done
                done = index*args.epochs+trainer.epoch+1
                status(f"Đang train {tag}",done)

            detector.add_callback("on_fit_epoch_end",after_epoch)
            detector.train(imgsz=resolution,name=tag,**params)
            done = (index+1)*args.epochs
            weights = folder/tag/"weights/best.pt"
            status(f"Đang chấm checkpoint {tag} ở 960",done)
            result = YOLO(str(weights)).val(data=params["data"],imgsz=960,batch=args.batch,
                                            workers=args.workers,device=0,plots=False,
                                            project=str(folder),name=f"eval_{tag}_960")
            report = dict(metrics=result.results_dict,ap=result.box.ap.tolist(),
                          ap50=result.box.ap50.tolist(),class_ids=result.box.ap_class_index.tolist(),
                          best_sha256=sha256(weights))
            (folder/f"eval_{tag}_960.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        status("Hoàn tất",done)
    except Exception:
        status("Dừng do lỗi",done)
        raise


if __name__ == "__main__":
    main()

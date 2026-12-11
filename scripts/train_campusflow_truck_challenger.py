"""Fine-tune a YOLO26m truck-focused challenger on external BDD and VisDrone."""
import json
import os
import random
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ultralytics import YOLO

from audit_campusflow_v2_baseline import OUTPUT, ROOT

DATASET_ROOT=Path(os.environ["LOCALAPPDATA"])/"CampusFlowMOT/bdd100k"
RUN=OUTPUT/"truck_finetune"
EPOCHS=5


def write_progress(stage,epoch=0,batch=None,seconds=None):
    now=datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    pending=RUN/"PROGRESS.tmp"
    extra="" if batch is None else f" · batch {batch}"
    if seconds is not None:
        extra+=f" · {seconds:.0f}s elapsed"
    pending.write_text(f"# Truck fine-tune\n\n{stage} · epoch {epoch}/{EPOCHS}{extra} · {now}\n\n"
                       "[Output](stdout.log) · [Errors](stderr.log)\n",encoding="utf8")
    pending.replace(RUN/"PROGRESS.md")


def select():
    bdd=DATASET_ROOT/"pilot_4096_512"
    mix=DATASET_ROOT/"pilot_bdd_visdrone_4096_512"
    rng=random.Random(42)
    train=[]
    selected=set()
    class_counts=Counter()
    for dataset,body,fallback in ((bdd,850,250),(mix,450,200)):
        pool={True:[],False:[]}
        for path in sorted((dataset/"images/train").glob("*.jpg")):
            if path.stem in selected:
                continue
            labels=dataset/"labels/train"/(path.stem+".txt")
            if not labels.is_file():
                continue
            cats=[int(line.split()[0]) for line in labels.read_text().splitlines() if line.strip()]
            if dataset==mix and (bdd/"images/train"/path.name).exists():
                continue
            if 4 not in cats and not set(cats).intersection((2,3)):
                continue
            pool[4 in cats].append((path,cats))
        picked=[]
        for has_truck,limit in ((True,body),(False,fallback)):
            picked+=rng.sample(pool[has_truck],min(limit,len(pool[has_truck])))
        for path,cats in picked:
            train.append(path)
            selected.add(path.stem)
            class_counts.update(cats)
    val=sorted((bdd/"images/val").glob("*.jpg"))
    if selected.intersection(p.stem for p in val) or class_counts[4]<1000:
        raise ValueError("Dataset split or truck support invalid")
    for key,paths in (("train",train),("val",val)):
        (RUN/f"{key}.txt").write_text("\n".join(p.as_posix() for p in paths)+"\n",encoding="utf8")
    (RUN/"dataset.yaml").write_text(
        f"path: {RUN.as_posix()}\ntrain: train.txt\nval: val.txt\n"
        "names: [person, motorcycle, car, bus, truck]\n",encoding="utf8")
    meta=dict(train_images=len(train),val_images=len(val),train_class_counts=class_counts,
              recipe=dict(epochs=EPOCHS,imgsz=640,batch=8,seed=42,lr0=.001,freeze=10))
    (RUN/"data_summary.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(meta,flush=True)


def main():
    start=time.perf_counter()
    try:
        select()
        write_progress("Loading YOLO26m")
        model=YOLO(str(ROOT.parents[3]/"yolo26m.pt"))
        seen=0
        def batch_end(trainer):
            nonlocal seen
            seen+=1
            if seen%20==0:
                write_progress("Training",trainer.epoch+1,seconds=time.perf_counter()-start,batch=seen)
        def epoch_end(trainer):
            write_progress("Epoch saved",trainer.epoch+1,seconds=time.perf_counter()-start,batch=seen)
        model.add_callback("on_train_batch_end",batch_end)
        model.add_callback("on_fit_epoch_end",epoch_end)
        model.train(data=str(RUN/"dataset.yaml"),epochs=EPOCHS,imgsz=640,batch=8,device=0,
                    workers=0,amp=True,seed=42,optimizer="AdamW",lr0=.001,freeze=10,
                    mosaic=.20,mixup=0,close_mosaic=1,project=str(RUN),name="training",plots=False)
        if not (RUN/"training/weights/best.pt").is_file():
            raise ValueError("Training did not leave a best checkpoint")
        write_progress("Training complete",EPOCHS,seconds=time.perf_counter()-start)
    except Exception:
        write_progress("Training failed. See stderr.log")
        raise


if __name__=="__main__":
    main()

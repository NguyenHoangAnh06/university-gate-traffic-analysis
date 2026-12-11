"""Build comparable BDD evaluation tables from completed runs only."""
import csv
import json
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/"reports/finetune_bdd_pilot"
FIVE=("person","motorcycle","car","bus","truck")
COCO={0:"person",2:"car",3:"motorcycle",5:"bus",7:"truck"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write(name, rows):
    if not rows:
        return
    path=OUT/name
    temp=path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    baseline={}
    scores=[]
    recall=[]
    for run in ("a0","b1","b2"):
        for size in (640,960):
            for group in ("all","day","dark"):
                name=(f"{run}_{size}" if run=="a0" else f"{run}_eval_{size}") if group=="all" else f"{run}_{group}_{size}"
                payload=read(OUT/f"{name}.json")
                if payload is None:
                    continue
                keys=payload["classes"]
                if group!="all":
                    classes=keys
                elif run=="a0":
                    classes=[COCO[i] for i in keys]
                else:
                    classes=[payload["class_names"][i] for i in keys]
                if set(classes)!=set(FIVE):
                    raise ValueError(f"{name}: unexpected classes {classes}")
                metrics=payload["metrics"]
                values=[("macro",metrics["metrics/mAP50(B)"],metrics["metrics/mAP50-95(B)"])]
                values.extend(zip(classes,payload["ap50"],payload["ap"],strict=True))
                for category,ap50,ap in values:
                    key=(size,group,category)
                    if run=="a0":
                        baseline[key]=(ap50,ap)
                    control=baseline.get(key)
                    scores.append(dict(run=run,imgsz=size,lighting=group,category=category,ap50=ap50,ap50_95=ap,
                                       ap50_95_delta_vs_a0_pp=None if control is None else 100*(ap-control[1])))
                operating=read(OUT/f"{name}_small_recall.json") if run!="a0" and group!="all" else None
                for category,data in (operating or {}).items():
                    before=data.get("control") or {}
                    after=data.get("candidate") or {}
                    delta=data.get("small_recall_delta")
                    recall.append(dict(run=run,imgsz=size,lighting=group,category=category,precision_floor=data["precision_floor"],
                                       small_references=before.get("small_refs"),a0_small_recall=before.get("small_recall"),
                                       candidate_conf=after.get("conf"),candidate_precision=after.get("precision"),
                                       candidate_small_recall=after.get("small_recall"),
                                       small_recall_delta_pp=None if delta is None else 100*delta))
    write("bdd_ap_comparison.csv",scores)
    write("bdd_matched_precision_comparison.csv",recall)
    print(f"BDD validation: {len(scores)} AP rows, {len(recall)} matched-precision rows.")


if __name__=="__main__":
    main()

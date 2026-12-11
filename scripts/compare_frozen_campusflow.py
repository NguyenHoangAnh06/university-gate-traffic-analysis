"""Compare fully scored frozen runs against the same CampusFlow A0."""
import argparse
import csv
import json
import re
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/"reports/finetune_bdd_pilot"
METRICS=("precision","recall","f1","small_recall","medium_recall","large_recall")


def load_scores(run):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",run):
        raise ValueError(f"Invalid run name: {run}")
    root=OUT/"campusflow_final_predictions"/run
    with (root/"operating_metrics.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    data={(r["group"],r["detection_class"]):r for r in rows}
    if len(data)!=len(rows):
        raise ValueError(f"Repeated score key: {run}")
    ap=json.loads((root/"average_precision.json").read_text(encoding="utf-8"))
    timing=json.loads((root/"timing.json").read_text(encoding="utf-8"))
    return data,ap,timing


def delta(after,before):
    return 100*(float(after)-float(before)) if after not in ("",None) and before not in ("",None) else None


def write_csv(name, rows):
    target=OUT/"candidate_selection"/name
    target.parent.mkdir(exist_ok=True)
    temp=target.with_suffix(".partial")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(target)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a0")
    parser.add_argument("candidates",nargs="+")
    args=parser.parse_args()
    lock=json.loads((OUT/"campusflow_test_lock.json").read_text(encoding="utf-8"))
    expected={v["video"]:v["frames"] for v in lock["videos"]}
    classes=("person","motorcycle","car","bus","truck")
    groups=set(expected)|{"all","day","dark"}
    keys={(g,c) for g in groups for c in classes}
    def validated(run):
        scores,ap,timing=load_scores(run)
        assert set(scores)==keys,(run,"incomplete score groups")
        assert len(timing)==len(expected) and {r["video"]:r["frames"] for r in timing}==expected,(run,"timing frame mismatch")
        assert set(ap)=={"all","day","dark"},(run,"missing AP slice")
        assert sum(int(scores["all",c]["tp"])+int(scores["all",c]["fn"]) for c in classes)==lock["label_boxes"]
        return scores,ap,timing
    base,base_ap,base_timing=validated(args.a0)
    operating=[]
    ap_rows=[]
    for name in args.candidates:
        candidate,ap,timing=validated(name)
        for key,a in candidate.items():
            b=base[key]
            for s in ("small","medium","large"):
                assert a[f"{s}_gt"]==b[f"{s}_gt"], (name,key,s)
            operating.append(dict(candidate=name,baseline=args.a0,group=key[0],detection_class=key[1],
                                  small_gt=int(a["small_gt"]),small_tp_a0=int(b["small_tp"]),small_tp_candidate=int(a["small_tp"]),
                                  class_fp_a0=int(b["fp"]),class_fp_candidate=int(a["fp"]),
                                  **{f"{metric}_delta_pp":delta(a[metric],b[metric]) for metric in METRICS}))
        for group,data in ap.items():
            for clazz,new,old in [("macro",data,base_ap[group])]+[(c,data["per_class"][c],base_ap[group]["per_class"][c]) for c in classes]:
                k="map50_95" if clazz=="macro" else "ap50_95"
                ap_rows.append(dict(candidate=name,baseline=args.a0,group=group,detection_class=clazz,
                                    ap50_95_before=old[k],ap50_95_after=new[k],ap50_95_delta_pp=delta(new[k],old[k])))
        print(name,"seconds",round(sum(t["elapsed_seconds"] for t in timing),1),
              "A0 seconds",round(sum(t["elapsed_seconds"] for t in base_timing),1),flush=True)
    write_csv("campusflow_operating_comparison.csv",operating)
    write_csv("campusflow_ap_comparison.csv",ap_rows)


if __name__=="__main__":
    main()

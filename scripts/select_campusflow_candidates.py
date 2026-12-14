"""Rank completed BDD screen candidates and freeze the eligible CampusFlow runs."""
import json
from pathlib import Path

from predict_frozen_campusflow import CLASSES, OUT, PROJECT, sha256
from score_bdd_small_recall import matched_precision

FOCUS=("person","motorcycle")
SIZES=(640,960)
RUNS=("b1","b2")
GAIN=.05
MAX_DAY_DROP=.02


def get(name):
    path=OUT/name
    return json.loads(path.read_text(encoding="utf-8"))


def map50_95(name):
    return get(name)["metrics"]["metrics/mAP50-95(B)"]


def make_config(run, size, evidence, confidence=None):
    weights=PROJECT.parent/"yolo26m.pt" if run=="a0" else OUT/run/"weights/best.pt"
    choices={c:{"confidence":(confidence or {}).get(c,.25),"extra_nms_iou":None} for c in CLASSES}
    return dict(run_id=f"{run}_{size}_bdd_locked",imgsz=size,weights=weights.as_posix(),
                weights_sha256=sha256(weights),selection_evidence=evidence,
                operating_points=choices,batch=4,max_det=300,inference_iou=.70)


def main():
    # All inputs come from external validation. CampusFlow metrics are never read here.
    baseline_day=map50_95("a0_day_960.json")
    baseline_dark=get("a0_dark_960_curves.json")
    summary=[]
    for run in RUNS:
        for size in SIZES:
            evidence=f"{run}_dark_{size}_curves.json"
            curves=get(evidence)
            points={c:matched_precision(baseline_dark[c],curves[c]) for c in FOCUS}
            delta={c:points[c].get("small_recall_delta") for c in FOCUS}
            day=map50_95(f"{run}_day_{size}.json")-baseline_day
            failed=[f"{c}_small_recall" for c in FOCUS if delta[c] is None or delta[c]<GAIN]
            if day < -MAX_DAY_DROP:
                failed.append("day_map50_95")
            summary.append(dict(run=run,imgsz=size,dark_small_recall_delta=delta,day_map50_95_delta_vs_a0_960=day,
                                failed=failed,qualification="BDD external validation screen",
                                source=evidence,operating_points=points))
    eligible=[r for r in summary if not r["failed"]]
    eligible.sort(key=lambda r:(-min(r["dark_small_recall_delta"].values()),-r["day_map50_95_delta_vs_a0_960"],r["imgsz"],r["run"]))
    selected=eligible[:2]
    folder=OUT/"candidate_selection"
    folder.mkdir(exist_ok=True)
    decision=dict(dev="BDD100K selected validation; not a fixed-camera or CampusFlow validation",
                  stage="screening",dark_precision_reference="pretrained A0 at 960 and confidence 0.25",
                  day_ap_reference="pretrained A0 at 960",minimum_small_recall_gain=GAIN,max_day_ap_drop=MAX_DAY_DROP,
                  cases=summary,eligible_candidates=selected,
                  note="An empty eligible set does not establish readiness for final CampusFlow scoring.")
    (folder/"bdd_screen.json").write_text(json.dumps(decision,indent=2),encoding="utf-8")
    if selected:
        control=make_config("a0",960,["a0_dark_960_curves.json","a0_day_960.json"])
        (folder/"a0_960_config.json").write_text(json.dumps(control,indent=2),encoding="utf-8")
    for row in selected:
        run,size=row["run"],row["imgsz"]
        source=row["operating_points"]
        confidence={c:source[c]["candidate"]["conf"] for c in FOCUS}
        config=make_config(run,size,["a0_dark_960_curves.json",row["source"],f"{run}_day_{size}.json"],confidence)
        (folder/f"{run}_{size}_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    print(f"BDD screen: {len(selected)} eligible candidate(s); no CampusFlow scores used.")


if __name__=="__main__":
    main()

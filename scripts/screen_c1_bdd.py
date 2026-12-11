"""Check the two C1 resolution continuations against the frozen BDD gate."""
import json
from datetime import datetime, timedelta, timezone

from ultralytics import YOLO

from inventory_campusflow_test import OUT
from prepare_c2_sampler import SOURCE
from score_bdd_small_recall import FOCUS, lighting_curves, matched_precision

ROOT = OUT/"c1_b1_exploratory"
FOLDER = ROOT/"screen"


def progress(stage, done):
    now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    (FOLDER/"PROGRESS.md").write_text(
        f"# C1 · Kiểm tra sáng/tối trên BDD\n\n{stage} · {done}/2 checkpoint · {now}\n\n"
        "[Log chạy](stdout.log) · [Log lỗi](stderr.log)\n",encoding="utf-8")


def main():
    a0 = json.loads((OUT/"a0_dark_960_curves.json").read_text())
    day_base = json.loads((OUT/"a0_day_960.json").read_text())["metrics"]["metrics/mAP50-95(B)"]
    policy = json.loads((OUT/"candidate_selection/bdd_screen.json").read_text())
    done = 0
    try:
        for size in (640,960):
            progress(f"Đang chấm checkpoint train {size}",done)
            model = YOLO(str(ROOT/str(size)/"weights/best.pt"))
            curves = lighting_curves(model,SOURCE,"dark",960)
            points = {label:matched_precision(a0[label],curves[label]) for label in FOCUS}
            day = model.val(data=str(SOURCE/"val_day.yaml"),imgsz=960,batch=2,device=0,workers=2,
                            plots=False,project=str(FOLDER),name=f"day_{size}")
            ap = day.results_dict["metrics/mAP50-95(B)"]
            delta = ap-day_base
            gains = {label:point.get("small_recall_delta") for label,point in points.items()}
            failed = [label for label,gain in gains.items()
                      if gain is None or gain < policy["minimum_small_recall_gain"]]
            if delta < -policy["max_day_ap_drop"]:
                failed.append("day_map50_95")
            report = dict(train_size=size,day_ap=ap,day_delta_vs_a0=delta,dark_small_recall_gain=gains,
                          failed=failed,operating_points=points)
            (FOLDER/f"train_{size}.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
            done += 1
        progress("Hoàn tất",done)
    except Exception:
        progress("Dừng do lỗi",done)
        raise


if __name__ == "__main__":
    main()

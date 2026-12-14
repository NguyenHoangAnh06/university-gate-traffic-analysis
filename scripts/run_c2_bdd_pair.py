"""Screen the C2 BDD sampler against an equal-budget B1 continuation."""
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ultralytics import YOLO

from inventory_campusflow_test import OUT
from prepare_c2_sampler import SOURCE
from predict_frozen_campusflow import sha256
from score_bdd_small_recall import FOCUS, lighting_curves, matched_precision

ROOT = OUT/"c2_bdd_exploratory"
EPOCHS = 3


def status(stage, done):
    now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    target = ROOT/"C2_PROGRESS.md"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(f"# C2 · Thử sampler bus/truck trên BDD\n\n{stage} · {done}/{2*EPOCHS} epoch · {now}\n\n"
                         "[Log chạy](stdout.log) · [Log lỗi](stderr.log)\n",encoding="utf-8")
    for attempt in range(8):
        try:
            temporary.replace(target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.15)


def main():
    materialized = json.loads((OUT/"c2_sampler_bdd_dry_run/materialized.json").read_text())
    initial = OUT/"b1/weights/best.pt"
    params = dict(imgsz=640,epochs=EPOCHS,batch=4,device=0,workers=2,amp=True,seed=42,
                  deterministic=True,optimizer="AdamW",lr0=.001,close_mosaic=1,
                  project=str(ROOT),exist_ok=False,plots=False)
    recipe = dict(scope="Exploratory BDD continuation. B1 is not a qualified CampusFlow winner.",
                  checkpoint_sha256=sha256(initial),checkpoint=str(initial),
                  manifest_sha256=materialized["manifest_sha256"],
                  yaml_sha256={k:sha256(Path(v)) for k,v in materialized["yaml"].items()},
                  training=params)
    (ROOT/"recipe.json").write_text(json.dumps(recipe,indent=2),encoding="utf-8")
    a0_curves = json.loads((OUT/"a0_dark_960_curves.json").read_text())
    a0_day = json.loads((OUT/"a0_day_960.json").read_text())["metrics"]["metrics/mAP50-95(B)"]
    screen = json.loads((OUT/"candidate_selection/bdd_screen.json").read_text())
    done = 0
    try:
        for index,role in enumerate(("control","treatment")):
            status(f"Đang khởi tạo train {role}",done)
            detector = YOLO(str(initial))

            def after_epoch(trainer):
                nonlocal done
                done = index*EPOCHS+trainer.epoch+1
                status(f"Đang train {role}",done)

            detector.add_callback("on_fit_epoch_end",after_epoch)
            detector.train(data=materialized["yaml"][role],name=role,**params)
            done = (index+1)*EPOCHS
            status(f"Đang chấm {role} trên cùng 512 ảnh BDD",done)
            weights = ROOT/role/"weights/best.pt"
            best = YOLO(str(weights))
            result = best.val(data=materialized["yaml"]["control"],imgsz=960,
                                            batch=2,device=0,workers=2,plots=True,
                                            project=str(ROOT),name=f"eval_{role}_960")
            report = dict(metrics=result.results_dict,ap=result.box.ap.tolist(),
                          ap50=result.box.ap50.tolist(),class_ids=result.box.ap_class_index.tolist(),
                          confusion_matrix=result.confusion_matrix.matrix.tolist(),
                          best_sha256=sha256(weights))
            (ROOT/f"eval_{role}_960.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
            status(f"Đang kiểm tra recall tối và AP sáng · {role}",done)
            curves = lighting_curves(best,SOURCE,"dark",960)
            comparisons = {label:matched_precision(a0_curves[label],curves[label]) for label in FOCUS}
            day = best.val(data=str(SOURCE/"val_day.yaml"),imgsz=960,batch=2,device=0,workers=2,
                           plots=False,project=str(ROOT),name=f"eval_{role}_day_960")
            day_ap = day.results_dict["metrics/mAP50-95(B)"]
            dark_gain = {label:point.get("small_recall_delta") for label,point in comparisons.items()}
            day_delta = day_ap-a0_day
            failed = [f"{label}_small_recall" for label,gain in dark_gain.items()
                      if gain is None or gain < screen["minimum_small_recall_gain"]]
            if day_delta < -screen["max_day_ap_drop"]:
                failed.append("day_map50_95")
            assessment = dict(scope="BDD Dev screen; separate fixed-camera evaluation is required.",
                              dark_small_recall=dark_gain,day_ap50_95=day_ap,
                              day_delta_vs_a0_960=day_delta,failed=failed,operating_points=comparisons)
            (ROOT/f"screen_{role}_960.json").write_text(json.dumps(assessment,indent=2),encoding="utf-8")
        status("Đang chấm đối chứng camera cố định MIO-TCD",done)
        subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("score_c2_mio_camera.py"))],check=True)
        status("Hoàn tất",done)
    except Exception:
        status("Dừng do lỗi",done)
        raise


if __name__ == "__main__":
    main()

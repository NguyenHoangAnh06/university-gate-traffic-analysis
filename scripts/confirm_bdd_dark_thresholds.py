"""Check frozen operating points on BDD dark images excluded from pilot tuning."""
import json
import os
from pathlib import Path

from ultralytics import YOLO

from score_bdd_small_recall import FOCUS, lighting_curves

OUT=Path(__file__).resolve().parents[1]/"reports/finetune_bdd_pilot"
DEV=Path(os.environ["LOCALAPPDATA"])/"CampusFlowMOT/bdd100k/additional_dark_val_512"


def operating_point(curve, confidence):
    return next((p for p in reversed(curve) if p["conf"]>=confidence),None)


def main():
    folder=OUT/"candidate_selection"
    screen=json.loads((folder/"bdd_screen.json").read_text(encoding="utf-8"))
    if not screen["eligible_candidates"]:
        print("No candidates passed the BDD screen. Confirmation was skipped.",flush=True)
        return
    files=[folder/"a0_960_config.json"]
    files.extend(folder/f"{r['run']}_{r['imgsz']}_config.json" for r in screen["eligible_candidates"])
    collected={}
    for file in files:
        config=json.loads(file.read_text(encoding="utf-8"))
        run=config["run_id"]
        curves=lighting_curves(YOLO(config["weights"]),DEV,"dark",config["imgsz"])
        collected[run]={c:operating_point(curves[c],config["operating_points"][c]["confidence"]) for c in FOCUS}
        print(run,collected[run],flush=True)
    (folder/"bdd_dark_confirmation.json").write_text(json.dumps(collected,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

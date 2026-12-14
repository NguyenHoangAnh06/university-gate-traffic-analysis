"""Run the exploratory B3 CampusFlow benchmark with dev-frozen confidence."""
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from inventory_campusflow_test import OUT
from predict_frozen_campusflow import sha256


def main():
    root = OUT/"b3_rlivit"/"campusflow_exploratory"
    training = root.parent/"training"
    scripts = Path(__file__).resolve().parent
    run = "b3_960_exploratory"

    def status(stage):
        now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
        (root/"PROGRESS.md").write_text(
            f"# B3 · CampusFlow\n\n{stage} · {now}\n\n"
            "[Log theo video và nhóm AP](stdout.log) · [Log lỗi](stderr.log)\n", encoding="utf-8")

    try:
        dev = json.loads((training/"dev_comparison.json").read_text())["B3"]
        weights = training/"fit/weights/best.pt"
        digest = sha256(weights)
        if digest != json.loads((training/"B3.json").read_text())["weights_sha256"]:
            raise ValueError("B3 checkpoint differs from the scored dev checkpoint")
        config = json.loads((OUT/"candidate_selection/campusflow_exploratory/a0.json").read_text())
        config.update(run_id=run, weights=str(weights), weights_sha256=digest,
                      selection_evidence=["b3_rlivit/training/dev_comparison.json"],
                      evaluation_scope="Exploratory frozen B3 despite R-LiViT dev screen failure",
                      bdd_failed_criteria=[],rlivit_failed_criteria=dev["failed"])
        for label, item in dev["night_matched_precision"].items():
            if item["candidate"] is not None:
                config["operating_points"][label]["confidence"] = item["candidate"]["conf"]
        path = root/"config.json"
        path.write_text(json.dumps(config,indent=2),encoding="utf-8")
        status("Đang detect 21.927 frame trên 11 clip")
        subprocess.run([sys.executable,"-u",str(scripts/"predict_frozen_campusflow.py"),str(path)],check=True)
        status("Đang tính F1 và AP theo nhóm")
        subprocess.run([sys.executable,"-u",str(scripts/"score_frozen_campusflow.py"),run],check=True)
        status("Hoàn tất")
    except Exception:
        status("Dừng do lỗi")
        raise


if __name__ == "__main__":
    main()

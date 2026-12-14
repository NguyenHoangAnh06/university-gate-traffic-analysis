"""Run the user-requested exploratory CampusFlow benchmark sequentially."""
import json
import subprocess
import sys
from pathlib import Path

from select_campusflow_candidates import FOCUS, OUT, make_config

SCRIPTS = Path(__file__).resolve().parent


def main():
    folder = OUT / "candidate_selection"
    screen = json.loads((folder / "bdd_screen.json").read_text(encoding="utf-8"))
    explore = folder / "campusflow_exploratory"
    explore.mkdir(exist_ok=False)
    ids = []
    for run in ("a0", "b1", "b2"):
        case = next((r for r in screen["cases"] if r["run"] == run and r["imgsz"] == 960), None)
        thresholds = {}
        evidence = ["a0_dark_960_curves.json", "bdd_screen.json"]
        if case:
            evidence.append(case["source"])
            for name in FOCUS:
                point = case["operating_points"][name].get("candidate")
                if point is not None:
                    thresholds[name] = point["conf"]
        config = make_config(run, 960, evidence, thresholds)
        config["run_id"] = f"{run}_960_exploratory"
        config["evaluation_scope"] = "exploratory despite BDD screen; no CampusFlow threshold tuning"
        config["bdd_failed_criteria"] = case["failed"] if case else []
        (explore / f"{run}.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        ids.append(config["run_id"])
        print(run, config["operating_points"], flush=True)
    for run, run_id in zip(("a0", "b1", "b2"), ids, strict=True):
        print("Starting", run_id, flush=True)
        subprocess.run([sys.executable, "-u", str(SCRIPTS/"predict_frozen_campusflow.py"), str(explore/f"{run}.json")], check=True)
        subprocess.run([sys.executable, "-u", str(SCRIPTS/"score_frozen_campusflow.py"), run_id], check=True)
    subprocess.run([sys.executable, "-u", str(SCRIPTS/"compare_frozen_campusflow.py"), *ids], check=True)


if __name__ == "__main__":
    main()

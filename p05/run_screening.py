"""Run the three approved seed-42 experiments sequentially in separate processes."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from p05.resources import log_resources
from p05.storage import configure_project_storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved", action="store_true")
    parser.add_argument("--wandb-offline", action="store_true")
    args = parser.parse_args()
    if not args.approved:
        parser.error("Training configuration approval is required")
    config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    if config["epochs"] != 5 or config["seeds"] != [42]:
        parser.error("This screening requires five epochs and only seed 42")
    configure_project_storage(config["storage"])
    storage = Path(config["storage"])
    root = storage / "screening"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "status.json").exists() or any(
        (storage / "runs" / f"{experiment}-seed42" / "events.jsonl").exists()
        for experiment in ("IG01", "IG02", "IG03")
    ):
        parser.error("Archive the previous screening and logs before starting a fresh run")
    resources = root / "resources.jsonl"
    state = {"seed": 42, "epochs": 5, "completed": []}

    def status(**fields):
        state.update(fields, timestamp=datetime.now(timezone.utc).isoformat())
        temporary = root / "status.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(root / "status.json")
        print(state, flush=True)

    for experiment in ("IG01", "IG02", "IG03"):
        status(state="RUNNING", active=experiment)
        command = [sys.executable, "-B", "-m", "p05.pipeline", experiment, "--seed", "42", "--approved"]
        if args.wandb_offline:
            command.append("--wandb-offline")
        log_resources(resources, experiment, "start")
        with subprocess.Popen(command) as process:
            while True:
                try:
                    exit_code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    log_resources(resources, experiment, "active")
        log_resources(resources, experiment, "exit")
        if exit_code:
            events_path = storage / "runs" / f"{experiment}-seed42" / "events.jsonl"
            events = events_path.read_text(encoding="utf-8").splitlines() if events_path.is_file() else []
            reason = None
            for line in reversed(events):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event") == "stopped":
                    reason = row["reason"]
                    break
            if reason is None and (root / "errors.log").is_file():
                errors = (root / "errors.log").read_text(encoding="utf-8", errors="replace").splitlines()
                reason = next((line.strip() for line in reversed(errors) if "Error:" in line), None)
            status(state="STOPPED", exit_code=exit_code, reason=reason)
            return exit_code
        state["completed"].append(experiment)
    status(state="REPORTING", active=None)
    result = subprocess.run([sys.executable, "-B", "-m", "p05.summarize"], check=False)
    status(state="COMPLETED" if result.returncode == 0 else "REPORT_FAILED", exit_code=result.returncode)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())

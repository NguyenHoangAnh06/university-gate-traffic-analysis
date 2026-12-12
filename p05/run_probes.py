"""Screen isolated numerical changes near the known IG01 failure."""

import json
from pathlib import Path
import subprocess
import sys

from p05.resources import log_resources
from p05.storage import configure_project_storage


def main():
    config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    storage = Path(config["storage"])
    configure_project_storage(storage)
    root = storage / "probes"
    root.mkdir(exist_ok=True)
    state = {"trials": {}, "selected": None}

    def write_status(**fields):
        state.update(fields)
        temporary = root / "status.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(root / "status.json")

    for trial in ("bf16", "fp32", "lr", "clip"):
        if trial == "clip":
            baseline = (root / "bf16/events.jsonl").read_text(encoding="utf-8").splitlines()
            records = [json.loads(line) for line in baseline]
            if not any(row["event"] == "nonfinite_gradient" or row.get("gradient_norm", 0) >= 10
                       for row in records):
                break
        write_status(state="RUNNING", active=trial)
        log_resources(root / "resources.jsonl", trial, "start")
        command = [sys.executable, "-B", "-m", "p05.pipeline", "IG01", "--seed", "42",
                   "--approved", "--probe", trial]
        with subprocess.Popen(command) as process:
            while True:
                try:
                    exit_code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    log_resources(root / "resources.jsonl", trial, "active")
        log_resources(root / "resources.jsonl", trial, "exit")
        events_file = root / trial / "events.jsonl"
        events = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines()] if events_file.exists() else []
        passed = not exit_code and any(row["event"] == "probe_pass" and row["updates"] == 425 for row in events)
        reason = next((row["reason"] for row in reversed(events) if row["event"] == "stopped"), None)
        state["trials"][trial] = {"exit_code": exit_code, "passed": passed, "reason": reason}
        if passed and trial != "bf16":
            write_status(state="PASSED", selected=trial, active=None)
            return 0
        if not passed and (reason is None or "Storage safety stop" in reason):
            write_status(state="STOPPED", active=None)
            return 1
    write_status(state="NO_VERIFIED_CHANGE", active=None)
    return 1


if __name__ == "__main__":
    sys.exit(main())

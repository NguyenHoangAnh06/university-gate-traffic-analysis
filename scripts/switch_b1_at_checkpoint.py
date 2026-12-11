"""Switch a live B1 at the next durable epoch checkpoint and restore its queue."""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

SCRIPTS=Path(__file__).resolve().parent
OUT=SCRIPTS.parent/"reports/finetune_bdd_pilot"
STAGES={"b1":"run_bdd_finetune_pilot.py","b1_eval":"evaluate_b1_when_done.py","b2_queue":"run_b2_after_b1.py"}


def ps(command):
    return subprocess.check_output(["powershell.exe","-NoProfile","-Command",command],text=True).strip()


def processes():
    data=ps("Get-CimInstance Win32_Process | Select ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress")
    return {p["ProcessId"]:p for p in json.loads(data)}


def assert_identity(table,pid,marker):
    row=table.get(pid)
    if not row or marker not in (row["CommandLine"] or ""):
        raise RuntimeError(f"PID {pid} is missing or no longer belongs to {marker}")
    return row


def epochs():
    with (OUT/"b1/results.csv").open(encoding="utf-8-sig",newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def launch(stage,script,args):
    with (OUT/f"{stage}_optimized_stdout.log").open("ab") as out,(OUT/f"{stage}_optimized_stderr.log").open("ab") as err:
        p=subprocess.Popen([sys.executable,"-u",str(SCRIPTS/script),*args],stdout=out,stderr=err,
                           creationflags=subprocess.CREATE_NO_WINDOW)
    (OUT/f"{stage}.pid").write_text(str(p.pid)+"\n",encoding="ascii")
    return p


def main():
    ids={stage:int((OUT/f"{stage}.pid").read_text()) for stage in STAGES}
    start=epochs()
    if start>=19:
        print("Too near completion to switch.",flush=True)
        return
    checkpoint=OUT/"b1/weights/last.pt"
    print(f"Waiting for a durable checkpoint after epoch {start}.",flush=True)
    while True:
        assert_identity(processes(),ids["b1"],STAGES["b1"])
        count=epochs()
        if count>start:
            try:
                data=torch.load(checkpoint,map_location="cpu",weights_only=False)
            except (OSError,RuntimeError,EOFError):
                time.sleep(2)
                continue
            if data.get("epoch")==count-1 and data.get("optimizer") is not None:
                break
        time.sleep(12)
    if count>=20:
        return
    table=processes()
    for stage,pid in ids.items():
        assert_identity(table,pid,STAGES[stage])
    children=[p["ProcessId"] for p in table.values() if p["ParentProcessId"] == ids["b1"] and STAGES["b1"] in (p["CommandLine"] or "")]
    print(f"Epoch {count} checkpoint verified. Switching to batch 4, workers 2.",flush=True)
    for stage in ("b2_queue","b1_eval","b1"):
        subprocess.run(["taskkill.exe","/PID",str(ids[stage]),"/T","/F"],check=True)
    table=processes()
    if any(pid in table for pid in (ids["b1"],*children)):
        raise RuntimeError("Old trainer still present; refusing to start another GPU job.")
    # The resume guard reads the old, now exited PIDs. Update b1.pid after it has passed that check.
    with (OUT/"b1_optimized_stdout.log").open("ab") as out,(OUT/"b1_optimized_stderr.log").open("ab") as err:
        p=subprocess.Popen([sys.executable,"-u",str(SCRIPTS/STAGES["b1"]),"resume_b1","--batch","4","--workers","2"],
                           stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
    deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        if p.poll() is not None:
            raise RuntimeError(f"Optimized B1 exited at startup: {p.returncode}")
        if "B1 resume checkpoint loaded." in (OUT/"b1_optimized_stdout.log").read_text(encoding="utf-8",errors="replace"):
            break
        time.sleep(3)
    else:
        raise RuntimeError("Optimized B1 startup check timed out. Inspect the existing process before retrying.")
    (OUT/"b1.pid").write_text(str(p.pid)+"\n",encoding="ascii")
    launch("b1_eval",STAGES["b1_eval"],[])
    launch("b2_queue",STAGES["b2_queue"],[])
    print("Resumed B1 and restored both queue stages.",flush=True)


if __name__=="__main__":
    main()

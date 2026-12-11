"""Overlap CPU scoring with sequential GPU inference after the original A0 run."""
import ctypes
import subprocess
import sys
from pathlib import Path

SCRIPTS=Path(__file__).resolve().parent
OUT=SCRIPTS.parent/"reports/finetune_bdd_pilot"
IDS=[f"{run}_960_exploratory" for run in ("a0","b1","b2")]


def main():
    b1_pid=int(sys.argv[1])
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32]
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
    kernel.WaitForSingleObject.restype=ctypes.c_uint32
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.OpenProcess(0x00100000,False,b1_pid)
    scorer=None
    try:
        for i,run in enumerate(("b1","b2"),start=1):
            run_id=IDS[i]
            cfg=OUT/"candidate_selection/campusflow_exploratory"/f"{run}.json"
            if run == "b1":
                print("Waiting for existing B1 GPU inference",flush=True)
                if handle and kernel.WaitForSingleObject(handle,0xffffffff)!=0:
                    raise RuntimeError("Could not wait for B1 inference")
                if not (OUT/"campusflow_final_predictions"/run_id/"timing.json").is_file():
                    raise RuntimeError("Existing B1 inference did not complete")
            else:
                print("Starting",run_id,flush=True)
                subprocess.run([sys.executable,"-u",str(SCRIPTS/"predict_frozen_campusflow.py"),str(cfg)],check=True)
            if not (OUT/"campusflow_final_predictions"/IDS[0]/"average_precision.json").is_file():
                raise RuntimeError("A0 scoring did not produce AP")
            if scorer is not None and scorer.wait()!=0:
                raise RuntimeError("B1 scoring failed")
            print("Starting CPU scoring",run_id,flush=True)
            scorer=subprocess.Popen([sys.executable,"-u",str(SCRIPTS/"score_frozen_campusflow.py"),run_id])
        if scorer.wait()!=0:
            raise RuntimeError("B2 scoring failed")
        subprocess.run([sys.executable,"-u",str(SCRIPTS/"compare_frozen_campusflow.py"),*IDS],check=True)
    finally:
        if handle:
            kernel.CloseHandle(handle)


if __name__=="__main__":
    main()

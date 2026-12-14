"""Run B2 after B1 and its evaluation finish on the shared GPU."""
import ctypes
import json
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
OUT = SCRIPTS.parent / "reports/finetune_bdd_pilot"


def wait_for_pid(path):
    pid = int(path.read_text().strip())
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel.WaitForSingleObject.restype = ctypes.c_uint32
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        if ctypes.get_last_error() == 87:
            return
        raise OSError(ctypes.get_last_error(), f"Could not open process {pid}")
    try:
        if kernel.WaitForSingleObject(handle, 0xFFFFFFFF) != 0:
            raise OSError(ctypes.get_last_error(), f"Failed waiting for process {pid}")
    finally:
        kernel.CloseHandle(handle)


def main():
    print("Waiting for the B1 evaluation process.", flush=True)
    wait_for_pid(OUT / "b1_eval.pid")
    required = [OUT / f"b1_eval_{size}.json" for size in (640,960)]
    required += [OUT / f"b1_{group}_{size}_small_recall.json" for group in ("day","dark") for size in (640,960)]
    for path in required:
        if not path.is_file() or not json.loads(path.read_text(encoding="utf-8")):
            raise RuntimeError(f"B1 evaluation output missing or empty: {path}")
    if (OUT / "b2").exists():
        raise RuntimeError("B2 output already exists; refusing to start a duplicate training run")
    script = SCRIPTS / "run_bdd_finetune_pilot.py"
    print("B1 evaluation artifacts exist. Starting B2.", flush=True)
    subprocess.run([sys.executable,"-u",str(script),"b2"],check=True)
    print("B2 training exited successfully. Starting evaluation.",flush=True)
    subprocess.run([sys.executable,"-u",str(script),"eval_b2"],check=True)


if __name__=="__main__":
    main()

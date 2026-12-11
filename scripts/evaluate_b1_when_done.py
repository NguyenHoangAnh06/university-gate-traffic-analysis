"""Validate B1 when its Windows training process exits successfully enough to produce the final artifacts."""
import csv
import ctypes
import subprocess
import sys
from pathlib import Path

project = Path(__file__).resolve().parents[1]
out = project / "reports/finetune_bdd_pilot"
pid = int((out / "b1.pid").read_text())
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
kernel.OpenProcess.restype = ctypes.c_void_p
kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
kernel.WaitForSingleObject.restype = ctypes.c_uint32
kernel.CloseHandle.argtypes = [ctypes.c_void_p]
handle = kernel.OpenProcess(0x00100000, False, pid)
if handle:
    try:
        if kernel.WaitForSingleObject(handle, 0xFFFFFFFF) != 0:
            raise OSError(ctypes.get_last_error(), "Could not wait for B1")
    finally:
        kernel.CloseHandle(handle)
elif ctypes.get_last_error() != 87:
    raise OSError(ctypes.get_last_error(), "Could not open B1 process")
with (out / "b1/results.csv").open(newline="", encoding="utf-8-sig") as stream:
    epochs = sum(1 for _ in csv.DictReader(stream))
if epochs != 20 or not (out / "b1/weights/best.pt").is_file():
    raise RuntimeError(f"B1 did not finish all 20 epochs with a checkpoint: {epochs=}")
subprocess.run([sys.executable, str(Path(__file__).with_name("run_bdd_finetune_pilot.py")), "eval_b1"], check=True)

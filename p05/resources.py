"""Collect read-only Windows resource samples for the P05 screening."""

import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess


class PerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        *[(name, ctypes.c_size_t) for name in (
            "commit_total", "commit_limit", "commit_peak", "physical_total", "physical_available",
            "system_cache", "kernel_total", "kernel_paged", "kernel_nonpaged", "page_size",
        )],
        ("handle_count", wintypes.DWORD),
        ("process_count", wintypes.DWORD),
        ("thread_count", wintypes.DWORD),
    ]


def memory():
    info = PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    api = ctypes.WinDLL("psapi", use_last_error=True)
    if not api.GetPerformanceInfo(ctypes.byref(info), info.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {key + "_bytes": getattr(info, key) * info.page_size for key in
            ("physical_total", "physical_available", "commit_total", "commit_limit", "commit_peak")}


def log_resources(path, experiment, stage):
    sample = dict(timestamp=datetime.now(timezone.utc).isoformat(), experiment=experiment, stage=stage)
    sample["free_c_bytes"] = shutil.disk_usage(Path("C:/")).free
    sample["free_d_bytes"] = shutil.disk_usage(path.parent).free
    try:
        sample.update(memory())
    except OSError as error:
        sample["memory_query_error"] = str(error)
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL,
            timeout=5, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        used, free, utilization = (int(field.strip()) for field in line.split(","))
        sample.update(gpu_used_mib=used, gpu_free_mib=free, gpu_utilization_percent=utilization)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sample["gpu_query_error"] = str(error)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(sample) + "\n")

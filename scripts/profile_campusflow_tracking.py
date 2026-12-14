"""Profile the frozen tracker replay per clip and verify all assigned IDs."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import ultralytics
from ultralytics.trackers import BOTSORT

from benchmark_tracking import CLASSES, digest, replay, split, write
from report_tracking_benchmark import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("baselines", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lock = json.loads((args.baselines / "inputs.lock.json").read_bytes())
    if len(lock["clips"]) != 11:
        raise ValueError("Expected 11 locked clips")
    original_update = BOTSORT.update
    warmup = 10
    result = {
        "method": "botsort", "device": "CPU", "platform": platform.platform(),
        "ultralytics": ultralytics.__version__, "warmup_frames_excluded_per_clip": warmup,
        "scope": "Sum of five class update times per frame during class-major cached replay",
        "clips": {},
    }
    process = psutil.Process()
    all_times = []
    for clip, sha in sorted(lock["clips"].items()):
        name = f"{clip}.jsonl"
        cache = args.cache / name
        if digest(cache) != sha:
            raise ValueError(f"Cache checksum mismatch: {clip}")
        with (args.references / name).open(encoding="utf-8") as stream:
            ref = json.loads(next(stream))
        start = perf_counter()
        frames = []
        for idx, row in enumerate(load(cache)):
            if row["frame_idx"] != idx:
                raise ValueError(f"Unexpected frame index for {clip}: {idx}")
            frames.append(split(row["detections"]))
        load_seconds = perf_counter() - start
        times = []

        def timed_update(tracker, *values, **kwargs):
            start = perf_counter()
            boxes = original_update(tracker, *values, **kwargs)
            times.append(perf_counter() - start)
            return boxes

        start = perf_counter()
        with patch.object(BOTSORT, "update", timed_update):
            tracks = replay("botsort", frames, (ref["height"], ref["width"]))
        replay_seconds = perf_counter() - start
        archived = load(args.baselines / "botsort" / name)
        for idx, row in enumerate(archived):
            boxes = [box for cls in CLASSES for box in tracks[cls][idx]]
            if row["frame_idx"] != idx or boxes != row["detections"]:
                raise ValueError(f"Replay differs from archived output: {clip}/{idx}")
        if len(archived) != len(frames):
            raise ValueError(f"Frame count mismatch: {clip}")
        frame_ms = (np.asarray(times).reshape(len(CLASSES), len(frames)).sum(axis=0) * 1000)[warmup:]
        all_times.extend(frame_ms)
        peak = getattr(process.memory_info(), "peak_wset", None)
        result["clips"][clip] = {
            "frames": len(frames), "load_seconds": load_seconds, "replay_seconds": replay_seconds,
            "tracker_update_p50_ms": float(np.median(frame_ms)),
            "tracker_update_p95_ms": float(np.percentile(frame_ms, 95)),
            "process_peak_working_set_bytes_so_far": peak, "exact_archived_match": True,
        }
        result["pooled_p50_ms"] = float(np.median(all_times))
        result["pooled_p95_ms"] = float(np.percentile(all_times, 95))
        write(args.output, result)
        print(f"{len(result['clips'])}/11 {clip} complete ({replay_seconds:.1f} s replay)", flush=True)
        del frames, tracks, archived


if __name__ == "__main__":
    main()

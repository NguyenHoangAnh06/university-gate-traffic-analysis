"""Compare fixed velocity gates or BoT-SORT confidence settings on VisDrone MOT."""
import argparse
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import benchmark_tracking
from benchmark_tracking import digest, matches, replay, write
from benchmark_visdrone_tracking import score
from compare_tracking_results import pack


def run_tracker(gate, frames, size):
    with patch.object(benchmark_tracking, "matches", lambda scores, _: matches(scores, float(gate))):
        return replay("iou", frames, size)


def run_botsort(confidence, frames, size):
    from ultralytics.cfg import get_cfg

    high, new = map(float, confidence.split("/"))

    def configure(*args, **kwargs):
        cfg = get_cfg(*args, **kwargs)
        cfg.track_high_thresh = high
        cfg.new_track_thresh = new
        return cfg

    with patch("ultralytics.cfg.get_cfg", configure):
        return replay("botsort", frames, size)


def run_velocity_ablation(variant, frames, size):
    if variant == "velocity":
        return run_tracker("0.1", frames, size)
    original_update = benchmark_tracking.Motion.update

    def update_at_last_observation(tracker, rows):
        tracker.active = {key: (box, velocity * 0, frame) for key, (box, velocity, frame) in tracker.active.items()}
        return original_update(tracker, rows)

    with patch.object(benchmark_tracking.Motion, "update", update_at_last_observation):
        return run_tracker("0.1", frames, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "inventory", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--trackeval", type=Path, required=True)
    parser.add_argument("--family", choices=("iou", "botsort", "velocity"), default="iou")
    args = parser.parse_args()
    sys.path.insert(0, str(args.trackeval.resolve()))
    from trackeval.metrics import CLEAR, HOTA

    lock = json.loads((args.cache / "inputs.lock.json").read_bytes())
    if digest(args.archive) != lock["archive_sha256"] or digest(args.inventory) != lock["inventory_sha256"]:
        raise ValueError("VisDrone input changed")
    clips = json.loads(args.inventory.read_bytes())["clips"]
    hota, clear = HOTA(), CLEAR({"THRESHOLD": .5, "PRINT_CONFIG": False})
    default, gates, run = {
        "botsort": ("0.25/0.25", ("0.10/0.10", "0.15/0.15", "0.15/0.25", "0.25/0.25"), run_botsort),
        "iou": ("0.3", ("0.1", "0.3", "0.5"), run_tracker),
        "velocity": ("velocity", ("velocity", "last_observation"), run_velocity_ablation),
    }[args.family]
    result = {}
    with zipfile.ZipFile(args.archive) as archive:
        annotations = {PurePosixPath(name).stem: name for name in archive.namelist()
                       if PurePosixPath(name).parent.name == "annotations" and name.endswith(".txt")}
        for partition in ("screen", "confirm"):
            per_gate = defaultdict(dict)
            for clip in (row for row in clips if row["partition"] == partition):
                name = clip["sequence"]
                rows = score(archive, annotations[name], args.cache / f"{name}.jsonl", clip, gates, hota, clear, run)
                for gate, row in rows.items():
                    per_gate[gate][name] = row
                print(f"{partition}: {name} complete", flush=True)
            summary = {gate: pack(rows, hota) for gate, rows in per_gate.items()}
            if args.family == "botsort":
                for gate, scores in summary.items():
                    rows = per_gate[gate]
                    scores["by_class"] = {
                        cls: pack({clip: {"classes": {cls: row["classes"][cls]}} for clip, row in rows.items()}, hota)
                        for cls in next(iter(rows.values()))["classes"]
                    }
            result[partition] = summary
            if partition == "screen":
                base = summary[default]
                eligible = [gate for gate, metrics in summary.items()
                            if metrics["IDF1"] >= base["IDF1"] + .005 and metrics["HOTA"] >= base["HOTA"] - .005]
                selected = max(eligible, key=lambda gate: summary[gate]["IDF1"], default=default)
                result["selected_gate"] = selected
                result["family"] = args.family
                result["scope"] = "Exploratory native-frame sweep after the initial baseline comparison"
                if args.family != "velocity":
                    gates = tuple(dict.fromkeys((default, selected)))
            write(args.output, result)


if __name__ == "__main__":
    main()

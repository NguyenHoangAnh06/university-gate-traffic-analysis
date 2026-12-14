"""Measure transfer of the VisDrone-selected motion gate on frozen CampusFlow boxes."""
import argparse
import json
import sys
from pathlib import Path

from benchmark_tracking import CLASSES, digest, identity, score_input, split, write
from compare_tracking_results import pack, paired_delta
from report_tracking_benchmark import load
from tracking_sparse_hota import sparse_hota
from tune_visdrone_motion_iou import run_tracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tracking", "labels", "benchmark_lock", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--trackeval", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.trackeval.resolve()))
    from trackeval.metrics import CLEAR, HOTA

    hota, clear = HOTA(), CLEAR({"THRESHOLD": .5, "PRINT_CONFIG": False})
    root = args.tracking
    source = json.loads((root / "visdrone_mot_gate_sweep.json").read_bytes())
    gate = source["selected_gate"]
    if gate == "0.3" or source["confirm"][gate]["IDF1"] <= source["confirm"]["0.3"]["IDF1"]:
        raise ValueError("The external gate did not improve confirmation IDF1")
    lock = json.loads((root / "baselines/inputs.lock.json").read_bytes())
    if digest(args.benchmark_lock) != lock["benchmark"]:
        raise ValueError("Benchmark lock mismatch")
    clips = json.loads(args.benchmark_lock.read_bytes())["videos"]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = {}
    for clip in clips:
        name = clip["video"]
        cache, label = root / "detect_final" / f"{name}.jsonl", args.labels / f"{name}.jsonl"
        if digest(cache) != lock["clips"][name] or digest(label) != clip["label_sha256"]:
            raise ValueError(f"Input checksum mismatch at {name}")
        raw, refs = load(cache), load(label)
        for source_rows in (raw, refs):
            if [row["frame_idx"] for row in source_rows] != list(range(clip["frames"])):
                raise ValueError(f"Frame alignment error at {name}")
        inputs, truth = ([split(row["detections"]) for row in source_rows] for source_rows in (raw, refs))
        tracks = run_tracker(gate, inputs, (refs[0]["height"], refs[0]["width"]))
        by_class = {}
        for cls in CLASSES:
            data, ignored = score_input([row[cls] for row in truth], tracks[cls])
            by_class[cls] = {**identity(data), "ignored": ignored, "CLEAR": clear.eval_sequence(data),
                             "HOTA": sparse_hota(hota, data)}
        rows[name] = {"classes": by_class}
        write(args.output / f"{name}.json", rows[name])
        print(f"{len(rows)}/{len(clips)} {name} complete", flush=True)
    tuned = pack(rows, hota)
    tuned["by_clip"] = {name: pack({name: value}, hota) for name, value in rows.items()}
    comparison = json.loads((root / "FINAL_COMPARISON.json").read_bytes())["methods"]
    write(args.output / "RESULTS.json", {
        "selected_on": "VisDrone MOT", "gate": gate, "reference": "CampusFlow reviewed25 pseudo-ID",
        "tuned": tuned, "baseline": comparison["iou"], "current": comparison["botsort"],
        "paired": paired_delta(tuned, comparison["iou"], list(rows)),
    })


if __name__ == "__main__":
    main()

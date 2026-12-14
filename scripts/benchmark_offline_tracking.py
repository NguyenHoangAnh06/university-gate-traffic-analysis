"""Replay the VnTraffic-selected vehicle tracklet merge on frozen CampusFlow tracks."""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from benchmark_tracking import CLASSES, digest, identity, ratio, score_input, split, write
from probe_vntraffic_tracking import stitch
from report_tracking_benchmark import load
from tracking_sparse_hota import sparse_hota

PARAMETERS = dict(max_gap=10, overlap=.50, motion=True)
VEHICLES = {"motorcycle", "car", "bus", "truck"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trackeval", type=Path, required=True)
    parser.add_argument("--clips", nargs="+")
    parser.add_argument("--baseline-method", choices=("bytetrack", "botsort"), default="bytetrack")
    args = parser.parse_args()
    sys.path.insert(0, str(args.trackeval.resolve()))
    from trackeval.metrics import CLEAR, HOTA
    if "int" not in np.__dict__:
        np.int = int
    if "float" not in np.__dict__:
        np.float = float
    clear, hota = CLEAR({"THRESHOLD": .5, "PRINT_CONFIG": False}), HOTA()
    root = Path(__file__).resolve().parents[1]
    dataset = root / "data/final_v268_truck_bus_reviewed_25"
    lock_path = root / "reports/finetune_bdd_pilot/campusflow_test_lock.json"
    baseline_lock = json.loads((args.baseline / "inputs.lock.json").read_bytes())
    if baseline_lock["benchmark"] != digest(lock_path):
        raise ValueError("Benchmark lock mismatch")
    clips = [c for c in json.loads(lock_path.read_bytes())["videos"] if not args.clips or c["video"] in args.clips]
    if not clips or (args.clips and set(args.clips) != {c["video"] for c in clips}):
        parser.error("Unknown sequence in --clips")
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / f"{args.baseline_method}_motion"
    out.mkdir(exist_ok=True)
    baseline = args.baseline / args.baseline_method
    manifest = dict(parameters=PARAMETERS, classes=sorted(VEHICLES),
                    baseline_lock=digest(args.baseline / "inputs.lock.json"))
    if args.baseline_method != "bytetrack":
        manifest["baseline_method"] = args.baseline_method
    config_path = args.output / "offline_config.json"
    if config_path.exists() and json.loads(config_path.read_bytes()) != manifest:
        raise ValueError("Offline resume configuration differs")
    write(config_path, manifest)
    sums = Counter()
    for idx, clip in enumerate(clips, 1):
        name = clip["video"]
        progress = args.output / "PROGRESS.md"
        progress.write_text(f"# Offline tracking\n\nWorking on {name} ({idx}/{len(clips)}). "
                            f"{datetime.now().astimezone().isoformat()}\n", encoding="utf-8")
        raw_file = baseline / f"{name}.jsonl"
        ref_file = dataset / "labels/roi" / f"{name}.jsonl"
        if not (baseline / f"{name}.metrics.json").exists() or digest(ref_file) != clip["label_sha256"]:
            raise ValueError(f"Missing finished baseline or reference mismatch for {name}")
        source_hash = digest(raw_file)
        metrics_file = out / f"{name}.metrics.json"
        exported = out / f"{name}.jsonl"
        if metrics_file.exists() and exported.exists():
            saved = json.loads(metrics_file.read_bytes())
            if saved["source_sha256"] == source_hash and saved["frames"] == clip["frames"]:
                for row in saved["classes"].values():
                    sums.update({key: row[key] for key in ("IDTP", "IDFP", "IDFN")})
                print(f"{idx}/{len(clips)} {name} resumed", flush=True)
                continue
        raw, refs = load(raw_file), load(ref_file)
        if len(raw) != clip["frames"] or len(refs) != clip["frames"]:
            raise ValueError(f"Frame count mismatch for {name}")
        for frame, (a,b) in enumerate(zip(raw, refs, strict=True)):
            if a["frame_idx"] != frame or b["frame_idx"] != frame:
                raise ValueError(f"Frame index mismatch: {name}/{frame}")
        split_raw, split_ref = ([split(row["detections"]) for row in rows] for rows in (raw, refs))
        result = dict(frames=len(raw), lighting=clip["lighting"], source_sha256=source_hash, classes={})
        tracks = {}
        for cls in CLASSES:
            original = [frame[cls] for frame in split_raw]
            changed, links = stitch(original, **PARAMETERS) if cls in VEHICLES else (original, 0)
            tracks[cls] = changed
            d, ignored = score_input([frame[cls] for frame in split_ref], changed)
            totals = identity(d)
            sums.update(totals)
            result["classes"][cls] = dict(**totals, **ratio(totals), ignored=ignored, links=links,
                CLEAR=clear.eval_sequence(d),
                HOTA=hota.eval_sequence(d) if d["num_gt_ids"]*d["num_tracker_ids"] <= 3_000_000
                else sparse_hota(hota, d) if args.baseline_method == "botsort" else None)
        temp = out / f"{name}.jsonl.partial"
        with temp.open("w", encoding="utf-8") as stream:
            for frame in range(len(raw)):
                stream.write(json.dumps(dict(frame_idx=frame, detections=[row for cls in CLASSES for row in
                                             tracks[cls][frame]]), separators=(",", ":"))+"\n")
        temp.replace(out / f"{name}.jsonl")
        write(out / f"{name}.metrics.json", result)
        print(f"{idx}/{len(clips)} {name}", flush=True)
    write(args.output / ("partial_results.json" if args.clips else "results.json"), dict(**sums, **ratio(sums)))
    progress.write_text(f"# Offline tracking\n\nComplete. {len(clips)}/{len(clips)} clips.\n", encoding="utf-8")


if __name__ == "__main__":
    main()



"""Aggregate a separate tracker run using the CampusFlow comparison protocol."""
import argparse
import json
import sys
from pathlib import Path

from benchmark_tracking import score_input, split, write
from compare_tracking_results import pack
from report_tracking_benchmark import load
from tracking_sparse_hota import sparse_hota


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("method")
    parser.add_argument("--trackeval", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.trackeval.resolve()))
    from trackeval.metrics import HOTA
    metric = HOTA()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((args.run/"inputs.lock.json").read_bytes())
    reference = root/"data/final_v268_truck_bus_reviewed_25/labels/roi"
    folder = args.run/args.method
    rows = {}
    for clip in manifest["clips"]:
        row = json.loads((folder/f"{clip}.metrics.json").read_bytes())
        missing = [category for category, stats in row["classes"].items() if stats["HOTA"] is None]
        if missing:
            ref, pred = ([split(x["detections"]) for x in load(path)] for path in
                         (reference/f"{clip}.jsonl",folder/f"{clip}.jsonl"))
            for category in missing:
                data, _ = score_input([x[category] for x in ref],[x[category] for x in pred])
                row["classes"][category]["HOTA"] = sparse_hota(metric,data)
        rows[clip] = row
    frames = sum(row["frames"] for row in rows.values())
    elapsed = sum(row["seconds_tracking"] for row in rows.values())
    write(args.run/"common_metrics.json",dict(method=args.method, clips=list(rows), frames=frames,
          cached_tracking_fps=frames/elapsed, overall=pack(rows,metric), by_clip={k:pack({k:v},metric) for k,v in rows.items()}))


if __name__ == "__main__":
    main()

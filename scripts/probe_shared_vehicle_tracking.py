"""Compare joint motor-vehicle association while retaining detector classes."""
import argparse
import json
from collections import Counter
from pathlib import Path

from benchmark_tracking import digest, identity, ratio, replay, score_input, split, write
from report_tracking_benchmark import load


VEHICLES = ("car", "bus", "truck")
ID_KEYS = ("IDTP", "IDFP", "IDFN")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "baseline", "labels", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    lock = json.loads((args.baseline / "inputs.lock.json").read_bytes())
    if len(lock["clips"]) != 11:
        raise ValueError("Expected all 11 benchmark clips")
    totals = {variant: {cls: Counter() for cls in (*VEHICLES, "all")} for variant in ("separate", "shared")}
    clips = {}
    for clip, expected in sorted(lock["clips"].items()):
        name = f"{clip}.jsonl"
        cache = args.cache / name
        if digest(cache) != expected:
            raise ValueError(f"Detector checksum mismatch at {clip}")
        raw, refs = load(cache), load(args.labels / name)
        if [row["frame_idx"] for row in raw] != [row["frame_idx"] for row in refs]:
            raise ValueError(f"Frame index mismatch at {clip}")
        baseline = json.loads((args.baseline / "botsort" / f"{clip}.metrics.json").read_bytes())["classes"]
        grouped = []
        for row in raw:
            frame = split([])
            frame["car"] = [box for box in row["detections"] if box["class"] in VEHICLES]
            grouped.append(frame)
        tracks = replay("botsort", grouped, (refs[0]["height"], refs[0]["width"]))["car"]
        pred, ref = ([split(row) for row in frames] for frames in (tracks, [r["detections"] for r in refs]))
        clips[clip] = {"separate": {}, "shared": {}}
        for cls, recorded in baseline.items():
            before = {key: recorded[key] for key in ID_KEYS}
            after = before
            if cls in VEHICLES:
                data, _ = score_input([row[cls] for row in ref], [row[cls] for row in pred])
                after = identity(data)
            for variant, scores in (("separate", before), ("shared", after)):
                totals[variant]["all"].update(scores)
                if cls in VEHICLES:
                    totals[variant][cls].update(scores)
                    clips[clip][variant][cls] = {**scores, **ratio(scores)}
        print(f"{clip} complete", flush=True)
    write(args.output, {
        "scope": "Exploratory grouping of car, bus, truck; score each detector class separately",
        "totals": {variant: {cls: {**row, **ratio(row)} for cls, row in classes.items()}
                   for variant, classes in totals.items()},
        "clips": clips,
    })


if __name__ == "__main__":
    main()

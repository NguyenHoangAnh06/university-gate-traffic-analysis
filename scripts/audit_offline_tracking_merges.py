"""Audit whether changed offline IDs reconnect the same pseudo-reference ID."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from benchmark_tracking import CLASSES, iou, matches, split, write
from report_tracking_benchmark import load


def observations(before, after, reference):
    tracks = defaultdict(list)
    for idx,(left,right,truth) in enumerate(zip(before,after,reference,strict=True)):
        left,right,truth = [split(row["detections"]) for row in (left,right,truth)]
        for cls in CLASSES:
            candidates = [b for b in truth[cls] if isinstance(b.get("track_id"),int) and b["track_id"]>=0]
            pairs = {b:candidates[a]["track_id"] for a,b in matches(iou(candidates,left[cls]),.5)}
            for j,(a,b) in enumerate(zip(left[cls],right[cls],strict=True)):
                if a["track_id"]>=0:
                    tracks[cls,b["track_id"],a["track_id"]].append((idx,pairs.get(j)))
    grouped = defaultdict(list)
    for (cls,merged,original),rows in tracks.items():
        grouped[cls,merged].append((original,rows))
    return grouped


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--baseline-method", choices=("bytetrack", "botsort"), default="bytetrack")
    args=parser.parse_args()
    root=args.root
    method = args.baseline_method
    run = root / ("offline_motion" if method == "bytetrack" else "offline_botsort")
    output_dir = root if method == "bytetrack" else run
    labels=Path(__file__).resolve().parents[1]/"data/final_v268_truck_bus_reviewed_25/labels/roi"
    output=[]
    files = sorted((run / f"{method}_motion").glob("*.jsonl"))
    if len(files) != 11:
        raise ValueError("Expected all 11 clips for the endpoint audit")
    for file in files:
        groups=observations(load(root/"baselines"/method/file.name),load(file),load(labels/file.name))
        for (category,merged),segments in groups.items():
            ordered=sorted(segments,key=lambda seg:seg[1][0][0])
            for (before_id,before),(after_id,after) in zip(ordered,ordered[1:]):
                end,left=before[-1]
                start,right=after[0]
                if start<=end:
                    raise ValueError(f"Overlapping merged track at {file.stem}/{category}/{merged}")
                outcome="unresolved" if left is None or right is None else ("same" if left==right else "different")
                output.append(dict(clip=file.stem,category=category,merged_id=merged,
                    before_id=before_id,after_id=after_id,last_frame=end,first_frame=start,
                    missing_frames=start-end-1,before_ref=left,after_ref=right,outcome=outcome))
        print(file.stem,flush=True)
    fields = ("clip", "category", "merged_id", "before_id", "after_id", "last_frame",
              "first_frame", "missing_frames", "before_ref", "after_ref", "outcome")
    with (output_dir/"offline_merge_audit.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(output)
    write(output_dir/"offline_merge_audit.json",
          dict(reference="reviewed25 pseudo-ID at exact endpoints",
               counts=Counter(r["outcome"] for r in output),
               by_class={cls: Counter(r["outcome"] for r in output if r["category"] == cls)
                         for cls in CLASSES}))


if __name__=="__main__":
    main()

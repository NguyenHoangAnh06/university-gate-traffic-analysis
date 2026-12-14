"""Validate and score the BoT-SORT offline merge against its sequential parent."""
import argparse
import sys
from pathlib import Path

from benchmark_tracking import digest, write
from compare_tracking_results import load, pack, paired_delta
from report_tracking_benchmark import load as load_frames
from verify_tracking_replay import signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("offline", type=Path)
    parser.add_argument("--trackeval", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.trackeval.resolve()))
    from trackeval.metrics import HOTA

    clips = list(load(args.baseline / "inputs.lock.json")["clips"])
    baseline = load(args.baseline.parent / "FINAL_COMPARISON.json")["methods"]["botsort"]
    reports = {}
    for clip in clips:
        original = args.baseline / "botsort" / f"{clip}.jsonl"
        exported = args.offline / "botsort_motion" / f"{clip}.jsonl"
        reports[clip] = report = load(exported.with_suffix(".metrics.json"))
        if digest(original) != report["source_sha256"]:
            raise ValueError(f"Sequential output changed for {clip}")
        raw, merged = load_frames(original), load_frames(exported)
        if len(raw) != len(merged) or len(raw) != report["frames"]:
            raise ValueError(f"Export length differs for {clip}")
        for i, (left, right) in enumerate(zip(raw, merged, strict=True)):
            if left["frame_idx"] != i or right["frame_idx"] != i:
                raise ValueError(f"Frame mismatch for {clip}/{i}")
            boxes = right["detections"]
            if (list(map(signature, left["detections"])) != list(map(signature, boxes))
                    or len({(b["class"], b["track_id"]) for b in boxes}) != len(boxes)):
                raise ValueError(f"Box identity check failed for {clip}/{i}")
    hota = HOTA()
    offline = pack(reports, hota)
    offline["by_clip"] = {clip: pack({clip: row}, hota) for clip, row in reports.items()}
    offline["by_class"] = {
        cls: pack({clip: {"classes": {cls: row["classes"][cls]}} for clip, row in reports.items()}, hota)
        for cls in next(iter(reports.values()))["classes"]
    }
    links = sum(metrics["links"] for row in reports.values() for metrics in row["classes"].values())
    write(args.offline / "COMPARISON.json", {
        "reference": "reviewed25 pseudo-identities", "clips": clips, "links": links,
        "verified_frames": sum(row["frames"] for row in reports.values()),
        "sequential": {key: baseline[key] for key in ("IDF1", "HOTA", "AssA", "DetA", "IDSW")},
        "offline": offline, "paired": paired_delta(offline, baseline, clips),
    })


if __name__ == "__main__":
    main()

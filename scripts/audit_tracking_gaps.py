"""Summarize short tracks and identity recovery on complete baseline clips."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from benchmark_tracking import CLASSES, iou, matches, write
from report_tracking_benchmark import load


GAP_BUCKETS = ("1-5", "6-10", "11-30", "31-60", "61+")


def export_recovery_summary(source, output):
    groups = defaultdict(Counter)
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No gap measurements to summarize")
    for row in rows:
        counts = {field: int(row.get(field, 0)) for bucket in GAP_BUCKETS
                  for field in (f"gap_{bucket}_opportunities", f"gap_{bucket}_same_id")}
        for category in ("all", row["category"]):
            groups[row["method"], category].update(counts)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "category", "gap_frames", "opportunities", "same_id", "recovery_rate"))
        for (method, category), counts in sorted(groups.items()):
            for bucket in GAP_BUCKETS:
                total = counts[f"gap_{bucket}_opportunities"]
                same = counts[f"gap_{bucket}_same_id"]
                writer.writerow((method, category, bucket, total, same, same / total if total else ""))


def summarize(clip, ref, pred):
    length = Counter()
    overlap_with_reference = Counter()
    last = {}
    counts = defaultdict(Counter)
    for idx, (truth, output) in enumerate(zip(ref, pred, strict=True)):
        for cls in CLASSES:
            gt = [box for box in truth["detections"] if box["class"] == cls]
            boxes = [box for box in output["detections"] if box["class"] == cls]
            for b in boxes:
                length[cls, b["track_id"]] += 1
            known = [r for r in gt if r.get("track_id") is not None and r["track_id"] >= 0]
            associated = matches(iou(known, boxes), .5)
            taken = {b for _, b in associated}
            candidates = [j for j in range(len(boxes)) if j not in taken]
            unknown = [r for r in gt if r.get("track_id") is None or r["track_id"] < 0]
            supported = taken | {candidates[j] for _, j in matches(iou(unknown, [boxes[k] for k in candidates]), .5)}
            for j in supported:
                overlap_with_reference[cls, boxes[j]["track_id"]] += 1
            for a, b in associated:
                key = cls, known[a]["track_id"]
                track = boxes[b]["track_id"]
                if key in last:
                    prev_frame, prev_track = last[key]
                    gap = idx-prev_frame-1
                    if gap:
                        bucket = next((name for limit, name in [(5, "1-5"), (10, "6-10"), (30, "11-30"),
                                                               (60, "31-60")] if gap <= limit), "61+")
                        counts[cls][f"gap_{bucket}_opportunities"] += 1
                        if prev_track == track and track >= 0:
                            counts[cls][f"gap_{bucket}_same_id"] += 1
                last[key] = idx, track
    for (cls, idx), n in length.items():
        if idx < 0:
            counts[cls]["unassigned_boxes"] += n
        elif n <= 5:
            counts[cls]["short_tracks"] += 1
            supported = overlap_with_reference[cls, idx]
            category = "full" if supported == n else ("some" if supported else "zero")
            counts[cls][f"short_tracks_{category}_reference_support"] += 1
    return [dict(clip=clip, category=cls, **counts[cls]) for cls in CLASSES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--summary-only", action="store_true", help="Aggregate the existing per-clip CSV")
    args = parser.parse_args()
    details = args.run / "gap_recovery.csv"
    summary = args.run / "gap_recovery_by_class.csv"
    if args.summary_only:
        export_recovery_summary(details, summary)
        return
    groups = defaultdict(dict)
    for report in args.run.glob("*/*.metrics.json"):
        groups[report.name.split(".")[0]][report.parent.name] = report
    full_methods = {"iou", "bytetrack", "botsort60", "botsort", "ocsort"}
    clips = sorted(clip for clip, methods in groups.items() if set(methods) == full_methods)
    dataset = Path(__file__).resolve().parents[1] / "data/final_v268_truck_bus_reviewed_25"
    rows = []
    for clip in clips:
        reference = load(dataset / "labels/roi" / f"{clip}.jsonl")
        for method in sorted(full_methods):
            predictions = load(args.run / method / f"{clip}.jsonl")
            rows.extend(dict(method=method, **r) for r in summarize(clip, reference, predictions))
        print(clip, flush=True)
    if not rows:
        raise ValueError("No complete clip for all baseline trackers")
    fields = ["method", "clip", "category"] + sorted(set().union(*(r.keys() for r in rows)) -
                                                    {"method", "clip", "category"})
    with details.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, restval=0)
        writer.writeheader()
        writer.writerows(rows)
    export_recovery_summary(details, summary)
    write(args.run / "gap_recovery_scope.json", dict(clips=clips, fps=10,
          notes="Pseudo-ID matches at observed endpoints. Gaps combine missed detections, occlusion and ROI exits."))


if __name__ == "__main__":
    main()

"""Score tracking on complete, independently approved benchmark-frame exports."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from assemble_final_data_v268 import active_regions, roi_contains
from benchmark_tracking import CLASSES, identity, ratio, score_input, write
from report_tracking_benchmark import load
from tracking_sparse_hota import sparse_hota


def reference(path, approval, expected_frames):
    if hashlib.sha256(path.read_bytes()).hexdigest() != approval["sha256"]:
        raise ValueError(f"Approved export checksum mismatch: {path.name}")
    rows = load(path)
    if len(rows) != approval["frames"] or not approval["reviewer"].strip():
        raise ValueError(f"Missing complete frame review: {path.name}")
    observed = [(row["video"], row["frame_idx"]) for row in rows]
    if not expected_frames or observed != expected_frames:
        raise ValueError(f"Benchmark frame sequence mismatch: {path.name}")
    for row in rows:
        for box in row["detections"]:
            if not box["ignore"] and (box["review_status"] != "verified" or box["uncertainty_reason"] != "none"):
                raise ValueError(f"Unresolved annotation at {path.name}/{row['frame_idx']}")
    return rows


def score(rows, predictions, hota):
    per_class = {}
    total = Counter()
    for category in CLASSES:
        truth = [[dict(b, track_id=None) if b["ignore"] else b for b in row["detections"]
                  if b["class"] == category] for row in rows]
        pred = [[b for b in row["detections"] if b["class"] == category] for row in predictions]
        data, ignored = score_input(truth, pred)
        counts = identity(data)
        total.update(counts)
        metrics = sparse_hota(hota, data)
        per_class[category] = dict(**counts, **ratio(counts), ignored=ignored,
                                   HOTA=float(np.mean(metrics["HOTA"])), AssA=float(np.mean(metrics["AssA"])))
    return dict(**total, **ratio(total), classes=per_class)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("approvals", type=Path, help="JSON mapping segment to reviewer, frames, and export SHA-256")
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("tracker_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trackeval", required=True, type=Path)
    args = parser.parse_args()
    approvals = json.loads(args.approvals.read_bytes())
    if not approvals:
        parser.error("At least one independently approved segment is required")
    sys.path.insert(0, str(args.trackeval.resolve()))
    from trackeval.metrics import HOTA
    if "float" not in np.__dict__:
        np.float = float
    hota = HOTA()
    dataset = Path(__file__).resolve().parents[1] / "data/final_v268_truck_bus_reviewed_25"
    rois = json.loads((dataset / "roi_config.json").read_bytes())["videos"]
    manifest = dataset.parents[1] / "reports/tracking/GOLD_REVIEW_FRAMES.csv"
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        frame_mapping = list(csv.DictReader(stream))
    clips = {}
    totals = Counter()
    for segment, approval in approvals.items():
        if Path(segment).name != segment:
            raise ValueError("Segment must be a filename stem")
        expected = [(row["video"], int(row["frame"])) for row in frame_mapping if row["segment"] == segment]
        rows = reference(args.reference_dir / f"{segment}.jsonl", approval, expected)
        video = rows[0]["video"]
        removed_outside_roi = 0
        for row in rows:
            regions = active_regions(rois[video], row["frame_idx"])
            retained = [box for box in row["detections"] if roi_contains(box, regions)]
            removed_outside_roi += len(row["detections"]) - len(retained)
            row["detections"] = retained
        prediction_by_frame = {r["frame_idx"]: r for r in load(args.tracker_dir / f"{video}.jsonl")}
        predictions = [prediction_by_frame[r["frame_idx"]] for r in rows]
        result = score(rows, predictions, hota)
        clips[segment] = dict(**result, reference_observations_outside_roi=removed_outside_roi)
        totals.update({key: result[key] for key in ("IDTP", "IDFP", "IDFN")})
    write(args.output, dict(reference="independently approved Gold", **totals, **ratio(totals), segments=clips))


if __name__ == "__main__":
    main()


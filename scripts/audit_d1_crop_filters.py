"""Measure candidate recall ceilings before and after the crop filters."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_yolo_errors import overlaps
from predict_frozen_campusflow import CLASSES


def maximum_matches(eligible):
    neighbors = [np.flatnonzero(row) for row in eligible]
    assigned = {}

    def augment(reference, visited):
        for candidate in neighbors[reference]:
            if candidate in visited:
                continue
            visited.add(candidate)
            owner = assigned.get(candidate)
            if owner is None or augment(owner, visited):
                assigned[candidate] = reference
                return True
        return False

    for reference in range(len(neighbors)):
        augment(reference, set())
    return len(assigned)


def audit(cache, expected_frames):
    saturation = Counter()
    filters = Counter()
    ceilings = Counter()
    frames = set()
    with cache.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            camera = record["group"]
            key = camera, record["frame"]
            if key in frames:
                raise ValueError(f"Duplicate frame: {key}")
            frames.add(key)
            telemetry = record["filter_audit"]
            crops = telemetry["crop_candidates"]
            tile_counts = telemetry["tile_counts"]
            cap = telemetry["max_det"]
            full_count = telemetry["full_count"]
            if len(crops) != sum(tile_counts) or not 0 <= full_count <= cap or any(
                not 0 <= count <= cap for count in tile_counts
            ):
                raise ValueError(f"Invalid candidate count: {key}")
            saturation[camera, "frames"] += 1
            saturation[camera, "tiles"] += len(tile_counts)
            saturation[camera, "full_at_cap"] += int(full_count == cap)
            saturation[camera, "tiles_at_cap"] += sum(count == cap for count in tile_counts)
            saturation[camera, "frames_with_tile_at_cap"] += int(cap in tile_counts)
            full = record["before_merge"][:full_count]
            retained = full + [box for box in crops if box["filter"] == "kept"]
            if len(retained) != len(record["before_merge"]):
                raise ValueError(f"Logged filters disagree with retained candidate count: {key}")
            for box in crops:
                filters[camera, box["class"], box["filter"]] += 1
            stages = {
                "before_filters": [(box, box["class_id"]) for box in full + crops if box.get("filter") != "invalid"],
                "after_filters": [(box, box["class_id"]) for box in retained],
                "after_merge": [(box, CLASSES[box["label"]]) for box in record["predictions"]],
            }
            for label, class_id in CLASSES.items():
                truth = [box for box in record["truth"] if box["label"] == label]
                for stage, proposals in stages.items():
                    candidates = [box for box, cid in proposals if cid == class_id]
                    matrix = overlaps(truth, candidates)
                    scores = np.array([box["conf"] for box in candidates])
                    for floor in (.01, .05):
                        selected = matrix[:, scores >= floor]
                        for iou in (.30, .50, .75):
                            prefix = camera, label, stage, floor, iou
                            ceilings[prefix, "gt"] += len(truth)
                            if selected.size:
                                ceilings[prefix, "matched"] += maximum_matches(selected >= iou)
    if len(frames) != expected_frames:
        raise ValueError(f"Read {len(frames)} frames, expected {expected_frames}")
    rows = []
    for prefix in sorted(key for key, kind in ceilings if kind == "gt"):
        camera, label, stage, floor, iou = prefix
        gt, matched = ceilings[prefix, "gt"], ceilings[prefix, "matched"]
        rows.append(dict(camera=camera, label=label, stage=stage, floor=floor, iou=iou,
                         gt=gt, matched=matched, recall_ceiling=matched / gt if gt else None))
    return dict(frames=len(frames), ceilings=rows,
                saturation=[dict(camera=camera, metric=metric, count=count)
                            for (camera, metric), count in sorted(saturation.items())],
                crop_filters=[dict(camera=camera, label=label, reason=reason, count=count)
                              for (camera, label, reason), count in sorted(filters.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, required=True)
    args = parser.parse_args()
    result = audit(args.cache, args.frames)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

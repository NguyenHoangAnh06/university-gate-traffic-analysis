"""Measure candidate recall added by small tiles on the same external frames."""
import json
from collections import Counter

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import CACHE, CLASSES, OUTPUT
from probe_campusflow_v2_geometry import BDD
from score_frozen_campusflow import box_size


def external_frames():
    paths = [CACHE / "location_1/rlivit_d1.jsonl", CACHE / "locations_3_7/rlivit_d1.jsonl", BDD]
    for j, path in enumerate(paths):
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                yield ("location_1", row["group"], "bdd_dark")[j], row


def main():
    counts = Counter()
    done = 0
    with (OUTPUT / "dev_small_tile_candidates.jsonl").open(encoding="utf8") as stream:
        for (camera, row), line in zip(external_frames(), stream, strict=True):
            tile = json.loads(line)
            if (tile["camera"], tile["frame"]) != (camera, row["frame"]):
                raise ValueError(f"Mismatched cache item: {camera}/{row['frame']}")
            for label in ("person", "motorcycle"):
                truth = [b for b in row["truth"] if b["label"] == label]
                base = [b for b in row["before_merge"] if b["class_id"] == CLASSES[label] and b["conf"] >= .03]
                detail = [b for b in tile["detections"] if b["class"] == label]
                existing = overlaps(truth, base).max(axis=1, initial=0)
                bins = [box_size(b) for b in truth]
                for floor in (.08, .15, .25, .35, .50, .65):
                    new = overlaps(truth, [b for b in detail if b["conf"] >= floor]).max(axis=1, initial=0)
                    for size, old, new_iou in zip(bins, existing, new, strict=True):
                        key = camera, label, size, floor
                        if old < .50:
                            counts[*key, "no_existing_match"] += 1
                            if new_iou >= .50:
                                counts[*key, "new_match"] += 1
                        if old < .25:
                            counts[*key, "no_existing_nearby"] += 1
                            if new_iou >= .50:
                                counts[*key, "new_match_without_nearby"] += 1
            done += 1
    if done != 1448:
        raise ValueError(f"Expected 1448 complete external frames, got {done}")
    rows = [
        dict(group=g, label=l, size=z, floor=f, reason=r, count=n)
        for (g, l, z, f, r), n in sorted(counts.items())
    ]
    (OUTPUT / "dev_small_tile_recall_audit.json").write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

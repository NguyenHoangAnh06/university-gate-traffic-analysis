"""Score cross-source rescue and containment filtering on fixed external caches."""
import json
import sys
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from audit_campusflow_v2_baseline import CACHE, CLASSES, OUTPUT, box_key, progress, suppress_by_class
from analyze_yolo_errors import overlaps
from probe_campusflow_v2_geometry import BDD
from score_frozen_campusflow import accumulate, row_from_counts


def variants(sample):
    raw = sample["before_merge"]
    source = {}
    for box in raw:
        source.setdefault(box_key(box, box["class_id"]), "crop" if "class" in box else "full")
    kept = suppress_by_class([
        dict(b, **{"class": b["label"]}) for b in sample["predictions"]
        if b["conf"] >= (.10 if source[box_key(b, CLASSES[b["label"]])] == "full" else .50)
    ], .55)
    yield "baseline", kept
    if "--verify" in sys.argv:
        h, w = sample["shape"]
        tiles = [(round(w*l), round(h*.25), round(w*(l+.4)), round(h*.63)) for l in (0, .3, .6)]
        support = {}
        for i, b in enumerate(kept):
            label = b["class"]
            x,y,u,v = b["xyxy"]
            if label not in ("person", "motorcycle") or source[box_key(b, CLASSES[label])] != "full":
                continue
            if (u-x)*(v-y) > 96**2 or not any(x>=l+16 and y>=t+16 and u<=r-16 and v<=d-16 for l,t,r,d in tiles):
                continue
            crop = [c for c in raw if c.get("class") == label and c["conf"] >= .03]
            support[i] = overlaps([b], crop)[0], np.array([c["conf"] for c in crop])
        for ceiling, floor, iou in product((.15,.25,.40), (.03,.08), (.35,.50)):
            yield f"verify_{ceiling:g}_{floor:g}_{iou:g}", [
                b for i,b in enumerate(kept) if i not in support or b["conf"] >= ceiling
                or np.any((support[i][0]>=iou) & (support[i][1]>=floor))]
        return
    for confidence, iou in product((.10, .20, .35), (.45, .60)):
        additions = []
        for label in ("person", "motorcycle"):
            cid = CLASSES[label]
            full = [b for b in raw if b["class_id"] == cid and "class" not in b and b["conf"] >= .03]
            crop = [b for b in raw if b["class_id"] == cid and "class" in b and confidence <= b["conf"] < .50]
            if not full or not crop:
                continue
            existing = [b for b in kept if b["class"] == label]
            matrix = overlaps(crop, full)
            clear = overlaps(crop, existing).max(axis=1, initial=0) < .35
            selected = []
            for i in sorted(np.flatnonzero(clear), key=lambda i: crop[i]["conf"], reverse=True):
                j = matrix[i].argmax()
                if matrix[i, j] >= iou and matrix[:, j].argmax() == i:
                    if overlaps([crop[i]], selected).max(initial=0) < .35:
                        selected.append(crop[i])
            additions.extend(selected)
        yield f"rescue_{confidence:g}_{iou:g}", kept + additions


def main():
    mode = "verify" if "--verify" in sys.argv else "rescue"
    counts = defaultdict(Counter)
    shapes = {}
    if mode == "verify":
        from pathlib import Path
        from PIL import Image
        from cache_d1_micro_f1_dev import DEV, ROOT, REPORT

        source = Path(json.loads((ROOT / "materialized.json").read_text())["dataset"]).parent
        paths = [(0, Path(p)) for split in ("day", "night")
                 for p in (source / f"dev_{split}.txt").read_text().splitlines()]
        import csv
        with (REPORT / "rlivit_more_cameras/manifest.csv").open(encoding="utf8") as manifest:
            paths += [(1, Path(row["image"])) for row in csv.DictReader(manifest)]
        paths += [(2, DEV / p) for p in (DEV / "val_dark.txt").read_text().splitlines()]
        for group_id, path in paths:
            with Image.open(path) as image:
                shapes[group_id, path.stem] = image.height, image.width
    done = 0
    try:
        paths = [CACHE / "location_1/rlivit_d1.jsonl", CACHE / "locations_3_7/rlivit_d1.jsonl", BDD]
        for j, path in enumerate(paths):
            with path.open(encoding="utf8") as stream:
                for line in stream:
                    sample = json.loads(line)
                    if mode == "verify":
                        sample["shape"] = shapes[j, sample["frame"]]
                    group = ("location_1", sample["group"], "bdd_dark")[j]
                    for name, boxes in variants(sample):
                        for label in CLASSES:
                            accumulate([b for b in sample["truth"] if b["label"] == label],
                                       [b for b in boxes if b["class"] == label], counts[group, name, label])
                    done += 1
                    if done % 100 == 0:
                        progress(f"Running cross-source {mode}", done, 1448, f"{mode}.")
        if done != 1448:
            raise ValueError(f"Unexpected frame count {done}")
        rows = [dict(row_from_counts(g, label, c), variant=name) for (g, name, label), c in sorted(counts.items())]
        (OUTPUT / f"dev_cross_source_{mode}.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
        progress(f"Complete cross-source {mode}", done, 1448, f"{mode}.")
    except Exception:
        progress(f"Failed cross-source {mode}", done, 1448, f"{mode}.")
        raise


if __name__ == "__main__":
    main()

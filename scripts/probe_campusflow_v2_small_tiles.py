"""Replay frozen dev outputs with supplemental 768x456 road crops."""
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import CACHE, CLASSES, OUTPUT, ROOT, box_key, progress, suppress_by_class
from cache_d1_micro_f1_dev import DEV, REPORT
from score_d1_rlivit_dev import ROOT as RLIVIT
from score_frozen_campusflow import accumulate, row_from_counts

CONFIG = ROOT / "campusflow_next/source_transfer/run/frozen_config.json"


def sources():
    root = Path(json.loads((RLIVIT / "materialized.json").read_text())["dataset"]).parent
    first = {Path(p).stem: p for split in ("day", "night")
             for p in (root / f"dev_{split}.txt").read_text().splitlines()}
    with (REPORT / "rlivit_more_cameras/manifest.csv").open(encoding="utf8") as stream:
        other = {(f'location_{r["location"]}', Path(r["image"]).stem): r["image"] for r in csv.DictReader(stream)}
    dark = {Path(p).stem: str(DEV / p) for p in (DEV / "val_dark.txt").read_text().splitlines()}
    return first, other, dark


def tiles(image, exact=False):
    h, w = image.shape[:2]
    tw, th = min(768, round(w * .40)), min(456, round(h * .38))
    # Keep the extra crop physically smaller than the baseline even on 720p sources.
    tw, th = ((min(w, 768), min(round(h * .75), 456)) if exact else
              (min(tw, round(w * .32)), min(th, round(h * .30))))
    top = max(0, round(h * .25))
    last = w - tw
    step = max(1, round(tw * .75))
    for left in sorted({min(i, last) for i in range(0, last + step, step)}):
        yield left, top, image[top:top + th, left:left + tw]


def infer(model, image, classes, exact=False):
    windows = list(tiles(image, exact))
    predictions = model.predict([t[2] for t in windows], imgsz=960, conf=.08, iou=.70,
                                classes=list(classes), max_det=300, device=0, verbose=False)
    boxes = []
    for (left, top, tile), result in zip(windows, predictions, strict=True):
        h, w = tile.shape[:2]
        for x, y, u, v, conf, cid in result.boxes.data.cpu().tolist():
            if (left and x < 5) or y < 5 or (left + w < image.shape[1] and u > w - 5) or v > h - 5:
                continue
            if (u - x) * (v - y) <= 96**2:
                label = classes[int(cid)]
                boxes.append(dict(xyxy=[x+left, y+top, u+left, v+top], conf=conf, **{"class":label}))
    return boxes


def score(sample, detail, camera, counts):
    origins = {}
    for b in sample["before_merge"]:
        origins.setdefault(box_key(b, b["class_id"]), "crop" if "class" in b else "full")
    baseline = suppress_by_class([
        dict(b, **{"class":b["label"]}) for b in sample["predictions"]
        if b["conf"] >= (.10 if origins[box_key(b, CLASSES[b["label"]])] == "full" else .50)
    ], .55)
    for label in CLASSES:
        truth = [b for b in sample["truth"] if b["label"] == label]
        base = [b for b in baseline if b["class"] == label]
        pool = [b for b in detail if b["class"] == label]
        clear = overlaps(pool, base).max(axis=1, initial=0) < .35
        accumulate(truth, base, counts[camera, "baseline", label])
        for threshold in (.15, .25, .35, .50, .65):
            additional = suppress_by_class([b for b, ok in zip(pool, clear, strict=True)
                                            if ok and b["conf"] >= threshold], .35)
            accumulate(truth, base + additional, counts[camera, str(threshold), label])


def main():
    from predict_frozen_campusflow import sha256

    checkpoint = ROOT.parents[3] / "yolo26x.pt"
    config = json.loads(CONFIG.read_text(encoding="utf8"))
    if sha256(checkpoint) != config["weights_sha256"]:
        raise ValueError("YOLO26x checkpoint differs from the frozen run")
    model = YOLO(str(checkpoint))
    classes = {i: name for i, name in model.names.items() if name in ("person", "motorcycle")}
    original = sources()
    paths = [CACHE / "location_1/rlivit_d1.jsonl", CACHE / "locations_3_7/rlivit_d1.jsonl",
             ROOT / "next_e6/bdd_original_26x/rlivit_d1.jsonl"]
    done, counts = 0, defaultdict(Counter)
    start = time.perf_counter()
    try:
        with (OUTPUT / "dev_small_tile_candidates.jsonl").open("w", encoding="utf8") as cache:
            for j, path in enumerate(paths):
                with path.open(encoding="utf8") as stream:
                    for line in stream:
                        sample = json.loads(line)
                        frame = sample["frame"]
                        camera = ("location_1", sample["group"], "bdd_dark")[j]
                        image_path = original[j][(camera, frame) if j == 1 else frame]
                        image = cv2.imread(image_path)
                        if image is None:
                            raise ValueError(f"Cannot decode {image_path}")
                        detail = infer(model, image, classes)
                        cache.write(json.dumps(dict(camera=camera, frame=frame, detections=detail))+"\n")
                        score(sample, detail, camera, counts)
                        done += 1
                        if done % 20 == 0:
                            cache.flush()
                            progress("Running small-tile GPU inference", done, 1448, "tiles.")
        if done != 1448:
            raise ValueError(f"Unexpected frame count {done}")
        rows = [dict(row_from_counts(g, label, c), variant=v) for (g,v,label),c in sorted(counts.items())]
        (OUTPUT / "dev_small_tile_scores.json").write_text(
            json.dumps(dict(frames=done, elapsed=time.perf_counter()-start, rows=rows), indent=2), encoding="utf8")
        progress("Complete small-tile test", done, 1448, "tiles.")
    except Exception:
        progress("Small-tile test failed", done, 1448, "tiles.")
        raise


if __name__ == "__main__":
    main()

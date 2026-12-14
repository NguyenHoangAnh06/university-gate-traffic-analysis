"""Screen trackers on VisDrone MOT and confirm the leading two on held-out sequences."""
import argparse
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

from benchmark_tracking import CLASSES, METHODS, digest, identity, iou, matches, replay, score_input, split, write
from compare_tracking_results import pack
from report_tracking_benchmark import load
from tracking_sparse_hota import sparse_hota


VISDRONE = {1: "person", 2: "person", 4: "car", 6: "truck", 9: "bus", 10: "motorcycle"}


def reference(archive, name, count):
    frames = [[] for _ in range(count)]
    ignored = [[] for _ in range(count)]
    for line in archive.read(name).decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        frame, track, x, y, width, height, active, category, *_ = map(int, line.rstrip(",").split(","))
        if not 1 <= frame <= count or min(width, height) <= 0:
            raise ValueError(f"Invalid VisDrone annotation in {name}: {line}")
        box = {"xyxy": [x, y, x + width, y + height], "track_id": track}
        if not active or category not in VISDRONE or track < 0:
            ignored[frame - 1].append(box)
        else:
            frames[frame - 1].append(dict(box, **{"class": VISDRONE[category]}))
    return [split(row) for row in frames], ignored


def remove_ignored(truth, predictions, regions):
    reserved = {j for _, j in matches(iou(truth, predictions), .5)}
    if not regions or not predictions:
        return predictions, 0
    region = np.asarray([box["xyxy"] for box in regions])
    pred = np.asarray([box["xyxy"] for box in predictions])
    area = np.prod(pred[:, 2:] - pred[:, :2], axis=1)
    intersection = np.maximum(0, np.minimum(region[:, None, 2:], pred[None, :, 2:])
                              - np.maximum(region[:, None, :2], pred[None, :, :2])).prod(axis=2)
    coverage = np.divide(intersection.max(axis=0), area, out=np.zeros(len(area)), where=area > 0)
    keep = [p for j, p in enumerate(predictions) if j in reserved or coverage[j] < .5]
    return keep, len(predictions) - len(keep)


def score(archive, annotation, cache, clip, methods, hota, clear, run_tracker=replay):
    frames = load(cache)
    if [row["frame_idx"] for row in frames] != list(range(clip["frames"])):
        raise ValueError(f"Cache frame mismatch: {cache}")
    truth, ignored = reference(archive, annotation, len(frames))
    inputs = [split(row["detections"]) for row in frames]
    dimensions = {(row["height"], row["width"]) for row in frames}
    if len(dimensions) != 1:
        raise ValueError(f"Image size changes within {cache}")
    size = next(iter(dimensions))
    output = {}
    for method in methods:
        tracks = run_tracker(method, inputs, size)
        classes = {}
        for cls in CLASSES:
            target = [frame[cls] for frame in truth]
            pred, removed = zip(*(remove_ignored(gt, boxes, regions)
                                  for gt, boxes, regions in zip(target, tracks[cls], ignored, strict=True)))
            data, _ = score_input(target, pred, ignore_missing=False)
            classes[cls] = {**identity(data), "CLEAR": clear.eval_sequence(data),
                            "HOTA": sparse_hota(hota, data), "ignored_predictions": sum(removed)}
        output[method] = {"classes": classes}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "inventory", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--trackeval", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.trackeval.resolve()))
    from trackeval.metrics import CLEAR, HOTA

    if "int" not in np.__dict__:
        np.int = int
    if "float" not in np.__dict__:
        np.float = float
    hota, clear = HOTA(), CLEAR({"THRESHOLD": .5, "PRINT_CONFIG": False})
    cache_lock = json.loads((args.cache / "inputs.lock.json").read_bytes())
    if digest(args.archive) != cache_lock["archive_sha256"] or digest(args.inventory) != cache_lock["inventory_sha256"]:
        raise ValueError("Cache and source data locks differ")
    manifest = json.loads(args.inventory.read_bytes())["clips"]
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        annotations = {PurePosixPath(name).stem: name for name in archive.namelist()
                       if PurePosixPath(name).parent.name == "annotations" and name.endswith(".txt")}
        methods = METHODS
        for partition in ("screen", "confirm"):
            per_method = defaultdict(dict)
            for clip in (row for row in manifest if row["partition"] == partition):
                name = clip["sequence"]
                rows = score(archive, annotations[name], args.cache / f"{name}.jsonl", clip, methods, hota, clear)
                for method, row in rows.items():
                    per_method[method][name] = row
                write(args.output / f"{partition}_{name}.json", rows)
                print(f"{partition}: {name} complete", flush=True)
            summary = {method: pack(rows, hota) for method, rows in per_method.items()}
            methods = tuple(sorted(summary, key=lambda name: summary[name]["IDF1"], reverse=True)[:2])
            write(args.output / f"{partition}_summary.json", {
                "methods": summary, "top_two": methods, "annotation_mapping": VISDRONE,
                "scope": "custom same-cache comparison; native frame order; no FPS conversion",
                "ignore": "Reserve same-class matches at IoU 0.50 then remove predictions with IoA >= 0.50 in ignored boxes",
            })


if __name__ == "__main__":
    main()

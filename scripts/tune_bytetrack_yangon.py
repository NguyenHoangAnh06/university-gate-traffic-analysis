"""Tune ByteTrack lifecycle on two Yangon sequences and verify on a held-out sequence."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import ultralytics
from PIL import Image
from ultralytics.cfg import get_cfg
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BOTSORT, BYTETracker

from benchmark_tracking import identity, iou, matches, ratio, score_input, write


def read_sequences(cache, dataset):
    records = defaultdict(list)
    with cache.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            name, idx = row["frame"].rsplit("_", 1)
            records[name].append((int(idx), row))
    sequences = {}
    for name, frames in sorted(records.items()):
        folder = dataset / name
        truth = defaultdict(list)
        ids = {}
        with (folder / "annotation.csv").open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                x, y, w, h = (float(row[field]) for field in ("x", "y", "w", "h"))
                track_id = ids.setdefault(row["track_id"], len(ids))
                truth[int(row["frame_id"])].append(dict(track_id=track_id, xyxy=[x, y, x+w, y+h]))
        with Image.open(folder / f"{frames[0][0]:03d}.jpg") as image:
            size = image.height, image.width
        predictions, reference = [], []
        for idx, row in frames:
            known = truth[idx]
            pairs = matches(iou(row["truth"], known), .999)
            if len(pairs) != len(row["truth"]):
                raise ValueError(f"Missing ground-truth mapping: {name}/{idx}")
            reference.append([known[j] for _, j in pairs])
            predictions.append([b for b in row["predictions"] if b["conf"] >= .25])
        sequences[name] = size, predictions, reference
    return sequences


def evaluate(sequence, buffer, cost, fuse, method, thresholds=None):
    size, frames, reference = sequence
    cfg = get_cfg(str(Path(ultralytics.__file__).parent / f"cfg/trackers/{method}.yaml"))
    cfg.track_buffer, cfg.match_thresh, cfg.fuse_score = buffer, cost, fuse
    if thresholds is not None:
        cfg.track_high_thresh, cfg.new_track_thresh = thresholds
    if method == 'botsort':
        cfg.gmc_method = 'none'
        cfg.with_reid = False
    tracker = BOTSORT(cfg) if method == 'botsort' else BYTETracker(cfg)
    predictions = []
    for idx, frame in enumerate(frames):
        matrix = np.asarray([[*box["xyxy"], box["conf"], 0] for box in frame], dtype=np.float32).reshape(-1, 6)
        assignments = {int(row[-1]): int(row[4]) for row in tracker.update(Boxes(matrix, size))}
        predictions.append([dict(box, track_id=assignments.get(j, -(idx*1000000+j+1)))
                            for j, box in enumerate(frame)])
    return identity(score_input(reference, predictions)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument('--tracker', choices=('bytetrack', 'botsort'), default='bytetrack')
    args = parser.parse_args()
    sequences = read_sequences(args.cache, args.dataset)
    dev = ("Yangon_II_12", "Yangon_II_23")
    validation = "Yangon_II_34"
    default = (30, .8, True)
    scores = []
    for config in product((5, 10, 20, 30, 40, 60), (.65, .80), (False, True)):
        counts = sum((Counter(evaluate(sequences[clip], *config, args.tracker)) for clip in dev), Counter())
        scores.append(dict(config=config, **counts, **ratio(counts)))
    best = max(scores, key=lambda row: (row["IDF1"], row["config"] == default))
    selected = best["config"] if best["IDF1"] - next(r["IDF1"] for r in scores if r["config"] == default) >= .005 else default
    holdout = {}
    for name, config in (("default", default), ("selected", selected)):
        result = evaluate(sequences[validation], *config, args.tracker)
        holdout[name] = dict(config=config, **result, **ratio(result))
    write(args.output, dict(tracker=args.tracker, dev=dev, validation=validation, best_dev=best, selected=selected, holdout=holdout, trials=scores))


if __name__ == "__main__":
    main()


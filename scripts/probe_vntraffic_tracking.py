"""Check transfer of tracker association on the existing VnTraffic 10 FPS cache."""
import argparse
import csv
import json
from functools import lru_cache
import cv2
import numpy as np
from collections import defaultdict
from pathlib import Path

from PIL import Image

from benchmark_tracking import CLASSES, METHODS, identity, iou, matches, ratio, replay, score_input, split, write


def stitch(frames, max_gap, overlap, appearance=None, weight=0, motion=False):
    tracks = defaultdict(list)
    for frame_idx, boxes in enumerate(frames):
        for box in boxes:
            if box["assigned"]:
                tracks[box["track_id"]].append((frame_idx, box))
    keys = [key for key, observations in tracks.items() if len(observations) >= 3]
    candidates = []
    for source in keys:
        end, last = tracks[source][-1]
        old_frame, old_box = tracks[source][-3]
        for target in keys:
            start, first = tracks[target][0]
            gap = start - end - 1
            if 1 <= gap <= max_gap:
                similarity = float(iou([last], [first])[0, 0])
                if motion:
                    next_frame, next_box = tracks[target][2]
                    a = np.asarray(last["xyxy"], dtype=float)
                    b = np.asarray(first["xyxy"], dtype=float)
                    center = lambda v: (v[:2] + v[2:]) * .5
                    outgoing = (center(a) - center(np.asarray(old_box["xyxy"]))) / (end - old_frame)
                    incoming = (center(np.asarray(next_box["xyxy"])) - center(b)) / (next_frame - start)
                    # Compare the two observed trajectories halfway across the gap.
                    forward = dict(xyxy=a + np.tile(outgoing * (start-end) / 2, 2))
                    backward = dict(xyxy=b - np.tile(incoming * (start-end) / 2, 2))
                    similarity = max(similarity, float(iou([forward], [backward])[0, 0]))
                if similarity >= overlap:
                    if appearance is not None:
                        a = appearance(end, tuple(last["xyxy"]))
                        b = appearance(start, tuple(first["xyxy"]))
                        if a is not None and b is not None:
                            similarity = (1-weight)*similarity + weight*float(a @ b)
                    candidates.append((similarity, source, target))
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for item in sorted(candidates, reverse=True):
        score, source, target = item
        outgoing[source].append(item)
        incoming[target].append(item)
    parents = {}
    for score, source, target in candidates:
        sides = outgoing[source], incoming[target]
        if all(side[0] == (score, source, target) and
               (len(side) == 1 or score - side[1][0] >= .10) for side in sides):
            parents[target] = source
    def root(idx):
        while idx in parents:
            idx = parents[idx]
        return idx
    return [[dict(box, track_id=root(box["track_id"])) for box in boxes] for boxes in frames], len(parents)


def descriptor(image_path):
    @lru_cache(maxsize=8)
    def image(frame):
        return cv2.imdecode(np.fromfile(image_path(frame), dtype=np.uint8), cv2.IMREAD_COLOR)

    @lru_cache(maxsize=None)
    def describe(frame, box):
        pixels = image(frame)
        if pixels is None:
            raise ValueError(f"Cannot decode appearance frame {frame}")
        h, w = pixels.shape[:2]
        x1, y1, x2, y2 = map(round, box)
        crop = pixels[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if min(crop.shape[:2]) < 12:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
        return np.sqrt(hist / hist.sum())

    return describe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("first_image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    gt = defaultdict(list)
    with args.reference.open(newline="") as stream:
        for frame, idx, x, y, w, h, *_ in csv.reader(stream):
            x, y, w, h = map(float, (x, y, w, h))
            gt[int(frame)].append(dict(track_id=int(idx), xyxy=[x, y, x+w, y+h]))
    frames, reference = [], []
    with args.cache.open(encoding="utf-8") as stream:
        for idx, line in enumerate(stream):
            row = json.loads(line)
            if int(row["frame"].rsplit("_", 1)[1]) != idx:
                raise ValueError("Non-contiguous VnTraffic cache")
            known = gt[idx*3]
            score = iou(known, row["truth"])
            if len(known) != len(row["truth"]) or len(matches(score, .999)) != len(known):
                raise ValueError(f"Ground-truth geometry differs at source frame {idx*3}")
            reference.append(known)
            frames.append(split(dict(box, **{"class": "car"}) for box in row["predictions"] if box["conf"] >= .25))
    with Image.open(args.first_image) as image:
        size = (image.height, image.width)
    appearance = descriptor(lambda idx: args.first_image.parent / f"vn_{idx:06d}.png")
    results = []
    for method in METHODS:
        observations = replay(method, frames, size)["car"]
        configs = [(0, 0, 0)] + [(gap, overlap, weight) for gap, overlap in
                                 [(10, .50), (20, .60), (40, .70), (60, .80)] for weight in (0, .2, .4)]
        for gap, overlap, weight, motion in [(g, i, w, m) for g, i, w in configs for m in ((False, True) if g else (False,))]:
            predicted, links = stitch(observations, gap, overlap, appearance if weight else None, weight, motion) if gap else (observations, 0)
            counts = identity(score_input(reference, predicted)[0])
            results.append(dict(method=method, max_gap_frames=gap, minimum_iou=overlap, appearance_weight=weight, motion=motion, links=links,
                                **counts, **ratio(counts)))
    write(args.output, dict(sequence="VnTraffic single vehicle-only clip", frames=len(frames), fps=10,
                            confidence_floor=.25, results=results))
    print(json.dumps(sorted(results, key=lambda result: -result["IDF1"])[:5], indent=2))


if __name__ == "__main__":
    main()



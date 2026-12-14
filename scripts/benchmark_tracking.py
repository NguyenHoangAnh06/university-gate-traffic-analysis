"""Replay frozen CampusFlow detections and score identity against reviewed25."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

CLASSES = ("person", "motorcycle", "car", "bus", "truck")
METHODS = ("iou", "bytetrack", "botsort60", "botsort", "ocsort")


def iou(left, right):
    a = np.asarray([row["xyxy"] for row in left]).reshape(-1, 4)
    b = np.asarray([row["xyxy"] for row in right]).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(a[:, None, 2:], b[:, 2:]) -
                              np.maximum(a[:, None, :2], b[:, :2])).prod(axis=2)
    union = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (
        b[:, 2:] - b[:, :2]).prod(axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection, dtype=float), where=union > 0)


def matches(scores, threshold):
    # Maximize valid pair count first, then their total IoU.
    valid = scores >= threshold
    reward = np.where(valid, scores + min(scores.shape) + 1, 0)
    rows, cols = linear_sum_assignment(reward, maximize=True)
    return [(r, c) for r, c in zip(rows, cols) if valid[r, c]]


def score_input(reference, predictions, ignore_missing=True):
    gt_map, pred_map = {}, {}
    data = dict(gt_ids=[], tracker_ids=[], similarity_scores=[], num_timesteps=len(reference))
    ignored = 0
    for gt, pred in zip(reference, predictions, strict=True):
        known = [row for row in gt if row.get("track_id") is not None and row["track_id"] >= 0]
        unknown = [row for row in gt if row not in known] if ignore_missing else []
        scores = iou(known, pred)
        reserved = {j for _, j in matches(scores, .5)}
        candidates = [j for j in range(len(pred)) if j not in reserved]
        dropped = {candidates[j] for _, j in matches(iou(unknown, [pred[j] for j in candidates]), .5)}
        keep = [j for j in range(len(pred)) if j not in dropped]
        for rows, index, key in ((known, gt_map, "gt_ids"), ([pred[j] for j in keep], pred_map, "tracker_ids")):
            ids = [row["track_id"] for row in rows]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate identity within one class and frame")
            data[key].append(np.asarray([index.setdefault(idx, len(index)) for idx in ids], dtype=int))
        data["similarity_scores"].append(scores[:, keep])
        ignored += len(dropped)
    data.update(num_gt_ids=len(gt_map), num_tracker_ids=len(pred_map),
                num_gt_dets=sum(map(len, data["gt_ids"])), num_tracker_dets=sum(map(len, data["tracker_ids"])))
    return data, ignored


def identity(data):
    """Maximum-weight assignment of ID pairs with at least one IoU >= .50 match."""
    counts = Counter()
    for gt, pred, scores in zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"], strict=True):
        a, b = np.where(scores >= .5)
        counts.update(zip(gt[a], pred[b]))
    tp = 0
    if counts:
        nr, nc = data["num_gt_ids"], data["num_tracker_ids"]
        rows, cols = zip(*counts)
        graph = coo_matrix(([-v-1 for v in counts.values()] + [-1] * nr,
                            (list(rows) + list(range(nr)), list(cols) + list(range(nc, nc + nr)))),
                           shape=(nr, nc + nr)).tocsr()
        a, b = min_weight_full_bipartite_matching(graph)
        tp = sum(counts[r, c] for r, c in zip(a, b))
    return dict(IDTP=tp, IDFN=data["num_gt_dets"]-tp, IDFP=data["num_tracker_dets"]-tp)


def ratio(stats):
    tp, fp, fn = (stats[key] for key in ("IDTP", "IDFP", "IDFN"))
    return dict(IDF1=2*tp/max(1, 2*tp+fp+fn), IDP=tp/max(1, tp+fp), IDR=tp/max(1, tp+fn))


class Motion:
    def __init__(self):
        self.active = {}
        self.next_id = 1
        self.frame = 0

    def update(self, rows):
        self.frame += 1
        self.active = {k: v for k, v in self.active.items() if self.frame - v[2] <= 10}
        keys = list(self.active)
        estimated = [{"xyxy": box + velocity * (self.frame - last)}
                     for box, velocity, last in self.active.values()]
        assigned = {j: keys[i] for i, j in matches(iou(estimated, rows), .3)}
        for j, row in enumerate(rows):
            box = np.asarray(row["xyxy"])
            if j in assigned:
                idx = assigned[j]
                prior, _, last = self.active[idx]
                velocity = (box - prior) / (self.frame - last)
            else:
                idx = self.next_id
                self.next_id += 1
                assigned[j] = idx
                velocity = np.zeros(4)
            self.active[idx] = (box, velocity, self.frame)
        return assigned


def replay(method, frames, size):
    import ultralytics
    from ultralytics.cfg import get_cfg
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers import BOTSORT, BYTETracker, OCSORT, TRACKTRACK

    backend = {"bytetrack": BYTETracker, "botsort": BOTSORT, "ocsort": OCSORT, "tracktrack": TRACKTRACK}
    name = method.removesuffix("60")
    if method != "iou":
        cfg = get_cfg(str(Path(ultralytics.__file__).parent / "cfg" / "trackers" / f"{name}.yaml"))
        if name in {"botsort", "tracktrack"}:
            cfg.gmc_method = "none"
            cfg.with_reid = False
        if method == "botsort60":
            cfg.track_buffer = 60
    result = {label: [] for label in CLASSES}
    for label in CLASSES:
        tracker = Motion() if method == "iou" else backend[name](cfg)
        for frame_idx, frame in enumerate(frames):
            rows = frame[label]
            if method == "iou":
                assigned = tracker.update(rows)
            else:
                matrix = np.asarray([[*r["xyxy"], r["conf"], 0] for r in rows], dtype=np.float32).reshape(-1, 6)
                tracks = tracker.update(Boxes(matrix, size))
                assigned = {int(row[-1]): int(row[4]) for row in tracks}
                if len(tracks) != len(assigned) or any(not 0 <= idx < len(rows) for idx in assigned):
                    raise ValueError(f"{method}/{label}/{frame_idx}: invalid detection indices")
            result[label].append([dict(row, track_id=assigned.get(j, -(frame_idx*1000000+j+1)),
                                       assigned=j in assigned) for j, row in enumerate(rows)])
    return result


def split(rows):
    groups = {name: [] for name in CLASSES}
    for row in rows:
        if row["class"] in groups:
            groups[row["class"]].append(row)
    return groups


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=lambda v: v.tolist()) + "\n", encoding="utf-8")
    temporary.replace(path)


def smoke(hota):
    box = dict(xyxy=[0, 0, 10, 10], track_id=1)
    original = [[box], [box]]
    switched = [[box], [dict(box, track_id=2)]]
    for sequence, expected in [(original, 1), (switched, .5)]:
        data, _ = score_input(original, sequence)
        assert ratio(identity(data))["IDF1"] == expected
        output = hota.eval_sequence(data)
        assert np.allclose(output["AssA"], expected)
    data, ignored = score_input([[box, dict(box, track_id=None)]], [[box, dict(box, track_id=2)]])
    assert ignored == 1 and identity(data)["IDTP"] == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--trackeval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, "tracktrack"), default=METHODS)
    parser.add_argument("--clips", nargs="+")
    args = parser.parse_args()
    sys.path.insert(0, str(args.trackeval.resolve()))
    import trackeval
    # The pinned evaluator predates the removal of these NumPy aliases.
    if "int" not in np.__dict__:
        np.int = int
    if "float" not in np.__dict__:
        np.float = float
    hota, clear = trackeval.metrics.HOTA(), trackeval.metrics.CLEAR()
    smoke(hota)
    repo = Path(__file__).resolve().parents[1]
    reports = repo / "reports/finetune_bdd_pilot"
    lock_path = reports / "campusflow_test_lock.json"
    lock = json.loads(lock_path.read_bytes())
    data = repo / "data/final_v268_truck_bus_reviewed_25"
    args.output.mkdir(parents=True, exist_ok=True)
    clips = [clip for clip in lock["videos"] if not args.clips or clip["video"] in args.clips]
    if not clips or (args.clips and set(args.clips) != {c["video"] for c in clips}):
        parser.error("Unknown sequence in --clips")
    paths = {c["video"]: args.cache / (c["video"]+".jsonl") for c in clips}
    config = json.loads((args.cache / "frozen_config.json").read_bytes())
    if digest(lock_path) != config["v2"]["test_lock_sha256"] or digest(data / "roi_config.json") != config["v2"]["roi_sha256"]:
        raise ValueError("Benchmark lock or ROI hash mismatch")
    manifest = dict(methods=args.methods, clips={k: digest(v) for k, v in paths.items()},
                    benchmark=digest(lock_path), detector_config=digest(args.cache / "frozen_config.json"),
                    evaluator=digest(Path(__file__)), trackeval=trackeval.__file__)
    manifest_path = args.output / "inputs.lock.json"
    if manifest_path.exists() and json.loads(manifest_path.read_bytes()) != manifest:
        raise ValueError("Run inputs changed. Use a new output directory.")
    write(manifest_path, manifest)
    totals = {method: Counter() for method in args.methods}
    complete = 0
    total = len(clips) * len(args.methods)
    for clip in clips:
        name = clip["video"]
        truth_path = data / "labels/roi" / f"{name}.jsonl"
        if digest(truth_path) != clip["label_sha256"]:
            raise ValueError(f"Reference checksum mismatch: {name}")
        frames, truth = [], []
        with paths[name].open(encoding="utf-8") as cache, truth_path.open(encoding="utf-8") as reference:
            for idx, (a, b) in enumerate(zip(cache, reference, strict=True)):
                a, b = json.loads(a), json.loads(b)
                if a["frame_idx"] != idx or b["frame_idx"] != idx:
                    raise ValueError(f"Frame alignment error: {name}/{idx}")
                size = (b["height"], b["width"])
                frames.append(split(a["detections"]))
                truth.append(split(b["detections"]))
        if len(frames) != clip["frames"]:
            raise ValueError(f"Frame count mismatch: {name}")
        for method in args.methods:
            out = args.output / method
            out.mkdir(exist_ok=True)
            report = out / f"{name}.metrics.json"
            progress = args.output / "PROGRESS.md"
            progress.write_text(f"# Tracking\n\n{complete}/{total} runs complete. Working on {name}/{method}. "
                                f"{datetime.now().astimezone().isoformat()}\n", encoding="utf-8")
            if report.exists():
                result = json.loads(report.read_bytes())
            else:
                start = perf_counter()
                tracks = replay(method, frames, size)
                result = dict(seconds_tracking=perf_counter()-start, frames=len(frames), lighting=clip["lighting"], classes={})
                for label in CLASSES:
                    ref = [frame[label] for frame in truth]
                    d, ignored = score_input(ref, tracks[label])
                    ident = identity(d)
                    row = dict(**ident, **ratio(ident), ignored=ignored,
                               raw_identity=identity(score_input(ref, tracks[label], False)[0]))
                    row["CLEAR"] = clear.eval_sequence(d)
                    row["HOTA"] = hota.eval_sequence(d) if d["num_gt_ids"]*d["num_tracker_ids"] <= 3_000_000 else None
                    result["classes"][label] = row
                temporary = out / (name + ".jsonl.partial")
                with temporary.open("w", encoding="utf-8") as stream:
                    for idx in range(len(frames)):
                        stream.write(json.dumps(dict(frame_idx=idx, detections=[box for cls in CLASSES
                                                  for box in tracks[cls][idx]]), separators=(",", ":"))+"\n")
                temporary.replace(out / (name + ".jsonl"))
                write(report, result)
            for row in result["classes"].values():
                totals[method].update({key: row[key] for key in ("IDTP", "IDFP", "IDFN")})
            complete += 1
            print(f"{complete}/{total} {method} {name}", flush=True)
    write(args.output / "baseline_metrics.json", {m: dict(**s, **ratio(s)) for m, s in totals.items()})
    (args.output / "PROGRESS.md").write_text(f"# Tracking\n\nComplete. {complete}/{total} runs. "
                                              f"{datetime.now().astimezone().isoformat()}\n", encoding="utf-8")


if __name__ == "__main__":
    main()


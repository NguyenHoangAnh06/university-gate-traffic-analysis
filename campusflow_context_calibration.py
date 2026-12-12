"""Test scene-independent confidence calibration using held-campus validation."""

import argparse
from itertools import combinations
import json
import time
import zipfile

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from campusflow_coco_refined_baseline import EVAL_IOUS
from campusflow_hybrid_fusion import OUT as FUSION, all_counts, choose, prune_grid, score_arrays
from campusflow_hybrid_verify import labeled_boxes, load_frame_boxes, save_frame_boxes
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import class_and_micro
from campusflow_track_refine import OUT, score_saved, tracks
from kaggle_baselines.runtime import write_json


THRESHOLDS = np.array([0., .04, .06, .08, .10, .12, .15, .18, .21, .24, .27, .30, .34, .38, .42, .48, .55, .65])
FILTERS = np.column_stack((THRESHOLDS, np.ones(len(THRESHOLDS)) * 2,
                           np.ones(len(THRESHOLDS)) * 2, np.ones(len(THRESHOLDS)) * 11000))


def features(frame, video, secondary, index, assignment, width, height):
    here = video[frame]
    w, h = np.maximum(here[:, 2] - here[:, 0], 1.), np.maximum(here[:, 3] - here[:, 1], 1.)
    start, end = secondary[frame]
    evidence = np.concatenate((start, end))
    iou = overlaps_xyxy(here, evidence[:, :4])
    detector = np.where(iou[:, :, None] >= .39, evidence[None, :, 6:10], 0.).max(axis=1, initial=0.)
    first = iou[:, :len(start)].max(axis=1, initial=0.)
    second = iou[:, len(start):].max(axis=1, initial=0.)
    local = overlaps_xyxy(here, here)
    earlier = np.tril(local, k=-1).max(axis=1, initial=0.)
    np.fill_diagonal(local, 0.)
    closest = local.max(axis=1, initial=0.)
    adjacent = np.zeros((len(here), 4))
    for near in range(max(0, frame - 3), min(len(video), frame + 4)):
        if near == frame:
            continue
        lookup = index[near]
        at = np.fromiter((lookup.get(int(t), -1) for t in assignment[frame]), dtype=np.int64, count=len(here))
        matched = at >= 0
        adjacent[:, 0 if near < frame else 1] += matched
        if matched.any():
            pair = overlaps_xyxy(here[matched], video[near][at[matched]])
            v = pair.diagonal()
            k = 2 if near < frame else 3
            adjacent[matched, k] = np.maximum(adjacent[matched, k], v)
    return np.column_stack((detector, first, second, np.log(w), np.log(h), np.log(w / h),
                            (here[:, 0] + here[:, 2]) / (2 * width), (here[:, 1] + here[:, 3]) / (2 * height),
                            closest, earlier, (local >= .10).sum(axis=1), adjacent)).astype(np.float32)


def collect(videos, base, directory, annotations):
    start = time.perf_counter()
    for video, length in videos.items():
        target = directory / f"{video}.npz"
        if target.exists():
            continue
        frames = np.arange(length)
        rows, offsets, signature = load_frame_boxes(base / "predictions" / f"{video}.npz", frames)
        alternate, other_offsets, _ = load_frame_boxes(FUSION / "alternate_boxes" / f"{video}.npz", frames)
        full = [rows[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
        alt = [alternate[a:b] for a, b in zip(other_offsets[:-1], other_offsets[1:], strict=True)]
        boxes = [[r[r[:, 4] == cid, :4] for r in full] for cid in range(2)]
        second = [[(r[(r[:, 4] == cid) & (r[:, 5] == 0)], r[(r[:, 4] == cid) & (r[:, 5] == 1)])
                   for r in alt] for cid in range(2)]
        tracking = [tracks(group) for group in boxes]
        matrix = {}
        for cid in range(2):
            feats, y = [], []
            ids, index, _ = tracking[cid]
            with annotations.open(f"labels/roi/{video}.jsonl") as lines:
                for frame, raw in enumerate(lines):
                    row = json.loads(raw)
                    feats.append(features(frame, boxes[cid], second[cid], index, ids, row["width"], row["height"]))
                    truth, labels, _ = label_arrays(row)
                    matched = match_indices(overlaps_xyxy(boxes[cid][frame], truth[labels == cid]), EVAL_IOUS)[0]
                    y.append(matched >= 0)
            matrix[f"x{cid}"] = np.concatenate(feats)
            matrix[f"y{cid}"] = np.concatenate(y)
            matrix[f"offsets{cid}"] = np.r_[0, np.cumsum([len(p) for p in feats])]
        partial = target.with_suffix(".part")
        with partial.open("wb") as stream:
            np.savez_compressed(stream, signature=signature, **matrix)
        partial.replace(target)
        print(f"{video}: confidence features | {time.perf_counter() - start:.1f}s", flush=True)


def grid_counts(boxes, probabilities, offsets, labels, cid, length):
    counts = np.zeros((2, len(THRESHOLDS), 3), dtype=np.int64)
    for i in range(length):
        b, gt = boxes[i], labels[i][cid]
        s = probabilities[offsets[i]:offsets[i + 1]]
        counts += prune_grid(overlaps_xyxy(b, gt), s, s, np.zeros(len(s)), np.zeros(len(s)), FILTERS)
    return counts


def fit(videos, base, directory, annotations, report):
    start = time.perf_counter()
    groups = sorted({v.split("_")[0] for v in videos})
    data, truth, boxes = {}, {}, {}
    for v, length in videos.items():
        rows, offsets, signature = load_frame_boxes(base / "predictions" / f"{v}.npz", np.arange(length))
        with np.load(directory / f"{v}.npz", allow_pickle=False) as cached:
            assert cached["signature"].item() == signature
            data[v] = [(cached[f"x{c}"], cached[f"y{c}"], cached[f"offsets{c}"]) for c in range(2)]
        boxes[v] = [[p[p[:, 4] == cid, :4] for a, b in zip(offsets[:-1], offsets[1:], strict=True)
                     for p in (rows[a:b],)] for cid in range(2)]
        with annotations.open(f"labels/roi/{v}.jsonl") as lines:
            pairs = [label_arrays(json.loads(row))[:2] for row in lines]
        truth[v] = [[gt[classes == cid] for cid in range(2)] for gt, classes in pairs]
    scores = {}
    by_held_video = {}
    with threadpool_limits(limits=2):
        for size in (2, 3):
            for train_groups in combinations(groups, size):
                train = [v for v in videos if v.split("_")[0] in train_groups]
                test = [v for v in videos if v not in train]
                scores[train_groups] = {v: [] for v in test}
                for cid in range(2):
                    x = np.concatenate([data[v][cid][0] for v in train])
                    y = np.concatenate([data[v][cid][1] for v in train])
                    rng = np.random.default_rng(42)
                    selected = rng.choice(len(y), size=min(len(y), 130000), replace=False)
                    model = HistGradientBoostingClassifier(max_iter=85, max_leaf_nodes=15, learning_rate=.10,
                                                           min_samples_leaf=100, l2_regularization=6., random_state=42)
                    model.fit(x[selected], y[selected])
                    for v in test:
                        measurements, _, frame_offsets = data[v][cid]
                        predicted = model.predict_proba(measurements)[:, 1].astype(np.float32)
                        result = grid_counts(boxes[v][cid], predicted, frame_offsets, truth[v], cid, videos[v])
                        saved = np.stack([all_counts(report["by_video"][v][str(iou)])[cid] for iou in EVAL_IOUS])
                        np.testing.assert_array_equal(result[:, 0], saved)
                        scores[train_groups][v].append(result)
                        if size == 3:
                            by_held_video.setdefault(v, []).append(predicted)
                print(f"calibration with {','.join(train_groups)} | {time.perf_counter() - start:.1f}s", flush=True)
    fixed = {v: np.stack([all_counts(report["by_video"][v][str(iou)])[2:] for iou in EVAL_IOUS]) for v in videos}
    results, rules = {}, {}
    for held in groups:
        train_groups = tuple(g for g in groups if g != held)
        calibration = []
        for group in train_groups:
            inner = tuple(g for g in train_groups if g != group)
            calibration.extend(np.stack(scores[inner][v], axis=1) for v in videos if v.startswith(group + "_"))
        train_fixed = np.sum([values[0] for v, values in fixed.items() if not v.startswith(held + "_")], axis=(0, 1))
        choice = choose(np.sum(calibration, axis=0)[0, :, None], train_fixed, report["by_iou"]["0.25"]["f1"])
        rules[held] = [float(THRESHOLDS[i]) for _, i in choice]
        for v in videos:
            if not v.startswith(held + "_"):
                continue
            scores_video = np.stack(scores[train_groups][v], axis=1)[:, :, None]
            picked = score_arrays(scores_video, choice)
            results[v] = np.concatenate((picked, fixed[v]), axis=1)
            path = directory / f"{v}_held.npz"
            np.savez_compressed(path, pedestrian=by_held_video[v][0], motorcycle=by_held_video[v][1])
    total = np.sum(list(results.values()), axis=0)
    result = {"frames": sum(videos.values()), "thresholds_from_other_campuses": rules,
              "scope": "Both fitting and threshold selection exclude the evaluated campus. Parent detector settings were already tuned on the full test set.",
              "by_iou": {str(iou): class_and_micro(total[i]) for i, iou in enumerate(EVAL_IOUS)},
              "baseline": report["by_iou"]}
    write_json(directory / "grid.json", result)
    print("calibrated", {k: v["f1"] for k, v in result["by_iou"].items()}, flush=True)


def verify(videos, base, directory, annotations):
    result = json.loads((directory / "grid.json").read_text())
    out = directory / "predictions"
    out.mkdir(exist_ok=True)
    checked = {}
    for v, length in videos.items():
        frames = np.arange(length)
        rows, offsets, signature = load_frame_boxes(base / "predictions" / f"{v}.npz", frames)
        thresholds = result["thresholds_from_other_campuses"][v.split("_")[0]]
        with np.load(directory / f"{v}.npz", allow_pickle=False) as cached, np.load(directory / f"{v}_held.npz") as fitted:
            keep = [fitted[name].astype(np.float64) >= th for name, th in zip(CLASSES[:2], thresholds, strict=True)]
            positions = [cached[f"offsets{c}"] for c in range(2)]
        predictions = []
        for frame, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
            original = rows[a:b]
            parts = [original[original[:, 4] >= 2]]
            for cid in range(2):
                lo, hi = positions[cid][frame:frame + 2]
                parts.append(labeled_boxes(original[original[:, 4] == cid, :4][keep[cid][lo:hi]], cid))
            predictions.append(np.concatenate(parts))
        path = out / f"{v}.npz"
        save_frame_boxes(path, frames, predictions, json.dumps({"parent": json.loads(signature), "thresholds": thresholds}))
        checked[v] = score_saved(path, frames, v, annotations)
    totals = np.sum(list(checked.values()), axis=0)
    for i, iou in enumerate(EVAL_IOUS):
        np.testing.assert_array_equal(totals[i], all_counts(result["by_iou"][str(iou)]))
    result["videos"] = len(checked)
    result["by_video"] = {v: {str(iou): class_and_micro(vals[k]) for k, iou in enumerate(EVAL_IOUS)} for v, vals in checked.items()}
    write_json(directory / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "verify"))
    parser.add_argument("--base", choices=("fusion", "dedup", "recover", "recover_single"), default="recover")
    args = parser.parse_args()
    base = FUSION if args.base == "fusion" else OUT / args.base
    report = json.loads((base / "summary.json").read_text())
    directory = OUT / f"calibration_{args.base}"
    directory.mkdir(exist_ok=True, parents=True)
    videos = {}
    for v in sorted(report["by_video"]):
        with np.load(base / "predictions" / f"{v}.npz", allow_pickle=False) as saved:
            videos[v] = len(saved["frames"])
    with zipfile.ZipFile(LABELS) as annotations:
        if args.stage == "prepare":
            collect(videos, base, directory, annotations)
        elif args.stage == "fit":
            fit(videos, base, directory, annotations, report)
        else:
            verify(videos, base, directory, annotations)


if __name__ == "__main__":
    main()

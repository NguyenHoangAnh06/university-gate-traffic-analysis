"""Rank omitted boxes with calibration learned from the other campuses."""

import argparse
from itertools import combinations, product
import json
import time
import zipfile

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from campusflow_coco_refined_baseline import EVAL_IOUS
from campusflow_hybrid_fusion import OUT as FUSION, all_counts, choose, merge_counts, score_arrays, select_additions
from campusflow_hybrid_verify import labeled_boxes, load_frame_boxes, save_frame_boxes
from campusflow_m04_ablation import CLASSES
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import class_and_micro
from campusflow_track_refine import OUT, score_saved


from kaggle_baselines.runtime import write_json


RULES = np.asarray([(1.1, .35, 1080., 0, 0), *product((.15, .22, .30, .38, .46, .55, .65, .75),
                                                    (.16, .25, .35, .45), (64., 1080.), (0,), (0,))])


def pair_summary(a, b):
    awh = np.maximum(a[:, 2:] - a[:, :2], 1.)
    bwh = np.maximum(b[:, 2:] - b[:, :2], 1.)
    area_a, area_b = awh.prod(axis=1), bwh.prod(axis=1)
    iou = overlaps_xyxy(a, b)
    intersection = iou * (area_a[:, None] + area_b[None, :]) / (1. + iou)
    contained = intersection / np.minimum(area_a[:, None], area_b[None, :])
    delta = (a[:, None, :2] + a[:, None, 2:] - b[None, :, :2] - b[None, :, 2:]) * .5
    distance = np.linalg.norm(delta, axis=2)
    diagonal = np.linalg.norm(awh, axis=1)
    return (iou.max(axis=1, initial=0.), contained.max(axis=1, initial=0.),
            (distance / diagonal[:, None]).min(axis=1, initial=4.), (iou >= .10).sum(axis=1))


def describe(frame, before, alternatives, width, height):
    here = alternatives[frame]
    best_iou = overlaps_xyxy(here[:, :4], before[frame]).max(axis=1, initial=0.)
    keep = best_iou <= .66
    here = here[keep]
    coords = here[:, :4]
    close, covered, distance, density = pair_summary(coords, before[frame])
    wh = np.maximum(coords[:, 2:] - coords[:, :2], 1.)
    supports = np.zeros((len(coords), 4), dtype=np.float64)
    for near in range(max(0, frame - 2), min(len(before), frame + 3)):
        if near == frame:
            continue
        nearby = alternatives[near]
        foi = overlaps_xyxy(coords, nearby[:, :4])
        supports[:, 0] += (foi >= .30).any(axis=1)
        supports[:, 1] += (foi >= .48).any(axis=1)
        other = overlaps_xyxy(coords, before[near])
        supports[:, 2] += (other >= .30).any(axis=1)
        supports[:, 3] += (other >= .48).any(axis=1)
    f = np.column_stack((here[:, 5:10], np.log(wh), np.log(wh[:, 0] / wh[:, 1]),
                         (coords[:, 0] + coords[:, 2]) / (2 * width), (coords[:, 1] + coords[:, 3]) / (2 * height),
                         close, covered, distance, density, supports)).astype(np.float32)
    return coords, f


def collect(videos, base, directory, labels):
    start = time.perf_counter()
    for video, n in videos.items():
        path = directory / f"{video}.npz"
        if path.exists():
            continue
        frames = np.arange(n)
        rows, offsets, signature = load_frame_boxes(base / "predictions" / f"{video}.npz", frames)
        alt, pos, _ = load_frame_boxes(FUSION / "alternate_boxes" / f"{video}.npz", frames)
        base_rows = [rows[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
        alt_rows = [alt[a:b] for a, b in zip(pos[:-1], pos[1:], strict=True)]
        first = [[r[r[:, 4] == cid, :4] for r in base_rows] for cid in range(2)]
        other = [[r[r[:, 4] == cid] for r in alt_rows] for cid in range(2)]
        columns = {}
        for cid in range(2):
            feats, box, target = [], [], []
            with labels.open(f"labels/roi/{video}.jsonl") as lines:
                for frame, line in enumerate(lines):
                    row = json.loads(line)
                    coords, x = describe(frame, first[cid], other[cid], row["width"], row["height"])
                    truth, classes, _ = label_arrays(row)
                    truth = truth[classes == cid]
                    match = match_indices(overlaps_xyxy(first[cid][frame], truth), EVAL_IOUS)[0]
                    left = np.ones(len(truth), dtype=np.bool_)
                    left[match[match >= 0]] = False
                    y = (overlaps_xyxy(coords, truth[left]) >= .25).any(axis=1)
                    feats.append(x)
                    box.append(coords)
                    target.append(y)
            suffix = str(cid)
            columns["x" + suffix] = np.concatenate(feats)
            columns["boxes" + suffix] = np.concatenate(box)
            columns["y" + suffix] = np.concatenate(target)
            columns["offsets" + suffix] = np.r_[0, np.cumsum([len(p) for p in feats])]
        partial = path.with_suffix(".part")
        with partial.open("wb") as out:
            np.savez_compressed(out, signature=signature, **columns)
        partial.replace(path)
        print(f"{video}: omitted-box features | {time.perf_counter() - start:.1f}s", flush=True)


def boxes_by_frame(preds, pos, cid):
    return [p[p[:, 4] == cid, :4] for a, b in zip(pos[:-1], pos[1:], strict=True) for p in (preds[a:b],)]


def score_frame(before, coords, scores, truth):
    order = np.argsort(-scores, kind="stable")
    boxes, scores = coords[order], scores[order]
    heights = boxes[:, 3] - boxes[:, 1]
    near = overlaps_xyxy(boxes, before).max(axis=1, initial=0.)
    pairs = overlaps_xyxy(boxes, boxes)
    labels = overlaps_xyxy(boxes, truth)
    status = match_indices(overlaps_xyxy(before, truth), EVAL_IOUS)
    out = np.zeros((2, len(RULES), 3), dtype=np.int64)
    no_support = np.zeros(len(boxes), dtype=np.int8)
    for k, iou in enumerate(EVAL_IOUS):
        hit = status[k][status[k] >= 0]
        used = np.zeros(len(truth), dtype=np.bool_)
        used[hit] = True
        if len(boxes):
            out[k] = merge_counts(RULES, scores, heights, no_support, near, len(hit), len(before) - len(hit), used,
                                  pairs, labels, iou)
        else:
            out[k] = len(hit), len(before) - len(hit), len(truth) - len(hit)
    return out


def fit(videos, base, directory, labels, report):
    sites = sorted({v.split("_")[0] for v in videos})
    data, boxes, truth = {}, {}, {}
    start = time.perf_counter()
    for v, n in videos.items():
        rows, offsets, signature = load_frame_boxes(base / "predictions" / f"{v}.npz", np.arange(n))
        with np.load(directory / f"{v}.npz", allow_pickle=False) as cached:
            assert cached["signature"].item() == signature
            data[v] = [{k: cached[f"{k}{cid}"] for k in ("x", "y", "boxes", "offsets")} for cid in range(2)]
        boxes[v] = [boxes_by_frame(rows, offsets, cid) for cid in range(2)]
        with labels.open(f"labels/roi/{v}.jsonl") as lines:
            pairs = [label_arrays(json.loads(row))[:2] for row in lines]
        truth[v] = [[gt[classes == c] for c in range(2)] for gt, classes in pairs]
    results, predictions = {}, {}
    with threadpool_limits(limits=2):
        for size in (2, 3):
            for train_sites in combinations(sites, size):
                train = [v for v in videos if v.split("_")[0] in train_sites]
                test = [v for v in videos if v not in train]
                results[train_sites] = {v: [] for v in test}
                for cid in range(2):
                    x = np.concatenate([data[v][cid]["x"] for v in train])
                    y = np.concatenate([data[v][cid]["y"] for v in train])
                    sample = np.random.default_rng(43).choice(len(y), size=min(len(y), 145000), replace=False)
                    learner = HistGradientBoostingClassifier(max_iter=85, max_leaf_nodes=15, learning_rate=.10,
                                                              min_samples_leaf=90, l2_regularization=6., random_state=43)
                    learner.fit(x[sample], y[sample])
                    for v in test:
                        stream = data[v][cid]
                        probability = learner.predict_proba(stream["x"])[:, 1].astype(np.float64)
                        score = np.zeros((2, len(RULES), 3), dtype=np.int64)
                        for frame in range(videos[v]):
                            a, b = stream["offsets"][frame:frame + 2]
                            score += score_frame(boxes[v][cid][frame], stream["boxes"][a:b], probability[a:b], truth[v][frame][cid])
                        expected = np.stack([all_counts(report["by_video"][v][str(iou)])[cid] for iou in EVAL_IOUS])
                        np.testing.assert_array_equal(score[:, 0], expected)
                        results[train_sites][v].append(score)
                        if size == 3:
                            predictions.setdefault(v, []).append(probability)
                print(f"recovery calibration with {','.join(train_sites)} | {time.perf_counter()-start:.1f}s", flush=True)
    fixed = {v: np.stack([all_counts(report["by_video"][v][str(iou)])[2:] for iou in EVAL_IOUS]) for v in videos}
    by_video, policies = {}, {}
    for held in sites:
        train_sites = tuple(s for s in sites if s != held)
        validation = []
        for site in train_sites:
            inner = tuple(s for s in train_sites if s != site)
            validation.extend(np.stack(results[inner][v], axis=1) for v in videos if v.startswith(site + "_"))
        total = np.sum(validation, axis=0)[0, :, None]
        unchanged = np.sum([fixed[v][0] for v in videos if not v.startswith(held + "_")], axis=(0, 1))
        selection = choose(total, unchanged, report["by_iou"]["0.25"]["f1"])
        policies[held] = [RULES[k].tolist() for _, k in selection]
        for v in videos:
            if v.startswith(held + "_"):
                candidate = np.stack(results[train_sites][v], axis=1)[:, :, None]
                by_video[v] = np.concatenate((score_arrays(candidate, selection), fixed[v]), axis=1)
                np.savez_compressed(directory / f"{v}_probabilities.npz", pedestrian=predictions[v][0], motorcycle=predictions[v][1])
    total = np.sum(list(by_video.values()), axis=0)
    record = {"frames": sum(videos.values()), "policies_from_other_campuses": policies, "baseline": report["by_iou"],
              "scope": "Both candidate scoring and threshold calibration exclude the evaluated campus. Parent settings were tuned on the full test.",
              "by_iou": {str(iou): class_and_micro(total[k]) for k, iou in enumerate(EVAL_IOUS)}}
    write_json(directory / "grid.json", record)
    print("held candidate recovery", {k: v["f1"] for k, v in record["by_iou"].items()}, flush=True)


def verify(videos, base, directory, labels):
    decision = json.loads((directory / "grid.json").read_text())
    target = directory / "predictions"
    target.mkdir(exist_ok=True)
    results = {}
    for v, n in videos.items():
        frames = np.arange(n)
        rows, offsets, signature = load_frame_boxes(base / "predictions" / f"{v}.npz", frames)
        profile = decision["policies_from_other_campuses"][v.split("_")[0]]
        with np.load(directory / f"{v}.npz", allow_pickle=False) as cached, np.load(directory / f"{v}_probabilities.npz") as predicted:
            source = [(cached[f"boxes{cid}"], cached[f"offsets{cid}"], predicted[name]) for cid, name in enumerate(CLASSES[:2])]
        outputs = []
        for frame, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
            before = rows[a:b]
            parts = [before]
            for cid in range(2):
                candidates, pos, probabilities = source[cid]
                lo, hi = pos[frame:frame + 2]
                current = before[before[:, 4] == cid, :4]
                score = probabilities[lo:hi]
                order = np.argsort(-score, kind="stable")
                coord = candidates[lo:hi][order]
                added = select_additions(np.asarray(profile[cid]), score[order], coord[:, 3] - coord[:, 1],
                                         np.zeros(len(coord), dtype=np.int8),
                                         overlaps_xyxy(coord, current).max(axis=1, initial=0.), overlaps_xyxy(coord, coord))
                parts.append(labeled_boxes(coord[added], cid))
            outputs.append(np.concatenate(parts))
        path = target / f"{v}.npz"
        save_frame_boxes(path, frames, outputs, json.dumps({"parent": json.loads(signature), "held_recovery_rules": profile}))
        results[v] = score_saved(path, frames, v, labels)
    total = np.sum(list(results.values()), axis=0)
    for k, iou in enumerate(EVAL_IOUS):
        np.testing.assert_array_equal(total[k], all_counts(decision["by_iou"][str(iou)]))
    decision["videos"] = len(results)
    decision["by_video"] = {v: {str(iou): class_and_micro(r[k]) for k, iou in enumerate(EVAL_IOUS)} for v, r in results.items()}
    write_json(directory / "summary.json", decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "verify"))
    parser.add_argument("--base", choices=("recover", "recover_single", "calibration_recover", "calibration_recover_single"),
                        default="calibration_recover")
    args = parser.parse_args()
    base = OUT / args.base
    report = json.loads((base / "summary.json").read_text())
    directory = OUT / f"candidate_{args.base}"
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

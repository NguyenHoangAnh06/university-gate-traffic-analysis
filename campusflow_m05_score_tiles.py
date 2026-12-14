"""Tune the fusion of whole-frame and tiled M05 predictions."""

import argparse
from hashlib import file_digest
from itertools import product
import json
import time
import zipfile

import numpy as np
from numba import njit

from campusflow_m04_ablation import ARCHIVE, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_frame_predictions import CHUNK, PREDICTIONS
from campusflow_m05_neighbor_support import support_for
from campusflow_m05_refinement_strict_check import local_rule
from campusflow_m05_tiled_inference import OUT, SIGNATURE, pilot_frames
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import metrics
from kaggle_baselines.runtime import write_json


EVAL_IOU = (.25, .50)
MICRO_REFERENCE = .721008565


def settings():
    return np.array([(1.1, .35, 0, 0, 0), *product(
        (.065, .09, .12, .16, .22, .32, .48, .65), (.20, .35, .50),
        (48, 80, 120, 1080), (0, 1, 2), (0, .30))])


@njit(cache=True)
def merge_counts(params, score, height, neighbor_votes, nearest_base, base_tp, base_fp, base_used,
                 tile_iou, label_iou, eval_iou):
    total = np.zeros((len(params), 3), dtype=np.int64)
    used = base_used.copy()
    for k, rule in enumerate(params):
        used[:] = base_used
        tp, fp = base_tp, base_fp
        active = select_additions(rule, score, height, neighbor_votes, nearest_base, tile_iou)
        for i in active:
            best, best_iou = -1, eval_iou
            for j in range(len(used)):
                if not used[j] and label_iou[i, j] >= best_iou:
                    best, best_iou = j, label_iou[i, j]
            if best >= 0:
                used[best] = True
                tp += 1
            else:
                fp += 1
        total[k] = (tp, fp, len(used) - tp)
    return total


def per_class(rows, cid):
    selected = rows[rows[:, 5] == cid].astype(np.float64)
    selected = selected[np.argsort(-selected[:, 4], kind="stable")]
    return selected[:, :4], selected[:, 4]


def read_full_frame(video, length, patch):
    data = ([], [])
    for lo in range(0, length, CHUNK):
        with np.load(PREDICTIONS / f"{video}_{lo:06d}.npz", allow_pickle=False) as cached:
            sig = json.loads(cached["signature"].item())
            assert sig == {"labels_sha256": patch["original_labels_sha256"], "nms": .20,
                           "checkpoint_sha256": patch["checkpoint_sha256"]}
            rows, offsets = cached["rows"], cached["offsets"]
        for a, b in zip(offsets, offsets[1:]):
            for cid in range(2):
                data[cid].append(per_class(rows[a:b], cid))
    assert len(data[0]) == len(data[1]) == length
    return data


def read_tiles(phase, video, wanted, patch):
    data = ({}, {})
    for lo in range(0, len(wanted), CHUNK):
        with np.load(OUT / "tiles" / f"{phase}_{video}_{lo:06d}.npz", allow_pickle=False) as cached:
            sig = json.loads(cached["signature"].item())
            assert sig == {**SIGNATURE, "labels": patch["original_labels_sha256"]}
            frames, rows, offsets = cached["frames"], cached["rows"], cached["offsets"]
            np.testing.assert_array_equal(frames, wanted[lo:lo + CHUNK])
        for frame, a, b in zip(frames, offsets[:-1], offsets[1:], strict=True):
            for cid in range(2):
                data[cid][frame] = per_class(rows[a:b], cid)
    return data


def baseline_boxes(frame, observations, polygons, rule, *, with_scores=False):
    boxes, conf = observations[frame]
    threshold, protect, policy, at_least, limit, size_score = rule
    keep = (conf >= threshold) & saved.in_roi(boxes, polygons)
    boxes, conf = boxes[keep], conf[keep]
    neighbors = support_for(frame, boxes, observations)[int(policy)]
    keep = (conf >= protect) | (neighbors >= at_least)
    height = boxes[:, 3] - boxes[:, 1]
    if limit > 0:
        keep &= (height >= limit) | (conf >= size_score)
    elif limit < 0:
        keep &= (height < -limit) | (conf >= size_score)
    return (boxes[keep], conf[keep]) if with_scores else boxes[keep]


def neighbor_support(frame, boxes, tile, full):
    support = np.zeros(len(boxes), dtype=np.int8)
    for index in (frame - 2, frame - 1, frame + 1, frame + 2):
        if index in tile:
            coords, conf = tile[index]
            support += (overlaps_xyxy(boxes, coords[conf >= .10]) >= .35).any(axis=1)
        elif 0 <= index < len(full):
            coords, conf = full[index]
            support += (overlaps_xyxy(boxes, coords[conf >= .10]) >= .35).any(axis=1)
    return support


@njit(cache=True)
def select_additions(rule, score, height, support, nearest_base, tile_iou):
    threshold, nms, max_height, at_least, protect = rule
    active = np.empty(len(score), dtype=np.int64)
    n = 0
    for i in range(len(score)):
        if score[i] < threshold:
            break
        if (height[i] > max_height or nearest_base[i] >= nms
                or (support[i] < at_least and (protect == 0 or score[i] < protect))):
            continue
        unique = True
        for j in range(n):
            if tile_iou[i, active[j]] >= nms:
                unique = False
                break
        if unique:
            active[n] = i
            n += 1
    return active[:n]


def fused_boxes(base, frame, full, tiles, rule):
    coords, conf = tiles[frame]
    keep = conf >= rule[0]
    coords, conf = coords[keep], conf[keep]
    votes = neighbor_support(frame, coords, tiles, full)
    indices = select_additions(rule, conf, coords[:, 3] - coords[:, 1], votes,
                               overlaps_xyxy(coords, base).max(axis=1, initial=0.),
                               overlaps_xyxy(coords, coords))
    return np.concatenate((base, coords[indices]))


def evaluate(video, wanted, labels, rois, full, tiles, rules, params):
    results = np.zeros((2, 2, len(params), 3), dtype=np.int64)
    requested = set(wanted)
    with labels.open(f"labels/roi/{video}.jsonl") as lines:
        for frame, raw in enumerate(lines):
            if frame not in requested:
                continue
            row = json.loads(raw)
            assert row["frame_idx"] == frame and row["video_id"] == video
            truth, classes, _ = label_arrays(row)
            roi = rois(frame)
            for cid in range(2):
                gt = truth[classes == cid]
                base = baseline_boxes(frame, full[cid], roi, rules[cid])
                coords, conf = tiles[cid][frame]
                select = conf >= params[1:, 0].min()
                coords, conf = coords[select], conf[select]
                matches = match_indices(overlaps_xyxy(base, gt), np.asarray(EVAL_IOU))
                tile_iou = overlaps_xyxy(coords, coords)
                label_iou = overlaps_xyxy(coords, gt)
                near_base = overlaps_xyxy(coords, base).max(axis=1, initial=0.)
                votes = neighbor_support(frame, coords, tiles[cid], full[cid])
                for i, iou in enumerate(EVAL_IOU):
                    assigned = matches[i][matches[i] >= 0]
                    used = np.zeros(len(gt), dtype=np.bool_)
                    used[assigned] = True
                    results[i, cid] += merge_counts(params, conf, coords[:, 3] - coords[:, 1], votes,
                                                    near_base, len(assigned), len(base) - len(assigned),
                                                    used, tile_iou, label_iou, iou)
    return results


def utility(counts, target=MICRO_REFERENCE):
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    return 2 * tp - target * (2 * tp + fp + fn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "full"))
    args = parser.parse_args()
    patch = json.loads(LABELS.with_name("ket_qua_cham_lai.json").read_text())
    with LABELS.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == patch["patched_labels_sha256"]
    prior = json.loads((OUT.parent / "f1_refinement_025/summary.json").read_text())
    config = prior["max_micro_on_same_test"]["settings"]
    rules = [local_rule(config[name])[0] for name in ("pedestrian", "motorcycle")]
    params = settings()
    start = time.perf_counter()
    per_video, sizes = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as labels:
        manifest, rois = manifest_and_rois(archive)
        for video in sorted(manifest["videos_included"]):
            length = manifest["per_video"][video]["frames"]
            wanted = pilot_frames(length) if args.phase == "pilot" else np.arange(length)
            full = read_full_frame(video, length, patch)
            tiles = read_tiles(args.phase, video, wanted, patch)
            per_video[video] = evaluate(video, wanted, labels, rois[video], full, tiles, rules, params)
            sizes[video] = len(wanted)
            print(f"{video}: {len(wanted)} scored | {time.perf_counter() - start:.1f}s", flush=True)
    total = np.sum(list(per_video.values()), axis=0)
    if args.phase == "full":
        for i, name in enumerate(("pedestrian", "motorcycle")):
            expected = prior["max_micro_on_same_test"]["by_class"][name]
            np.testing.assert_array_equal(total[0, i, 0], [expected[k] for k in ("TP", "FP", "FN")], err_msg=name)
    best = utility(total[0]).argmax(axis=1)
    held = {}
    for site in sorted({video.split("_")[0] for video in per_video}):
        train = np.sum([counts[0] for video, counts in per_video.items() if not video.startswith(site + "_")], axis=0)
        held[site] = utility(train).argmax(axis=1).tolist()
    result = {"labels_sha256": patch["patched_labels_sha256"], "evaluation_ious": EVAL_IOU,
              "checkpoint_sha256": patch["checkpoint_sha256"], "frames": sum(sizes.values()), "frames_by_video": sizes,
              "parameters": params.tolist(), "columns": ["confidence", "merge_nms", "max_height_px", "neighbor_frames", "skip_support_at"],
              "per_video": {v: rows.tolist() for v, rows in per_video.items()}, "best": best.tolist(), "held": held}
    write_json(OUT / f"tiles_{args.phase}.json", result)
    for cid, index in enumerate(best):
        print(cid, "baseline", metrics(total[0, cid, 0]), "best", metrics(total[0, cid, index]),
              params[index], "micro utility gain", utility(total[0, cid, index] - total[0, cid, 0]), flush=True)


if __name__ == "__main__":
    main()

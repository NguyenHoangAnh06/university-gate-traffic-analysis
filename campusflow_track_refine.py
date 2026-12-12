"""Suppress persistent duplicate tracks and recover missed boxes from real proposals."""

import argparse
from itertools import product
import json
import time
import zipfile

from numba import njit
import numpy as np

import campusflow_coco_refine as coco
from campusflow_coco_refined_baseline import EVAL_IOUS, load_predictions
from campusflow_hybrid_fusion import OUT as BASE, all_counts, choose, per_frame_counts, score_arrays
from campusflow_hybrid_verify import labeled_boxes, load_frame_boxes, save_frame_boxes, source_configs
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_classes, match_indices, overlaps_xyxy
from campusflow_m05_score_tiles import merge_counts, read_full_frame, read_tiles, select_additions
from campusflow_m05_tiled_inference import DETAIL_OUT as OUT
from campusflow_m05_truck_tracks import LABELS, Tracker
from campusflow_relabel_eval import class_and_micro
from kaggle_baselines.runtime import write_json


INPUT = "fusion_after_verification"
STAGES = ("dedup", "recover")
RECOVERY_MODES = ("proposal_score", "track_iou", "combined")


def tracks(data, max_gap=4):
    tracker = Tracker(max_gap=max_gap)
    assignments = [tracker.update(i, coords, np.zeros(len(coords))) for i, coords in enumerate(data)]
    indices = [{int(t): j for j, t in enumerate(ids)} for ids in assignments]
    return assignments, indices, tracker.tracks


def intersection_properties(a, b):
    sa = np.maximum(a[:, 2:] - a[:, :2], 1.)
    sb = np.maximum(b[:, 2:] - b[:, :2], 1.)
    intersection = np.prod(np.maximum(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0.), axis=1)
    area_a, area_b = np.prod(sa, axis=1), np.prod(sb, axis=1)
    overlap = intersection / (area_a + area_b - intersection)
    inside = intersection / np.minimum(area_a, area_b)
    centers = np.linalg.norm((a[:, :2] + a[:, 2:] - b[:, :2] - b[:, 2:]) * .5, axis=1)
    relative = centers / np.maximum(np.linalg.norm(sa, axis=1), np.linalg.norm(sb, axis=1))
    return overlap, inside, relative


def duplicate_evidence(data, frame, assignments, index):
    boxes, current = data[frame], assignments[frame]
    first, second = np.triu_indices(len(boxes), 1)
    overlap, inside, distance = intersection_properties(boxes[first], boxes[second])
    potential = (overlap >= .33) | ((inside >= .80) & (distance <= .22))
    first, second = first[potential], second[potential]
    common = np.zeros(len(first), dtype=np.int8)
    support = np.zeros(len(boxes), dtype=np.int8)
    for near in range(max(0, frame - 3), min(len(data), frame + 4)):
        if near == frame:
            continue
        lookup = index[near]
        at = np.fromiter((lookup.get(int(t), -1) for t in current), dtype=np.int64, count=len(current))
        support += at >= 0
        left, right = at[first], at[second]
        present = (left >= 0) & (right >= 0)
        local = data[near]
        iou, contained, separation = intersection_properties(local[left[present]], local[right[present]])
        common[present] += (iou >= .40) | ((contained >= .85) & (separation <= .17))
    pairs = (first, second, overlap[potential], inside[potential], distance[potential], common)
    return pairs, support


@njit(cache=True)
def duplicate_mask(count, pairs, priority, rule):
    first, second, overlap, inside, distance, common = pairs
    iou, containment, min_common, rank_mode = rule
    suppressed = np.zeros(count, dtype=np.bool_)
    connected = np.zeros((count, count), dtype=np.bool_)
    for k in range(len(first)):
        if common[k] >= min_common and (overlap[k] >= iou or (inside[k] >= containment and distance[k] <= .16)):
            a, b = first[k], second[k]
            connected[a, b] = True
            connected[b, a] = True
    for k in range(count):
        i = k if rank_mode == 0 else priority[k]
        if not suppressed[i]:
            for l in range(k + 1, count):
                j = l if rank_mode == 0 else priority[l]
                if connected[i, j]:
                    suppressed[j] = True
    return ~suppressed


def track_candidates(timelines, length):
    rows = [[] for _ in range(length)]
    for history in timelines:
        for i, ((first, a, _), (last, b, _)) in enumerate(zip(history[:-1], history[1:], strict=True)):
            gap = last - first
            if gap <= 1:
                continue
            span = min(i + 1, 4) + min(len(history) - i - 1, 4)
            for k in range(1, gap):
                rows[first + k].append(np.r_[(a * (gap - k) + b * k) / gap, span, gap])
    return [np.asarray(r, dtype=np.float64).reshape(-1, 6) for r in rows]


def recovery_pool(frame, gaps, observation, tile, extra=None):
    if not len(gaps):
        return np.empty((0, 4)), np.empty((0, 3)), np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int64)
    all_boxes, all_scores = [], []
    for i in range(2):
        for source in (observation[i][frame], tile[i][frame]):
            boxes, scores = source
            keep = scores >= .06
            all_boxes.append(boxes[keep])
            all_scores.append(scores[keep])
    if extra is not None:
        boxes, scores = extra
        all_boxes.append(boxes)
        all_scores.append(scores)
    boxes, score = np.concatenate(all_boxes), np.concatenate(all_scores)
    if not len(boxes):
        return boxes, np.empty((0, 3)), np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int64)
    overlap = overlaps_xyxy(boxes, gaps[:, :4])
    # A gap provides a candidate only when the box lies on the predicted trajectory.
    best = overlap.argmax(axis=1)
    best_iou = overlap[np.arange(len(best)), best]
    keep = best_iou >= .35
    boxes, score, best, best_iou = boxes[keep], score[keep], best[keep], best_iou[keep]
    combined = np.sqrt(score * best_iou)
    support = np.minimum(gaps[best, 4], 8).astype(np.int8)
    return boxes, np.column_stack((score, best_iou, combined)), support, best


def read_raw(video, length, source, patch):
    whole = source["coco"]["temporal"]["settings"]
    rows, offsets = load_predictions(video, length, source["checkpoint_sha256"])
    c_full = coco.observations(rows, offsets, whole)
    c_tile = coco.read_tiles(video, np.arange(length), "full", coco.report("baseline"))
    m_full = read_full_frame(video, length, patch)
    m_tile = read_tiles("full", video, np.arange(length), patch)
    return [(tuple((c_full[c], m_full[c])), tuple((c_tile[c], m_tile[c]))) for c in range(2)]


def stage_options(stage):
    if stage == "dedup":
        return np.asarray([(1.1, 1.1, 0, 0), *product((.35, .45, .55, .65, .75, .85), (1.1, .85, .95),
                                                      (0, 1, 2, 3, 4), (0, 1))])
    return np.asarray([(1.1, .35, 1080., 0, 0.), *product((.12, .20, .30, .40, .50, .60, .70),
                                                          (.18, .28, .40, .55), (64., 120., 1080.), (0, 4, 6, 8), (0,))])


def recover_choices(boxes, values, count, group, before, roi, one_per_track):
    keep = saved.in_roi(boxes, roi)
    boxes, values, count = boxes[keep], values[keep], count[keep]
    overlap = overlaps_xyxy(boxes, before).max(axis=1, initial=0.)
    pair = overlaps_xyxy(boxes, boxes)
    if one_per_track:
        kept_groups = group[keep]
        pair[kept_groups[:, None] == kept_groups[None, :]] = 1.
    orders = [np.argsort(-values[:, k], kind="stable") for k in range(len(RECOVERY_MODES))]
    return boxes, values, count, overlap, pair, orders


def recovery_grid(candidates, before, truth, options):
    boxes, values, count, overlap, pair, orders = candidates
    matched = match_indices(overlaps_xyxy(before, truth), EVAL_IOUS)
    with_gt = overlaps_xyxy(boxes, truth)
    out = np.zeros((2, len(RECOVERY_MODES), len(options), 3), dtype=np.int64)
    for i, iou in enumerate(EVAL_IOUS):
        chosen = matched[i][matched[i] >= 0]
        used = np.zeros(len(truth), dtype=bool)
        used[chosen] = True
        for k, order in enumerate(orders):
            if not len(order):
                out[i, k] = len(chosen), len(before) - len(chosen), len(truth) - len(chosen)
                continue
            coord = boxes[order]
            out[i, k] = merge_counts(options, values[order, k], coord[:, 3] - coord[:, 1], count[order],
                                     overlap[order], len(chosen), len(before) - len(chosen), used,
                                     pair[np.ix_(order, order)], with_gt[order], iou)
    return out


def supplemental(candidates, rule, mode):
    boxes, values, count, overlap, pair, orders = candidates
    order = orders[mode]
    coords = boxes[order]
    selected = select_additions(rule, values[order, mode], coords[:, 3] - coords[:, 1], count[order],
                                overlap[order], pair[np.ix_(order, order)])
    return coords[selected]


def prepare_frames(manifest, video, phase, max_gap):
    length = manifest["per_video"][video]["frames"]
    frames = np.arange(length)
    root = BASE if phase == "dedup" else OUT / "dedup"
    rows, offsets, signature = load_frame_boxes(root / "predictions" / f"{video}.npz", frames)
    original = [rows[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    boxes = [[x[x[:, 4] == cid, :4] for x in original] for cid in range(2)]
    return frames, original, boxes, [tracks(group, max_gap) for group in boxes], signature


def evaluate(stage, manifest, rois, annotations, source, patch, report, apply, max_gap, one_per_track):
    name = stage if max_gap == 4 else f"{stage}_gap{max_gap}"
    directory = OUT / (f"{name}_single" if one_per_track else name)
    directory.mkdir(exist_ok=True, parents=True)
    options = stage_options(stage)
    if apply:
        choice = json.loads((directory / "grid.json").read_text())
        destination = directory / "predictions"
        destination.mkdir(exist_ok=True)
    modes = 1 if stage == "dedup" else len(RECOVERY_MODES)
    results, constant = {}, {}
    start = time.perf_counter()
    for video in sorted(manifest["videos_included"]):
        frames, original, boxes, tracking, signature = prepare_frames(manifest, video, stage, max_gap)
        if stage == "recover":
            raw = read_raw(video, len(frames), source, patch)
            gaps = [track_candidates(item[2], len(frames)) for item in tracking]
        if apply:
            predictions = []
        else:
            counts = np.zeros((2, 2, modes, len(options), 3), dtype=np.int64)
        with annotations.open(f"labels/roi/{video}.jsonl") as lines:
            for frame, line in enumerate(lines):
                row = json.loads(line)
                assert row["frame_idx"] == frame
                gt, classes, _ = label_arrays(row)
                roi = rois[video](frame)
                frame_output = [original[frame][original[frame][:, 4] >= 2]]
                for cid in range(2):
                    same = gt[classes == cid]
                    base = boxes[cid][frame]
                    if stage == "dedup":
                        evidence, support = duplicate_evidence(boxes[cid], frame, *tracking[cid][:2])
                        priority = np.argsort(-support, kind="stable")
                        if apply:
                            selected = options[choice["choice"][cid][1]]
                            mask = duplicate_mask(len(base), evidence, priority, selected)
                            frame_output.append(labeled_boxes(base[mask], cid))
                        else:
                            seen = {}
                            for k, rule in enumerate(options):
                                mask = duplicate_mask(len(base), evidence, priority, rule)
                                key = mask.tobytes()
                                if key not in seen:
                                    seen[key] = per_frame_counts(base[mask], same)
                                counts[:, cid, 0, k] += seen[key]
                    else:
                        candidates = recover_choices(*recovery_pool(frame, gaps[cid][frame], *raw[cid]), base, roi,
                                                     one_per_track)
                        if apply:
                            mode, k = choice["choice"][cid]
                            frame_output.append(labeled_boxes(np.concatenate((base, supplemental(candidates, options[k], mode))), cid))
                        else:
                            counts[:, cid] += recovery_grid(candidates, base, same, options)
                if apply:
                    predictions.append(np.concatenate(frame_output))
        if apply:
            target = destination / f"{video}.npz"
            new_signature = json.dumps({"parent": json.loads(signature), "stage": stage, "choice": choice["settings"],
                                        "max_association_gap": max_gap, "one_per_track": one_per_track}, sort_keys=True)
            save_frame_boxes(target, frames, predictions, new_signature)
            counts = score_saved(target, frames, video, annotations)
        else:
            existing = np.stack([all_counts(report["by_video"][video][str(iou)]) for iou in EVAL_IOUS])
            for mode in range(modes):
                np.testing.assert_array_equal(counts[:, :, mode, 0], existing[:, :2])
            constant[video] = existing[:, 2:]
        results[video] = counts
        print(f"{video}: {stage} {'verified' if apply else 'grid'} | {time.perf_counter() - start:.1f}s", flush=True)
    total = np.sum(list(results.values()), axis=0)
    if apply:
        by_iou = {str(iou): class_and_micro(total[k]) for k, iou in enumerate(EVAL_IOUS)}
        for k, iou in enumerate(EVAL_IOUS):
            np.testing.assert_array_equal(total[k], all_counts(choice["by_iou"][str(iou)]))
        result = {"frames": report["frames"], "videos": len(results), "settings": choice["settings"],
                  "max_association_gap": max_gap, "one_per_track": one_per_track, "by_iou": by_iou,
                  "by_video": {v: {str(iou): class_and_micro(counts[k]) for k, iou in enumerate(EVAL_IOUS)}
                               for v, counts in results.items()}}
        write_json(directory / "summary.json", result)
    else:
        fixed = np.sum(list(constant.values()), axis=0)
        selected = choose(total[0], fixed[0].sum(axis=0), report["by_iou"]["0.25"]["f1"])
        best = np.concatenate((score_arrays(total, selected), fixed), axis=1)
        by_iou = {str(iou): class_and_micro(best[k]) for k, iou in enumerate(EVAL_IOUS)}
        settings = {CLASSES[cid]: {"mode": RECOVERY_MODES[mode] if stage == "recover" else "coincident_trajectories",
                                 "parameters": options[k].tolist()} for cid, (mode, k) in enumerate(selected)}
        write_json(directory / "grid.json", {"choice": selected, "settings": settings, "frames": report["frames"],
                                            "by_iou": by_iou, "variants_per_class": modes * len(options)})
    print(stage, {k: v["f1"] for k, v in by_iou.items()}, flush=True)


def score_saved(path, frames, video, annotations):
    rows, offsets, _ = load_frame_boxes(path, frames)
    totals = np.zeros((2, 5, 3), dtype=np.int64)
    with annotations.open(f"labels/roi/{video}.jsonl") as lines:
        for frame, line in enumerate(lines):
            gt, classes, _ = label_arrays(json.loads(line))
            selected = rows[offsets[frame]:offsets[frame + 1]]
            cid = selected[:, 4].astype(np.int64)
            overlap = overlaps_xyxy(selected[:, :4], gt)
            matched = match_classes(overlap, cid, classes, EVAL_IOUS)
            n_pred, n_gt = np.bincount(cid, minlength=5), np.bincount(classes, minlength=5)
            for i, matches in enumerate(matched):
                tp = np.bincount(cid[matches >= 0], minlength=5)
                totals[i] += np.column_stack((tp, n_pred - tp, n_gt - tp))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--gap", type=int, default=4)
    parser.add_argument("--one-per-track", action="store_true")
    args = parser.parse_args()
    if args.gap < 2 or (args.stage == "dedup" and (args.gap != 4 or args.one_per_track)):
        parser.error("Use a gap of at least 2 for recovery or 4 for deduplication")
    source, _, patch, _ = source_configs()
    base = BASE if args.stage == "dedup" else OUT / "dedup"
    report = json.loads((base / "summary.json").read_text())
    with zipfile.ZipFile(ARCHIVE) as images, zipfile.ZipFile(LABELS) as annotations:
        manifest, rois = manifest_and_rois(images)
        evaluate(args.stage, manifest, rois, annotations, source, patch, report, args.apply, args.gap, args.one_per_track)


if __name__ == "__main__":
    main()

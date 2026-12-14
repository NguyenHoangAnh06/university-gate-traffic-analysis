"""Measure cross-checking and fusion of pedestrian and motorcycle boxes."""

import argparse
from itertools import product
import json
import time
import zipfile

import numpy as np
from numba import njit

import campusflow_coco_refine as coco
from campusflow_coco_refined_baseline import EVAL_IOUS, load_predictions
from campusflow_hybrid_verify import (OUT as BASE, labeled_boxes, load_frame_boxes, refined_boxes,
                                     save_frame_boxes, source_configs)
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_classes, match_indices, overlaps_xyxy
from campusflow_m05_refinement_strict_check import local_rule
from campusflow_m05_score_tiles import merge_counts, read_full_frame, read_tiles, select_additions, utility
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import class_and_micro
from kaggle_baselines.runtime import write_json


OUT = BASE.parent / "hybrid_box_fusion_025"
FAMILIES = ("secondary_score", "cross_model_support", "geometric_mean")
MODELS = ((0, 1), (1, 0))
COUNTS = ("TP", "FP", "FN")


def config_for(coco_summary, m05):
    whole = coco_summary["coco"]["temporal"]["settings"]
    temporal = m05["whole_frame_temporal_settings"]
    refined = m05["new_max_micro"]["settings"]
    settings = []
    for cid, name in enumerate(CLASSES[:2]):
        coco_rule = (whole[f"{name}_rule"], *(coco_summary["coco"][key]["settings"][cid]
                      for key in ("tiles_add", "tiles_verify", "tiles_gap")))
        previous = refined[name]
        m05_rule = (local_rule(temporal[name])[0], previous["tile_fusion"], previous["verification"], previous["parameters"])
        settings.append(tuple(tuple(np.asarray(rule) for rule in rules) for rules in (coco_rule, m05_rule)))
    return whole, settings


def detector_support(boxes, full, tile):
    # Read corroborating scores from both the whole frame and its crops.
    values = np.zeros((len(boxes), 2))
    for i, (coords, scores) in enumerate((full, tile)):
        iou = overlaps_xyxy(boxes, coords)
        values[:, i] = np.where(iou >= .5, scores[None, :], 0.).max(axis=1, initial=0.)
    return values


def prepare(manifest, rois, annotations, coco_summary, m05, patch, signature):
    root = OUT / "alternate_boxes"
    root.mkdir(parents=True, exist_ok=True)
    whole, rules = config_for(coco_summary, m05)
    baseline = coco.report("baseline")
    start = time.perf_counter()
    for video in sorted(manifest["videos_included"]):
        length = manifest["per_video"][video]["frames"]
        frames = np.arange(length)
        path = root / f"{video}.npz"
        if path.exists():
            assert load_frame_boxes(path, frames)[2] == signature
            continue
        rows, positions, saved_signature = load_frame_boxes(BASE / "predictions" / f"{video}.npz", frames)
        assert json.loads(saved_signature) == json.loads(signature)["hybrid"]
        predicted, offsets = load_predictions(video, length, coco_summary["checkpoint_sha256"])
        full = (coco.observations(predicted, offsets, whole), read_full_frame(video, length, patch))
        tiles = (coco.read_tiles(video, frames, "full", baseline), read_tiles("full", video, frames, patch))
        prepared = []
        with annotations.open(f"labels/roi/{video}.jsonl") as lines:
            for frame, line in enumerate(lines):
                row = json.loads(line)
                assert row["frame_idx"] == frame
                roi = rois[video](frame)
                original = rows[positions[frame]:positions[frame + 1]]
                sources = []
                for cid, (primary, secondary) in enumerate(MODELS):
                    before = original[original[:, 4] == cid, :4]
                    after = refined_boxes(frame, full[secondary][cid], tiles[secondary][cid], roi,
                                          row["width"], row["height"], rules[cid][secondary])
                    for rank, coords in enumerate((before, after)):
                        signals = [detector_support(coords, full[j][cid][frame], tiles[j][cid][frame])
                                   for j in (primary, secondary)]
                        sources.append(np.column_stack((coords, np.full(len(coords), cid), np.full(len(coords), rank),
                                                        *signals)))
                prepared.append(np.concatenate(sources))
        assert len(prepared) == length
        save_frame_boxes(path, frames, prepared, signature)
        print(f"{video}: box evidence cached | {time.perf_counter() - start:.1f}s", flush=True)


def read_evidence(video, length, signature):
    rows, pos, sig = load_frame_boxes(OUT / "alternate_boxes" / f"{video}.npz", np.arange(length))
    assert sig == signature
    out = []
    for cid in range(2):
        data = [rows[a:b] for a, b in zip(pos[:-1], pos[1:], strict=True)]
        out.append([(r[(r[:, 4] == cid) & (r[:, 5] == 0)], r[(r[:, 4] == cid) & (r[:, 5] == 1)]) for r in data])
    return out


def grid():
    result = [(1.1, .35, 1080., 0, 0.)]
    for conf, nms, height, support, protect in product((.07, .12, .18, .25, .35, .50, .70),
                                                        (.12, .22, .35, .50, .65), (48., 85., 140., 1080.),
                                                        (0, 1, 2, 3), (0., .65)):
        if support or protect == 0:
            result.append((conf, nms, height, support, protect))
    return np.array(result)


def scores_and_support(data, frame):
    before, after = data[frame]
    source = after[:, 8:10].max(axis=1)
    opposite = after[:, 6:8].max(axis=1)
    support = np.zeros((2, len(after)), dtype=np.int8)
    for n in (frame - 2, frame - 1, frame + 1, frame + 2):
        if 0 <= n < len(data):
            a, b = data[n]
            own = (overlaps_xyxy(after[:, :4], b[:, :4]) >= .35).any(axis=1)
            other = (overlaps_xyxy(after[:, :4], a[:, :4]) >= .35).any(axis=1)
            support[0] += own
            support[1] += own | other
    return ((source, support[0]), (np.minimum(source, np.minimum(1., 1.6 * opposite)), support[1]),
            (np.sqrt(source * np.maximum(opposite, .025)), support[1]))


def score_grid(data, frame, gt, rules):
    before, alternate = data[frame]
    before, alternate = before[:, :4], alternate[:, :4]
    iou = overlaps_xyxy(before, gt)
    old_hits = match_indices(iou, EVAL_IOUS)
    gt_iou = overlaps_xyxy(alternate, gt)
    self_iou = overlaps_xyxy(alternate, alternate)
    nearest = overlaps_xyxy(alternate, before).max(axis=1, initial=0.)
    height = alternate[:, 3] - alternate[:, 1]
    result = np.zeros((2, len(FAMILIES), len(rules), 3), dtype=np.int64)
    for family, (score, support) in enumerate(scores_and_support(data, frame)):
        if not len(alternate):
            for k in range(2):
                hits = int(np.count_nonzero(old_hits[k] >= 0))
                result[k, family] = [hits, len(before) - hits, len(gt) - hits]
            continue
        order = np.argsort(-score, kind="stable")
        pair = self_iou[np.ix_(order, order)]
        for k, iou in enumerate(EVAL_IOUS):
            matched = old_hits[k][old_hits[k] >= 0]
            seen = np.zeros(len(gt), dtype=np.bool_)
            seen[matched] = True
            result[k, family] = merge_counts(rules, score[order], height[order], support[order], nearest[order],
                                             len(matched), len(before) - len(matched), seen, pair, gt_iou[order], iou)
    return result


def score_arrays(values, selection):
    return np.stack([values[:, cid, int(family), int(index)] for cid, (family, index) in enumerate(selection)], axis=1)


def choose(values, fixed, target):
    choice = []
    for _ in range(20):
        choice = [np.unravel_index(np.argmax(utility(values[cid], target=target)), values[cid].shape[:-1])
                  for cid in range(2)]
        tp, fp, fn = fixed + sum(values[cid, row, col] for cid, (row, col) in enumerate(choice))
        new = 2 * tp / (2 * tp + fp + fn)
        if abs(new - target) < 1e-13:
            break
        target = new
    return [[int(a), int(b)] for a, b in choice]


def all_counts(report):
    return np.array([[report["by_class"][name][key] for key in COUNTS] for name in CLASSES])


def tune(manifest, annotations, signature, base):
    rules = grid()
    start = time.perf_counter()
    per_video, fixed = {}, {}
    for video in sorted(manifest["videos_included"]):
        length = manifest["per_video"][video]["frames"]
        data = read_evidence(video, length, signature)
        total = np.zeros((2, 2, len(FAMILIES), len(rules), 3), dtype=np.int64)
        with annotations.open(f"labels/roi/{video}.jsonl") as lines:
            for frame, line in enumerate(lines):
                label = json.loads(line)
                targets, ids, _ = label_arrays(label)
                for cid in range(2):
                    total[:, cid] += score_grid(data[cid], frame, targets[ids == cid], rules)
        old = np.stack([all_counts(base["by_video"][video][str(iou)]) for iou in EVAL_IOUS])
        for family in range(len(FAMILIES)):
            np.testing.assert_array_equal(total[:, :, family, 0], old[:, :2])
        per_video[video] = total
        fixed[video] = old[:, 2:]
        print(f"{video}: fusion grid | {time.perf_counter() - start:.1f}s", flush=True)
    values = np.sum(list(per_video.values()), axis=0)
    constant = np.sum(list(fixed.values()), axis=0)
    target = base["by_iou"]["0.25"]["f1"]
    picked = choose(values[0], constant[0].sum(axis=0), target)
    full = np.concatenate((score_arrays(values, picked), constant), axis=1)
    sites = sorted({v.split("_")[0] for v in per_video})
    held, held_rules = [], {}
    for site in sites:
        train = [v for v in per_video if not v.startswith(site + "_")]
        test = [v for v in per_video if v not in train]
        selected = choose(np.sum([per_video[v][0] for v in train], axis=0),
                          np.sum([fixed[v][0] for v in train], axis=(0, 1)), target)
        held_rules[site] = selected
        held.append(np.concatenate((score_arrays(np.sum([per_video[v] for v in test], axis=0), selected),
                                    np.sum([fixed[v] for v in test], axis=0)), axis=1))
    held_total = np.sum(held, axis=0)
    result = {"frames": base["frames"], "rule_grid": rules.tolist(), "families": FAMILIES, "choice": picked,
              "grid_size_per_class": len(rules) * len(FAMILIES),
              "by_iou": {str(iou): class_and_micro(full[i]) for i, iou in enumerate(EVAL_IOUS)},
              "held_campus_choice": held_rules,
              "held_campus_by_iou": {str(iou): class_and_micro(held_total[i]) for i, iou in enumerate(EVAL_IOUS)}}
    write_json(OUT / "additive_grid.json", result)
    print("additive", picked, [class_and_micro(data)["f1"] for data in full], flush=True)


def fused_frame(data, frame, family, rule):
    before, alternate = data[frame]
    a, b = before[:, :4], alternate[:, :4]
    s, votes = scores_and_support(data, frame)[family]
    order = np.argsort(-s, kind="stable")
    selected = select_additions(rule, s[order], b[order, 3] - b[order, 1], votes[order],
                                overlaps_xyxy(b[order], a).max(axis=1, initial=0.), overlaps_xyxy(b[order], b[order]))
    return np.concatenate((before, alternate[order[selected]]))


def refined_tracks(data, frame):
    rows = data[frame]
    support = np.zeros(len(rows), dtype=np.int8)
    for adjacent in (frame - 2, frame - 1, frame + 1, frame + 2):
        if 0 <= adjacent < len(data):
            support += (overlaps_xyxy(rows[:, :4], data[adjacent][:, :4]) >= .40).any(axis=1)
    return support


def route_scores(rows):
    first = rows[:, 6:8].max(axis=1)
    second = rows[:, 8:10].max(axis=1)
    return np.where(rows[:, 5] == 0, first, second), np.where(rows[:, 5] == 0, second, first)


def filter_boxes(rows, support, rule):
    protect, confirm, min_frames, limit = rule
    own, cross = route_scores(rows)
    return ((own >= protect) | (cross >= confirm) | (support >= min_frames)
            | (rows[:, 3] - rows[:, 1] > limit))


@njit(cache=True)
def prune_grid(overlap, own, cross, support, height, options):
    totals = np.zeros((2, len(options), 3), dtype=np.int64)
    ids = np.empty(len(own), dtype=np.int64)
    used = np.empty(overlap.shape[1], dtype=np.bool_)
    for k, (protect, confirm, frames, limit) in enumerate(options):
        n = 0
        for i in range(len(own)):
            if own[i] >= protect or cross[i] >= confirm or support[i] >= frames or height[i] > limit:
                ids[n] = i
                n += 1
        for step, threshold in enumerate(EVAL_IOUS):
            used[:] = False
            matched = 0
            for i in ids[:n]:
                box, value = -1, threshold
                for j in range(overlap.shape[1]):
                    if not used[j] and overlap[i, j] >= value:
                        box, value = j, overlap[i, j]
                if box >= 0:
                    used[box] = True
                    matched += 1
            totals[step, k] = (matched, n - matched, overlap.shape[1] - matched)
    return totals


def matched_supplements(rows, alternatives):
    primary, secondary = rows[:, :4], alternatives[:, :4]
    targets = primary.copy()
    iou = np.zeros(len(primary))
    if len(primary) and len(secondary):
        pair = overlaps_xyxy(primary, secondary)
        right, left = pair.argmax(axis=1), pair.argmax(axis=0)
        back = left[right] == np.arange(len(primary))
        iou[back] = pair[np.flatnonzero(back), right[back]]
        targets[back] = secondary[right[back]]
    return targets, iou


def blend_boxes(rows, targets, iou, roi, rule):
    threshold, weight, limit = rule
    base = rows[:, :4]
    updated = base.copy()
    keep = ((rows[:, 5] == 0) & (iou >= threshold) & (base[:, 3] - base[:, 1] <= limit))
    candidate = base[keep] * (1 - weight) + targets[keep] * weight
    in_roi = saved.in_roi(candidate, roi)
    updated[np.flatnonzero(keep)[in_roi]] = candidate[in_roi]
    return updated


def per_frame_counts(boxes, gt):
    matches = match_indices(overlaps_xyxy(boxes, gt), EVAL_IOUS)
    tp = np.count_nonzero(matches >= 0, axis=1)
    return np.column_stack((tp, len(boxes) - tp, len(gt) - tp))


def blend_grid(rows, targets, iou, roi, options, gt):
    original = rows[:, :4]
    height = original[:, 3] - original[:, 1]
    eligible = rows[:, 5] == 0
    candidates = {}
    visited = {b"": per_frame_counts(original, gt)}
    result = np.empty((2, len(options), 3), dtype=np.int64)
    for k, (threshold, weight, limit) in enumerate(options):
        if weight == 0:
            result[:, k] = visited[b""]
            continue
        if weight not in candidates:
            proposal = original * (1 - weight) + targets * weight
            candidates[weight] = (proposal, saved.in_roi(proposal, roi))
        proposal, inside = candidates[weight]
        keep = eligible & inside & (iou >= threshold) & (height <= limit)
        if not keep.any():
            result[:, k] = visited[b""]
            continue
        key = weight, keep.tobytes()
        if key not in visited:
            boxes = original.copy()
            boxes[keep] = proposal[keep]
            visited[key] = per_frame_counts(boxes, gt)
        result[:, k] = visited[key]
    return result


def read_rules():
    grid_result = json.loads((OUT / "additive_grid.json").read_text())
    add = [(family, np.asarray(grid_result["rule_grid"][index])) for family, index in grid_result["choice"]]
    return grid_result, add


def secondary_stage(stage, manifest, rois, annotations, signature, base):
    previous, add = read_rules()
    if stage == "prune":
        options = [(0., 0., 0, 1080.), *product((.10, .18, .28, .40, .58, .75, .90), (.06, .12, .20, .32),
                                               (1, 2, 3), (42., 72., 120., 1080.))]
    else:
        previous = json.loads((OUT / "prune.json").read_text())
        pruning = np.array(previous["selected"])
        options = [(1.1, 0., 1080.), *product((.32, .45, .55, .68, .80), (.25, .50, .75, 1.), (48., 90., 1080.))]
    grid_options = np.asarray(options)
    by_video, fixed = {}, {}
    start = time.perf_counter()
    for v in sorted(manifest["videos_included"]):
        length = manifest["per_video"][v]["frames"]
        data = read_evidence(v, length, signature)
        merged = [[fused_frame(data[cid], frame, *add[cid]) for frame in range(length)] for cid in range(2)]
        totals = np.zeros((2, 2, len(options), 3), dtype=np.int64)
        with annotations.open(f"labels/roi/{v}.jsonl") as lines:
            for frame, line in enumerate(lines):
                row = json.loads(line)
                gt, ids, _ = label_arrays(row)
                for cid in range(2):
                    truth = gt[ids == cid]
                    rows = merged[cid][frame]
                    support = refined_tracks(merged[cid], frame)
                    if stage == "prune":
                        own, cross = route_scores(rows)
                        totals[:, cid] += prune_grid(overlaps_xyxy(rows[:, :4], truth), own, cross, support,
                                                     rows[:, 3] - rows[:, 1], grid_options)
                    else:
                        roi = rois[v](frame)
                        rows = rows[filter_boxes(rows, support, pruning[cid])]
                        replacements, overlap = matched_supplements(rows, data[cid][frame][1])
                        totals[:, cid] += blend_grid(rows, replacements, overlap, roi, options, truth)
        by_video[v] = totals
        fixed[v] = np.stack([all_counts(base["by_video"][v][str(iou)])[2:] for iou in EVAL_IOUS])
        print(f"{v}: {stage} grid | {time.perf_counter() - start:.1f}s", flush=True)
    total = np.sum(list(by_video.values()), axis=0)
    fixed_all = np.sum(list(fixed.values()), axis=0)
    for i, iou in enumerate(EVAL_IOUS):
        np.testing.assert_array_equal(total[i, :, 0], all_counts(previous["by_iou"][str(iou)])[:2])
    selection = choose(total[0, :, None], fixed_all[0].sum(axis=0), previous["by_iou"]["0.25"]["f1"])
    chosen = [index for _, index in selection]
    result = np.concatenate((score_arrays(total[:, :, None], selection), fixed_all), axis=1)
    info = {"frames": base["frames"], "selected": [options[index] for index in chosen], "variants": len(options),
            "by_iou": {str(iou): class_and_micro(result[i]) for i, iou in enumerate(EVAL_IOUS)}}
    write_json(OUT / f"{stage}.json", info)
    print(stage, info["selected"], [class_and_micro(r)["f1"] for r in result], flush=True)


def verify(manifest, rois, annotations, signature, source, base):
    add_report, add = read_rules()
    prune = json.loads((OUT / "prune.json").read_text())
    blend = json.loads((OUT / "blend.json").read_text())
    selected = json.dumps({"source": json.loads(signature), "add": add_report["choice"], "prune": prune["selected"],
                           "blend": blend["selected"]}, sort_keys=True)
    out = OUT / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    results, frames_checked, maximum = {}, 0, 0
    for video in sorted(manifest["videos_included"]):
        length = manifest["per_video"][video]["frames"]
        frames = np.arange(length)
        base_rows, base_offsets, original_signature = load_frame_boxes(BASE / "predictions" / f"{video}.npz", frames)
        assert original_signature == source
        data = read_evidence(video, length, signature)
        merged = [[fused_frame(data[cid], frame, *add[cid]) for frame in frames] for cid in range(2)]
        predictions = []
        for frame in frames:
            base_frame = base_rows[base_offsets[frame]:base_offsets[frame + 1]]
            boxes = [base_frame[base_frame[:, 4] >= 2]]
            for cid in range(2):
                rows = merged[cid][frame]
                rows = rows[filter_boxes(rows, refined_tracks(merged[cid], frame), prune["selected"][cid])]
                replacements, overlap = matched_supplements(rows, data[cid][frame][1])
                coords = blend_boxes(rows, replacements, overlap, rois[video](frame), blend["selected"][cid])
                boxes.append(labeled_boxes(coords, cid))
            predictions.append(np.concatenate(boxes))
        file = out / f"{video}.npz"
        save_frame_boxes(file, frames, predictions, selected)
        rows, offsets, stored = load_frame_boxes(file, frames)
        assert stored == selected and np.isfinite(rows).all()
        counts = np.zeros((2, 5, 3), dtype=np.int64)
        with annotations.open(f"labels/roi/{video}.jsonl") as lines:
            for frame, row in enumerate(lines):
                gt, ids, _ = label_arrays(json.loads(row))
                preds = rows[offsets[frame]:offsets[frame + 1]]
                classes = preds[:, 4].astype(np.int64)
                assert saved.in_roi(preds[:, :4], rois[video](frame)).all()
                matches = match_classes(overlaps_xyxy(preds[:, :4], gt), classes, ids, EVAL_IOUS)
                n_pred = np.bincount(classes, minlength=5)
                n_labels = np.bincount(ids, minlength=5)
                for i, status in enumerate(matches):
                    tp = np.bincount(classes[status >= 0], minlength=5)
                    counts[i] += np.column_stack((tp, n_pred - tp, n_labels - tp))
        results[video] = counts
        maximum = max(maximum, int(np.diff(offsets).max()))
        frames_checked += length
        print(f"{video}: saved pipeline rescored | {time.perf_counter() - start:.1f}s", flush=True)
    assert frames_checked == base["frames"]
    totals = np.sum(list(results.values()), axis=0)
    for i, iou in enumerate(EVAL_IOUS):
        np.testing.assert_array_equal(totals[i], all_counts(blend["by_iou"][str(iou)]))
    published = {"frames": frames_checked, "videos": len(results), "configuration": json.loads(selected),
                 "baseline": base["by_iou"], "maximum_predictions_per_frame": maximum,
                 "by_iou": {str(iou): class_and_micro(totals[i]) for i, iou in enumerate(EVAL_IOUS)},
                 "by_video": {v: {str(iou): class_and_micro(r[i]) for i, iou in enumerate(EVAL_IOUS)}
                              for v, r in results.items()},
                 "stages": {"additive": add_report["by_iou"], "prune": prune["by_iou"], "blend": blend["by_iou"]},
                 "held_campus_additive": add_report["held_campus_by_iou"]}
    write_json(OUT / "summary.json", published)
    print("verified", [class_and_micro(r)["f1"] for r in totals], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "tune", "prune", "blend", "verify"))
    args = parser.parse_args()
    coco_summary, m05, patch, source = source_configs()
    base = json.loads((BASE / "summary.json").read_text())
    signature = json.dumps({"hybrid": json.loads(source), "evidence": "full_and_tile_scores_at_iou_0.50_v1"}, sort_keys=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as annotations:
        manifest, rois = manifest_and_rois(archive)
        if args.stage == "prepare":
            prepare(manifest, rois, annotations, coco_summary, m05, patch, signature)
        elif args.stage == "tune":
            tune(manifest, annotations, signature, base)
        elif args.stage == "verify":
            verify(manifest, rois, annotations, signature, source, base)
        else:
            secondary_stage(args.stage, manifest, rois, annotations, signature, base)


if __name__ == "__main__":
    main()

"""Transfer the CampusFlow post-processing experiments to the stock COCO checkpoint."""

import argparse
from itertools import product
import json
import time
import zipfile

import numpy as np

from campusflow_coco_refined_baseline import EVAL_IOUS, LEVELS, NMS, load_predictions
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_frame_predictions import CHUNK
from campusflow_m05_gap_refinement import bridge
from campusflow_m05_neighbor_support import SUPPORT, count_settings, grids, support_for
from campusflow_m05_score_tiles import (baseline_boxes, evaluate, fused_boxes, merge_counts,
                                       per_class, settings as tile_settings, utility)
from campusflow_m05_select_refinements import rate, select
from campusflow_m05_tile_verification import covered, keep_verified, verify_frame
from campusflow_m05_tiled_inference import COCO_OUT as OUT, OUT as M05_OUT, SIGNATURE, pilot_frames
from campusflow_m05_truck_tracks import LABELS, grid_score, video_data
from campusflow_m05_truck_votes import VoteTracker, candidates as truck_candidates, evidence
from campusflow_relabel_eval import class_and_micro, metrics
from kaggle_baselines.runtime import write_json


def report(name):
    return json.loads((OUT / f"{name}.json").read_text())


def unpack(profile):
    return np.array([[profile["by_class"][name][key] for key in ("TP", "FP", "FN")] for name in CLASSES])


def best_rules(values, fixed, truck_floor=0):
    person, motorcycle, truck = values
    keep_truck = truck[truck_floor:]
    a, b, c = select((person, motorcycle, keep_truck), fixed, require_truck_gain=False)
    return int(a), int(b), int(c + truck_floor)


def observations(rows, offsets, settings):
    result = []
    for cid, name in enumerate(CLASSES[:2]):
        n = NMS.tolist().index(settings[name]["nms"])
        result.append([per_class(rows[a:b], cid) for a, b in offsets[:, n:n + 2]])
    return result


def neighbors(settings):
    out = []
    for cid, name in enumerate(CLASSES[:2]):
        peak = settings[name]["confidence"]
        raw = grids()[cid]
        filters = [tuple(row) for row in raw if row[0] >= .05 - 1e-9 and row[0] <= .25]
        filters += [(c, 0., 0., 0., 0., 0.) for c in LEVELS if c <= .35]
        filters += [(c, protect, policy, n, px, floor)
                    for c, (protect, policy, n), (px, floor) in product(
                        [x for x in LEVELS if .05 <= x <= min(.24, peak + .06)],
                        ((.12, 6, 1), (.17, 9, 1), (.20, 9, 2), (.25, 9, 2), (.30, 3, 3)),
                        ((0, 0), (24, .15), (48, .18), (70, .25))) if c < protect]
        values = np.asarray(list(dict.fromkeys([(peak, 0., 0., 0., 0., 0.), *filters])))
        values[:, 0] = values[:, 0].astype(np.float32)
        out.append(values)
    return out


def local_votes(data, rois, video, rules, labels):
    result = [np.zeros((2, len(p), 3), dtype=np.int64) for p in rules]
    with labels.open(f"labels/roi/{video}.jsonl") as pack:
        for frame, raw in enumerate(pack):
            row = json.loads(raw)
            assert row["frame_idx"] == frame
            gt, labels_cls, _ = label_arrays(row)
            roi = rois(frame)
            for cid, grid in enumerate(rules):
                coords, scores = data[cid][frame]
                keep = (scores >= np.float32(grid[:, 0].min())) & saved.in_roi(coords, roi)
                coords, scores = coords[keep], scores[keep]
                neighbor = support_for(frame, coords, data[cid])
                overlap = overlaps_xyxy(coords, gt[labels_cls == cid])
                for i, iou in enumerate(EVAL_IOUS):
                    result[cid][i] += count_settings(grid, scores, overlap, neighbor, coords[:, 3] - coords[:, 1], iou)
    return result


def cached_truck_grid(rows, offsets, length, manifest, labels, video, polygons, reference, candidates, anchors):
    nms = NMS.tolist().index(.20)
    parts = [rows[a:b] for a, b in offsets[:, nms:nms + 2]]
    boxes = np.concatenate(parts)
    indexes = np.r_[0, np.cumsum([len(x) for x in parts])]
    batches = [(boxes, indexes, np.arange(length))]
    values = []
    for conf in anchors:
        *data, local = video_data(video, length, manifest, labels, polygons, reference, tracker=VoteTracker(),
                                  evidence=evidence, batches=batches, return_local_evidence=True,
                                  anchor_confidence=float(np.float32(conf)))
        values.append(np.stack([grid_score(candidates, *data, iou, local) for iou in EVAL_IOUS]))
    return np.concatenate(values, axis=1)


def temporal(base, archive, labels, rois):
    profile = base["profiles"]["best_per_class"]
    rules = neighbors(profile["settings"])
    # Reuse the track-vote family, sampling the coarse grid before the fine passes.
    params, policies = truck_candidates()
    chosen = [*range(3), *range(3, len(params), 4)]
    params = params[chosen]
    policies = [policies[k] for k in chosen]
    anchors = [.35, .55, .70, .79, .9]
    by_video = {}
    start = time.perf_counter()
    checkpoint = base["checkpoint_sha256"]
    with np.load(OUT / "threshold_counts.npz", allow_pickle=False) as baseline_grid:
        for v, length in sorted(base["frames_by_video"].items()):
            rows, positions = load_predictions(v, length, checkpoint)
            full = observations(rows, positions, profile["settings"])
            data = local_votes(full, rois[v], v, rules, labels)
            tracks = cached_truck_grid(rows, positions, length, archive, labels, v, rois, base, params, anchors)
            reference = np.stack([unpack(profile["by_video"][v][str(iou)]) for iou in EVAL_IOUS])
            for cid in range(2):
                # Native cutoff and ROI settings were scored independently above.
                np.testing.assert_array_equal(data[cid][:, 0], reference[:, cid])
            original = baseline_grid[v]
            grid = original[:, NMS.tolist().index(.20), :, 4]
            for k, conf in enumerate(anchors):
                np.testing.assert_array_equal(tracks[:, k * len(params)], grid[:, LEVELS.tolist().index(conf)])
            by_video[v] = [*data, np.concatenate((reference[:, 4:5], tracks), axis=1)]
            print(f"{v}: temporal evaluation | {time.perf_counter() - start:.1f}s", flush=True)
    aggregate = tuple(np.sum([counts[cid] for counts in by_video.values()], axis=0) for cid in range(3))
    old = np.stack([unpack(profile["by_iou"][str(iou)]) for iou in EVAL_IOUS])
    choices = best_rules([a[0] for a in aggregate], old[0, 2:4].sum(axis=0))
    policies = [{"kind": "no_track", **profile["settings"]["truck"]},
                *[dict(policy, anchor_confidence=conf, nms=.20) for conf in anchors for policy in policies]]
    by_iou = old.copy()
    for i, cid in enumerate((0, 1, 4)):
        by_iou[:, cid] = aggregate[i][:, choices[i]]
    options = {v: [tables[cid][:, choices[cid]].tolist() for cid in range(3)] for v, tables in by_video.items()}
    rules_selected = [rules[cid][choices[cid]].tolist() for cid in range(2)]
    result = {"checkpoint_sha256": checkpoint, "labels_sha256": base["labels_sha256"], "frames": base["frames"],
              "settings": {**profile["settings"], "pedestrian_rule": rules_selected[0], "motorcycle_rule": rules_selected[1],
                           "truck_track_policy": policies[choices[2]]},
              "by_iou": {str(iou): class_and_micro(by_iou[k]) for k, iou in enumerate(EVAL_IOUS)},
              "by_video_counts": options}
    best_truck = int(rate(aggregate[2][0]).argmax())
    result["truck_focused"] = {"settings": policies[best_truck],
                               "by_iou": {str(iou): metrics(aggregate[2][k, best_truck]) for k, iou in enumerate(EVAL_IOUS)},
                               "by_video_counts": {v: tables[2][:, best_truck].tolist() for v, tables in by_video.items()}}
    write_json(OUT / "temporal.json", result)
    print("Temporal micro F1", result["by_iou"]["0.25"]["f1"], result["settings"], flush=True)


def read_tiles(video, wanted, phase, reference):
    out = [{}, {}]
    for lo in range(0, len(wanted), CHUNK):
        with np.load(OUT / "tiles" / f"{phase}_{video}_{lo:06d}.npz", allow_pickle=False) as data:
            source = json.loads(data["signature"].item())
            assert source == {**SIGNATURE, "checkpoint": reference["checkpoint_sha256"],
                              "labels": reference["labels_source_sha256"],
                              "class_mapping": {"1": 0, "4": 1, "3": 2, "6": 3, "8": 4}}
            frames, rows, offsets = data["frames"], data["rows"], data["offsets"]
            np.testing.assert_array_equal(frames, wanted[lo:lo + CHUNK])
        for frame, a, b in zip(frames, offsets[:-1], offsets[1:], strict=True):
            for cid in range(2):
                out[cid][frame] = per_class(rows[a:b], cid)
    return out


def tile_comparison(phase, base, labels, rois, family):
    ref = report("temporal")
    config = ref["settings"]
    rules = np.array([config["pedestrian_rule"], config["motorcycle_rule"]])
    target = ref["by_iou"]["0.25"]["f1"]
    if family != "add":
        add = report(f"tiles_{phase}_add")
        tile_params = np.asarray(add["settings"])
    if family == "gap":
        verify = report(f"tiles_{phase}_verify")
        verify_params = np.asarray(verify["settings"])
    if family == "add":
        params = tile_settings()
    elif family == "verify":
        params = np.array([(0., 1080., .08, 0.), *product((.12, .20, .30, .40, .55, .70), (56, 96, 1080),
                                                         (.08, .16), (.20, .35))])
    else:
        params = np.array([(1.1, .35, 0, 0, 0), *product((.08, .15, .25, .35, .50, .65),
                                                         (.20, .30, .42), (64, 1080), (0, 1, 2), (0,))])
    start = time.perf_counter()
    per_video, frames = {}, 0
    for video, length in sorted(base["frames_by_video"].items()):
        wanted = pilot_frames(length) if phase == "pilot" else np.arange(length)
        frames += len(wanted)
        rows, offsets = load_predictions(video, length, base["checkpoint_sha256"])
        full = observations(rows, offsets, config)
        tiles = read_tiles(video, wanted, phase, base)
        if family == "add":
            counts = evaluate(video, wanted, labels, rois[video], full, tiles, rules, params)
            expected = np.asarray(ref["by_video_counts"][video]).transpose(1, 0, 2)[:, :2]
        else:
            used = set(wanted)
            counts = np.zeros((2, 2, len(params), 3), dtype=np.int64)
            with labels.open(f"labels/roi/{video}.jsonl") as records:
                for frame, line in enumerate(records):
                    if frame not in used:
                        continue
                    row = json.loads(line)
                    truth, classes, _ = label_arrays(row)
                    roi = rois[video](frame)
                    for cid in range(2):
                        gt = truth[classes == cid]
                        whole, scores = baseline_boxes(frame, full[cid], roi, rules[cid], with_scores=True)
                        if family == "verify":
                            counts[:, cid] += verify_frame(frame, whole, scores, full[cid], tiles[cid], tile_params[cid],
                                                           params, roi, row["width"], row["height"], gt)
                            continue
                        rule = verify_params[cid]
                        boxes, tile_scores = tiles[cid][frame]
                        support = overlaps_xyxy(boxes[tile_scores >= rule[2]], whole).max(axis=0, initial=0.)
                        keep = keep_verified(rule, scores, whole[:, 3] - whole[:, 1],
                                             covered(whole, roi, row["width"], row["height"]), support)
                        whole = fused_boxes(whole[keep], frame, full[cid], tiles[cid], tile_params[cid])
                        coords, confidence, votes = bridge(frame, full[cid], roi)
                        close = overlaps_xyxy(coords, whole).max(axis=1, initial=0.)
                        match = match_indices(overlaps_xyxy(whole, gt), EVAL_IOUS)
                        pair_iou = overlaps_xyxy(coords, coords)
                        truth_iou = overlaps_xyxy(coords, gt)
                        for j, iou in enumerate(EVAL_IOUS):
                            hits = match[j][match[j] >= 0]
                            gt_taken = np.zeros(len(gt), dtype=bool)
                            gt_taken[hits] = True
                            counts[j, cid] += merge_counts(params, confidence, coords[:, 3] - coords[:, 1], votes,
                                                           close, len(hits), len(whole) - len(hits), gt_taken,
                                                           pair_iou, truth_iou, iou)
            previous = add if family == "verify" else verify
            expected = np.asarray(previous["by_video_counts"][video])
        if phase == "full" or family != "add":
            np.testing.assert_array_equal(counts[:, :, 0], expected)
        per_video[video] = counts
        print(f"{video}: {phase} {family} | {time.perf_counter() - start:.1f}s", flush=True)
    total = np.sum(list(per_video.values()), axis=0)
    chosen = list(map(int, utility(total[0], target=target).argmax(axis=1)))
    selected = total[:, np.arange(2), chosen]
    result = {"frames": frames, "checkpoint_sha256": base["checkpoint_sha256"], "labels_sha256": base["labels_sha256"],
              "settings": params[chosen].tolist(), "baseline_counts": total[:, :, 0].tolist(),
              "by_class": {CLASSES[cid]: {str(iou): metrics(selected[k, cid]) for k, iou in enumerate(EVAL_IOUS)}
                           for cid in range(2)},
              "by_video_counts": {v: d[:, np.arange(2), chosen].tolist() for v, d in per_video.items()}}
    if phase == "full":
        values = np.stack([unpack(ref["by_iou"][str(iou)]) for iou in EVAL_IOUS])
        values[:, :2] = selected
        result["by_iou"] = {str(iou): class_and_micro(values[k]) for k, iou in enumerate(EVAL_IOUS)}
        result["by_video"] = {}
        for v, counts in result["by_video_counts"].items():
            old = base["profiles"]["best_per_class"]["by_video"][v]
            result["by_video"][v] = {}
            for k, iou in enumerate(EVAL_IOUS):
                matrix = unpack(old[str(iou)])
                matrix[:2] = counts[k]
                matrix[4] = ref["by_video_counts"][v][2][k]
                result["by_video"][v][str(iou)] = class_and_micro(matrix)
    write_json(OUT / f"tiles_{phase}_{family}.json", result)
    print(phase, family, result.get("by_iou", {}).get("0.25", {}).get("f1"), result["by_class"], flush=True)


def summary(base):
    temporal = report("temporal")
    stages = {**base["profiles"], "temporal": temporal}
    for name in ("add", "verify", "gap"):
        path = OUT / f"tiles_full_{name}.json"
        if path.exists():
            stages[f"tiles_{name}"] = report(f"tiles_full_{name}")
    best = max(stages, key=lambda k: stages[k]["by_iou"]["0.25"]["f1"])
    m05 = json.loads((M05_OUT / "summary.json").read_text())
    assert m05["frames"] == base["frames"] and m05["labels_sha256"] == base["labels_sha256"]
    out = {"checkpoint_sha256": base["checkpoint_sha256"], "labels_sha256": base["labels_sha256"], "frames": base["frames"],
           "best": best, "coco": stages, "m05_finetuned": m05["new_max_micro"]["by_evaluation_iou"],
           "cached_whole_frame_confidence_floor": base["cached_confidence_floor"]}
    if "truck_focused" in temporal:
        focus = temporal["truck_focused"]
        results = {}
        for iou, counts in stages[best]["by_iou"].items():
            matrix = unpack(counts)
            matrix[4] = [focus["by_iou"][iou][key] for key in ("TP", "FP", "FN")]
            results[iou] = class_and_micro(matrix)
        out["coco_truck_focused"] = {"settings": focus["settings"], "by_iou": results}
    write_json(OUT / "summary.json", out)
    for name, stage in stages.items():
        print(name, {k: v["f1"] for k, v in stage["by_iou"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("temporal", "add", "verify", "gap", "summary"))
    parser.add_argument("--phase", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    baseline = report("baseline")
    if args.stage == "summary":
        summary(baseline)
        return
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as labels:
        _, rois = manifest_and_rois(archive)
        if args.stage == "temporal":
            temporal(baseline, archive, labels, rois)
        else:
            tile_comparison(args.phase, baseline, labels, rois, args.stage)


if __name__ == "__main__":
    main()

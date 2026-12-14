"""Recover short gaps with interpolation between matched neighboring detections."""

import argparse
from itertools import product
import json
import time
import zipfile

import numpy as np

from campusflow_m04_ablation import ARCHIVE, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_refinement_strict_check import local_rule
from campusflow_m05_score_tiles import (EVAL_IOU, baseline_boxes, fused_boxes, merge_counts,
                                       read_full_frame, read_tiles, utility)
from campusflow_m05_tile_verification import covered, keep_verified
from campusflow_m05_tiled_inference import OUT
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import metrics
from kaggle_baselines.runtime import write_json


def bridge(frame, full, region):
    coordinates, scores, supports = [], [], []
    for lag, lead in ((1, 1), (1, 2), (2, 1), (2, 2)):
        if frame < lag or frame + lead >= len(full):
            continue
        a, sa = full[frame - lag]
        b, sb = full[frame + lead]
        a, sa = a[sa >= .12], sa[sa >= .12]
        b, sb = b[sb >= .12], sb[sb >= .12]
        if not len(a) or not len(b):
            continue
        pair = overlaps_xyxy(a, b)
        right = pair.argmax(axis=1)
        left = pair.argmax(axis=0)
        similarity = pair[np.arange(len(a)), right]
        for i in np.flatnonzero((similarity >= .30) & (left[right] == np.arange(len(a)))):
            j = right[i]
            coords = (a[i] * lead + b[j] * lag) / (lead + lag)
            # A wider gap is admitted only with stronger endpoint evidence.
            score = min(sa[i], sb[j]) * similarity[i] * (2 / (lead + lag)) ** .5
            supports.append(int(similarity[i] >= .45) + int(similarity[i] >= .65))
            coordinates.append(coords)
            scores.append(score)
    coordinates = np.asarray(coordinates, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64)
    supports = np.asarray(supports, dtype=np.int8)
    keep = np.flatnonzero(saved.in_roi(coordinates, region))
    order = keep[np.argsort(-scores[keep], kind="stable")]
    return coordinates[order], scores[order], supports[order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", choices=("whole", "tiled", "verified"))
    args = parser.parse_args()
    patch = json.loads(LABELS.with_name("ket_qua_cham_lai.json").read_text())
    prior = json.loads((OUT.parent / "f1_refinement_025/summary.json").read_text())
    config = prior["max_micro_on_same_test"]["settings"]
    rules = [local_rule(config[name])[0] for name in ("pedestrian", "motorcycle")]
    params = np.array([(1.1, .35, 0, 0, 0), *product((.08, .12, .18, .25, .35, .50),
                                                       (.20, .30, .42), (64, 1080), (0, 1, 2), (0,))])
    use_tiles = args.base != "whole"
    verify = args.base == "verified"
    if use_tiles:
        tile_result = json.loads((OUT / "tiles_full.json").read_text())
        tile_rules = np.asarray(tile_result["parameters"])[tile_result["best"]]
    if verify:
        verified = json.loads((OUT / "tile_verification_full.json").read_text())
        rules_verified = np.asarray(verified["parameters"])[verified["best"]]
        if not any(verified["best"]):
            print("Tile verification selected its control for both classes.", flush=True)
            return
    start = time.perf_counter()
    per_video = {}
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as labels:
        manifest, rois = manifest_and_rois(archive)
        for video in sorted(manifest["videos_included"]):
            length = manifest["per_video"][video]["frames"]
            full = read_full_frame(video, length, patch)
            if use_tiles:
                tiles = read_tiles("full", video, np.arange(length), patch)
            counts = np.zeros((2, 2, len(params), 3), dtype=np.int64)
            with labels.open(f"labels/roi/{video}.jsonl") as lines:
                for frame, line in enumerate(lines):
                    row = json.loads(line)
                    assert row["frame_idx"] == frame and row["video_id"] == video
                    gt, classes, _ = label_arrays(row)
                    region = rois[video](frame)
                    for cid in range(2):
                        truth = gt[classes == cid]
                        base, scores_base = baseline_boxes(frame, full[cid], region, rules[cid], with_scores=True)
                        if verify:
                            rule = rules_verified[cid]
                            boxes, scores = tiles[cid][frame]
                            evidence = overlaps_xyxy(boxes[scores >= rule[2]], base).max(axis=0, initial=0.)
                            mask = keep_verified(rule, scores_base, base[:, 3] - base[:, 1],
                                                 covered(base, region, row["width"], row["height"]), evidence)
                            base = base[mask]
                        if use_tiles:
                            base = fused_boxes(base, frame, full[cid], tiles[cid], tile_rules[cid])
                        coords, scores, votes = bridge(frame, full[cid], region)
                        match = match_indices(overlaps_xyxy(base, truth), np.asarray(EVAL_IOU))
                        old_iou = overlaps_xyxy(coords, base).max(axis=1, initial=0.)
                        new_iou = overlaps_xyxy(coords, coords)
                        label_iou = overlaps_xyxy(coords, truth)
                        for i, iou in enumerate(EVAL_IOU):
                            assigned = match[i][match[i] >= 0]
                            used = np.zeros(len(truth), dtype=np.bool_)
                            used[assigned] = True
                            counts[i, cid] += merge_counts(params, scores, coords[:, 3] - coords[:, 1], votes, old_iou,
                                                           len(assigned), len(base) - len(assigned), used,
                                                           new_iou, label_iou, iou)
            if use_tiles:
                control = verified if verify else tile_result
                old = np.asarray(control["per_video"][video])
                expected = np.stack([old[:, cid, index] for cid, index in enumerate(control["best"])], axis=1)
                np.testing.assert_array_equal(counts[:, :, 0], expected)
            per_video[video] = counts
            print(f"{video}: {length} | {time.perf_counter() - start:.1f}s", flush=True)
    total = np.sum(list(per_video.values()), axis=0)
    expected = [[prior["max_micro_on_same_test"]["by_class"][name][k] for k in ("TP", "FP", "FN")]
                for name in ("pedestrian", "motorcycle")]
    if not use_tiles:
        np.testing.assert_array_equal(total[0, :, 0], expected)
    best = utility(total[0], target=.75 if use_tiles else .721).argmax(axis=1)
    result = {"frames": patch["frames"], "labels_sha256": patch["patched_labels_sha256"],
              "evaluation_ious": EVAL_IOU, "parameters": params.tolist(), "best": best.tolist(),
              "per_video": {name: values.tolist() for name, values in per_video.items()}}
    if verify:
        result["verification"] = rules_verified.tolist()
    write_json(OUT / f"gap_{args.base}.json", result)
    for cid, index in enumerate(best):
        print(cid, metrics(total[0, cid, 0]), metrics(total[0, cid, index]), params[index], flush=True)


if __name__ == "__main__":
    main()

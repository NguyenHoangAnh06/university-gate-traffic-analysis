"""Use tile detections to verify weak whole-frame predictions in the tile interior."""

import argparse
from itertools import product
import json
import time
import zipfile

import numpy as np

from campusflow_m04_ablation import ARCHIVE, manifest_and_rois
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_refinement_strict_check import local_rule
from campusflow_m05_score_tiles import (EVAL_IOU, baseline_boxes, neighbor_support,
                                       read_full_frame, read_tiles, select_additions, utility)
from campusflow_m05_tiled_inference import OUT, pilot_frames, regions
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import metrics
from kaggle_baselines.runtime import write_json


def covers(boxes, tile, width, height):
    x, y, x2, y2 = tile
    return ((boxes[:, 0] >= x + (16 if x else 0)) & (boxes[:, 1] >= y + (16 if y else 0))
            & (boxes[:, 2] <= x2 - (16 if x2 < width else 0))
            & (boxes[:, 3] <= y2 - (16 if y2 < height else 0)))


def covered(base, roi, width, height):
    inside = np.zeros(len(base), dtype=bool)
    for tile in regions(roi, width, height):
        inside |= covers(base, tile, width, height)
    return inside


def keep_verified(rule, base_scores, height, covered_by_tile, tile_evidence):
    protect, max_height, _, min_iou = rule
    return (base_scores >= protect) | (height > max_height) | ~covered_by_tile | (tile_evidence >= min_iou)


def verify_frame(frame, base, base_scores, full, tiles, tile_rule, verification, roi, width, height, gt):
    coords, scores = tiles[frame]
    size = coords[:, 3] - coords[:, 1]
    seen = covered(base, roi, width, height)
    overlap = overlaps_xyxy(coords, base)
    tile_iou = overlaps_xyxy(coords, coords)
    tile_votes = neighbor_support(frame, coords, tiles, full)
    gt_base = overlaps_xyxy(base, gt)
    gt_tiles = overlaps_xyxy(coords, gt)
    evidence = {c: overlap[scores >= c].max(axis=0, initial=0.) for c in np.unique(verification[:, 2])}
    height = base[:, 3] - base[:, 1]
    totals = np.zeros((2, len(verification), 3), dtype=np.int32)
    memo = {}
    for i, rule in enumerate(verification):
        keep = keep_verified(rule, base_scores, height, seen, evidence[rule[2]])
        signature = keep.tobytes()
        if signature not in memo:
            added = select_additions(tile_rule, scores, size, tile_votes,
                                     overlap[:, keep].max(axis=1, initial=0.), tile_iou)
            matches = match_indices(np.concatenate((gt_base[keep], gt_tiles[added])), np.asarray(EVAL_IOU))
            tp = (matches >= 0).sum(axis=1)
            memo[signature] = np.column_stack((tp, matches.shape[1] - tp, len(gt) - tp))
        totals[:, i] = memo[signature]
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "full"))
    args = parser.parse_args()
    patch = json.loads(LABELS.with_name("ket_qua_cham_lai.json").read_text())
    prior = json.loads((OUT.parent / "f1_refinement_025/summary.json").read_text())
    tiles_report = json.loads((OUT / f"tiles_{args.phase}.json").read_text())
    rules = [local_rule(prior["max_micro_on_same_test"]["settings"][name])[0] for name in ("pedestrian", "motorcycle")]
    tile_rules = np.asarray(tiles_report["parameters"])[tiles_report["best"]]
    params = np.array([(0., 1080., .08, 0.), *product((.05, .08, .12, .18, .28, .40),
                                                       (56, 96, 1080), (.08, .16), (.20, .35))])
    start = time.perf_counter()
    per_video = {}
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as labels:
        manifest, rois = manifest_and_rois(archive)
        for video in sorted(manifest["videos_included"]):
            length = manifest["per_video"][video]["frames"]
            wanted = pilot_frames(length) if args.phase == "pilot" else np.arange(length)
            selected = set(wanted)
            full = read_full_frame(video, length, patch)
            tiles = read_tiles(args.phase, video, wanted, patch)
            totals = np.zeros((2, 2, len(params), 3), dtype=np.int64)
            with labels.open(f"labels/roi/{video}.jsonl") as lines:
                for frame, line in enumerate(lines):
                    if frame not in selected:
                        continue
                    row = json.loads(line)
                    assert row["frame_idx"] == frame
                    gt, classes, _ = label_arrays(row)
                    roi = rois[video](frame)
                    for cid in range(2):
                        base, scores = baseline_boxes(frame, full[cid], roi, rules[cid], with_scores=True)
                        totals[:, cid] += verify_frame(frame, base, scores, full[cid], tiles[cid], tile_rules[cid],
                                                       params, roi, row["width"], row["height"], gt[classes == cid])
            reference = np.asarray(tiles_report["per_video"][video])
            expected = np.stack([reference[:, cid, index] for cid, index in enumerate(tiles_report["best"])], axis=1)
            np.testing.assert_array_equal(totals[:, :, 0], expected)
            per_video[video] = totals
            print(f"{video}: {len(wanted)} | {time.perf_counter() - start:.1f}s", flush=True)
    combined = np.sum(list(per_video.values()), axis=0)
    best = utility(combined[0], target=.75).argmax(axis=1)
    write_json(OUT / f"tile_verification_{args.phase}.json", {
        "frames": tiles_report["frames"], "labels_sha256": patch["patched_labels_sha256"], "evaluation_ious": EVAL_IOU,
        "tile_fusion_indices": tiles_report["best"], "best": best.tolist(), "parameters": params.tolist(),
        "columns": ["protect_whole_frame_score", "max_height_px", "min_tile_score", "min_tile_iou"],
        "per_video": {v: table.tolist() for v, table in per_video.items()},
    })
    for cid, k in enumerate(best):
        print(cid, metrics(combined[0, cid, 0]), metrics(combined[0, cid, k]), params[k], flush=True)


if __name__ == "__main__":
    main()

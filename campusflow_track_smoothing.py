"""Refine positions of existing detections using their neighboring track boxes."""

import argparse
from itertools import product
import json
from pathlib import Path
import time
import zipfile

import numpy as np

from campusflow_coco_refined_baseline import EVAL_IOUS
from campusflow_hybrid_fusion import all_counts, blend_boxes, blend_grid, choose, score_arrays
from campusflow_hybrid_verify import labeled_boxes, load_frame_boxes, save_frame_boxes
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois
from campusflow_m04_ablation_score import label_arrays
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import class_and_micro
from campusflow_track_refine import OUT, score_saved, tracks
from kaggle_baselines.runtime import write_json


OPTIONS = np.asarray([(1.1, 0., 1080.), *product((.35, .50, .65, .80), (.20, .40, .60, .80), (48., 80., 1080.))])
MODES = ("nearest_neighbors", "wider_neighbors")


def aligned_iou(a, b):
    awh = np.maximum(a[:, 2:] - a[:, :2], 0.)
    bwh = np.maximum(b[:, 2:] - b[:, :2], 0.)
    overlap = np.prod(np.maximum(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0.), axis=1)
    return overlap / np.maximum(awh.prod(axis=1) + bwh.prod(axis=1) - overlap, 1e-8)


def aligned_targets(video):
    _, index, timelines = tracks(video)
    estimates = [[coords.copy() for coords in video] for _ in MODES]
    strengths = [[np.zeros(len(coords)) for coords in video] for _ in MODES]
    for track, history in enumerate(timelines):
        if len(history) < 3:
            continue
        frames = np.asarray([frame for frame, _, _ in history])
        boxes = np.asarray([box for _, box, _ in history])
        for mode in range(2):
            offset = 1 if mode == 0 else 2
            if len(history) <= 2 * offset:
                continue
            dt = frames[2 * offset:] - frames[:-2 * offset]
            fraction = (frames[offset:-offset] - frames[:-2 * offset]) / dt
            proposal = (1 - fraction[:, None]) * boxes[:-2 * offset] + fraction[:, None] * boxes[2 * offset:]
            current = boxes[offset:-offset]
            iou = aligned_iou(current, proposal)
            good = (dt <= (6 if mode == 0 else 10)) & (iou >= .20)
            for frame, value, strength in zip(frames[offset:-offset][good], proposal[good], iou[good], strict=True):
                slot = index[frame][track]
                estimates[mode][frame][slot] = value
                strengths[mode][frame][slot] = strength
    return estimates, strengths


def trial(manifest, rois, labels, base, report, directory, apply, transferred):
    if apply:
        result = json.loads(((transferred or directory) / "grid.json").read_text())
        (directory / "predictions").mkdir(exist_ok=True)
    by_video, constant = {}, {}
    start = time.perf_counter()
    for v in sorted(manifest["videos_included"]):
        length = manifest["per_video"][v]["frames"]
        frames = np.arange(length)
        rows, offsets, signature = load_frame_boxes(base / "predictions" / f"{v}.npz", frames)
        originals = [rows[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
        coordinates = [[p[p[:, 4] == cid, :4] for p in originals] for cid in range(2)]
        prediction = [aligned_targets(coords) for coords in coordinates]
        if apply:
            output = []
        else:
            counts = np.zeros((2, 2, len(MODES), len(OPTIONS), 3), dtype=np.int64)
        with labels.open(f"labels/roi/{v}.jsonl") as lines:
            for i, line in enumerate(lines):
                gt, classes, _ = label_arrays(json.loads(line))
                roi = rois[v](i)
                full = originals[i]
                parts = [full[full[:, 4] >= 2]]
                for cid in range(2):
                    base_frame = coordinates[cid][i]
                    dummy = np.column_stack((base_frame, np.zeros((len(base_frame), 2))))
                    adjusted, evidence = prediction[cid]
                    if apply:
                        mode, rule = result["choice"][cid]
                        coords = blend_boxes(dummy, adjusted[mode][i], evidence[mode][i], roi, OPTIONS[rule])
                        parts.append(labeled_boxes(coords, cid))
                    else:
                        for mode in range(len(MODES)):
                            counts[:, cid, mode] += blend_grid(dummy, adjusted[mode][i], evidence[mode][i], roi,
                                                               OPTIONS, gt[classes == cid])
                if apply:
                    output.append(np.concatenate(parts))
        if apply:
            path = directory / "predictions" / f"{v}.npz"
            save_frame_boxes(path, frames, output, json.dumps({"parent": json.loads(signature),
                                                               "track_smoothing": result["settings"]}))
            counts = score_saved(path, frames, v, labels)
        else:
            control = np.stack([all_counts(report["by_video"][v][str(iou)]) for iou in EVAL_IOUS])
            for mode in range(len(MODES)):
                np.testing.assert_array_equal(counts[:, :, mode, 0], control[:, :2])
            constant[v] = control[:, 2:]
        by_video[v] = counts
        print(f"{v}: smoothing {'verified' if apply else 'grid'} | {time.perf_counter()-start:.1f}s", flush=True)
    totals = np.sum(list(by_video.values()), axis=0)
    if apply:
        actual = {str(iou): class_and_micro(totals[i]) for i, iou in enumerate(EVAL_IOUS)}
        if transferred:
            result["baseline"] = report["by_iou"]
            result["by_iou"] = actual
            result["rules_copied_from"] = transferred.name
        else:
            for i, iou in enumerate(EVAL_IOUS):
                np.testing.assert_array_equal(totals[i], all_counts(result["by_iou"][str(iou)]))
        result["videos"] = len(by_video)
        result["by_video"] = {v: {str(iou): class_and_micro(x[i]) for i, iou in enumerate(EVAL_IOUS)} for v, x in by_video.items()}
        write_json(directory / "summary.json", result)
    else:
        immovable = np.sum(list(constant.values()), axis=0)
        best = choose(totals[0], immovable[0].sum(axis=0), report["by_iou"]["0.25"]["f1"])
        best_counts = np.concatenate((score_arrays(totals, best), immovable), axis=1)
        result = {"frames": report["frames"], "choice": best, "baseline": report["by_iou"],
                  "settings": {CLASSES[cid]: {"mode": MODES[mode], "parameters": OPTIONS[k].tolist()}
                               for cid, (mode, k) in enumerate(best)},
                  "by_iou": {str(iou): class_and_micro(best_counts[i]) for i, iou in enumerate(EVAL_IOUS)}}
        write_json(directory / "grid.json", result)
    print("track smoothing", {k: v["f1"] for k, v in result["by_iou"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("grid", "verify"))
    parser.add_argument("base", help="Name of a verified prediction directory inside the experiment")
    parser.add_argument("--transfer", help="Reuse the selected rules from an earlier smoothing grid")
    args = parser.parse_args()
    if any(name in (".", "..") or name != Path(name).name for name in (args.base, args.transfer) if name is not None):
        parser.error("Pass a directory name, without a path")
    if args.transfer and args.stage != "verify":
        parser.error("Transferred rules must be verified directly")
    base = OUT / args.base
    report = json.loads((base / "summary.json").read_text())
    directory = OUT / f"smooth_{args.base}"
    directory.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(ARCHIVE) as images, zipfile.ZipFile(LABELS) as labels:
        manifest, rois = manifest_and_rois(images)
        trial(manifest, rois, labels, base, report, directory, args.stage == "verify",
              OUT / args.transfer if args.transfer else None)


if __name__ == "__main__":
    main()

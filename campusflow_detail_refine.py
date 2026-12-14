"""Measure smaller upper-ROI crops, with optional interpolation across sparse runs."""

import argparse
from itertools import product
import json
import time
import zipfile

import numpy as np

from campusflow_coco_refined_baseline import EVAL_IOUS
from campusflow_hybrid_fusion import OUT as FUSION, all_counts, choose, per_frame_counts, score_arrays
from campusflow_hybrid_verify import labeled_boxes, load_frame_boxes, save_frame_boxes, source_configs
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_frame_predictions import CHUNK
from campusflow_m05_score_tiles import merge_counts, per_class, select_additions
from campusflow_m05_tiled_inference import DETAIL_OUT as OUT, pilot_frames
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import class_and_micro
from campusflow_track_refine import score_saved
from kaggle_baselines.runtime import write_json


EMPTY = (np.empty((0, 4)), np.empty(0))


def source_tiles(model, profile, video, frames, checkpoint, labels_sha256):
    rows = ({}, {})
    directory = OUT / model / "tiles"
    for lo in range(0, len(frames), CHUNK):
        sample = frames[lo:lo + CHUNK]
        box, offsets, signature = load_frame_boxes(directory / f"{profile}_{video}_{lo:06d}.npz", sample)
        signature = json.loads(signature)
        assert signature["checkpoint"] == checkpoint and signature["labels"] == labels_sha256
        assert signature["layout"] == "upper-roi-detail-v1"
        for i, (a, b) in zip(sample, zip(offsets[:-1], offsets[1:], strict=True), strict=True):
            for cid in range(2):
                rows[cid][int(i)] = per_class(box[a:b], cid)
    return rows


def interpolate_tiles(source, sample, stride):
    if stride == 1:
        return source
    output = {i: source[i] for i in sample if i % stride == 0}
    for i in sample:
        if i in output:
            continue
        before, after = i - i % stride, i - i % stride + stride
        if before not in output or after not in output:
            continue
        a, sa = output[before]
        b, sb = output[after]
        a, sa = a[sa >= .12], sa[sa >= .12]
        b, sb = b[sb >= .12], sb[sb >= .12]
        if not len(a) or not len(b):
            continue
        pair = overlaps_xyxy(a, b)
        right, left = pair.argmax(axis=1), pair.argmax(axis=0)
        ids = np.arange(len(a))
        keep = (left[right] == ids) & (pair[ids, right] >= .35)
        later = right[keep]
        weight = (i - before) / stride
        boxes = (1 - weight) * a[keep] + weight * b[later]
        confidences = np.minimum(sa[keep], sb[later]) * .90
        order = np.argsort(-confidences, kind="stable")
        output[i] = boxes[order], confidences[order]
    return output


def proposals(frame, detail, current, roi):
    boxes, scores = detail.get(frame, EMPTY)
    keep = saved.in_roi(boxes, roi)
    boxes, scores = boxes[keep], scores[keep]
    votes = np.zeros(len(boxes), dtype=np.int8)
    for near in (frame - 2, frame - 1, frame + 1, frame + 2):
        if 0 <= near < len(current):
            zoom, score = detail.get(near, EMPTY)
            leads = (overlaps_xyxy(boxes, zoom[score >= .12]) >= .33).any(axis=1)
            whole = (overlaps_xyxy(boxes, current[near]) >= .33).any(axis=1)
            votes += leads | whole
    close = overlaps_xyxy(boxes, current[frame]).max(axis=1, initial=0.)
    mutual = overlaps_xyxy(boxes, boxes)
    return boxes, scores, votes, close, mutual


def grid():
    return np.asarray([(1.1, .35, 0, 0, 0), *[(c, n, h, s, p) for c, n, h, s, p in
                                             product((.10, .16, .24, .35, .50, .65), (.16, .25, .35, .45),
                                                     (32., 48., 64., 85., 1080.), (0, 1, 2, 3), (0., .65))
                                             if s > 0 or p == 0]])


def measure(before, gt, candidate, params):
    boxes, conf, votes, close, mutual = candidate
    matched = match_indices(overlaps_xyxy(before, gt), EVAL_IOUS)
    label_iou = overlaps_xyxy(boxes, gt)
    result = np.empty((2, len(params), 3), dtype=np.int64)
    for k, iou in enumerate(EVAL_IOUS):
        hits = matched[k][matched[k] >= 0]
        used = np.zeros(len(gt), dtype=np.bool_)
        used[hits] = True
        result[k] = merge_counts(params, conf, boxes[:, 3] - boxes[:, 1], votes, close, len(hits),
                                 len(before) - len(hits), used, mutual, label_iou, iou)
    return result


def add(before, candidate, rule):
    boxes, conf, votes, close, mutual = candidate
    accepted = select_additions(rule, conf, boxes[:, 3] - boxes[:, 1], votes, close, mutual)
    return np.concatenate((before, boxes[accepted]))


def family_specs(phase, stride):
    if phase == "pilot":
        return [("pilot", s) for s in (1, 2, 3)]
    return [("full" if stride == 1 else f"full_stride{stride}", stride)]


def detail_data(args, specs, video, frames, length, checkpoint, patch):
    data = []
    for source_name, stride in specs:
        sample = frames if args.phase == "pilot" else np.arange(0, length, stride)
        recorded = source_tiles(args.model, source_name, video, sample, checkpoint, patch["original_labels_sha256"])
        data.append([interpolate_tiles(record, frames, stride) for record in recorded])
    return data


def score(args, work, root, base, manifest, rois, annotations):
    params, specs = grid(), family_specs(args.phase, args.stride)
    coco_summary, m05, patch, _ = source_configs()
    checkpoint = (coco_summary if args.model == "coco" else m05)["checkpoint_sha256"]
    per_video, constants, sizes = {}, {}, {}
    frames_total = 0
    start = time.perf_counter()
    for video in sorted(manifest["videos_included"]):
        length = manifest["per_video"][video]["frames"]
        all_frames = np.arange(length)
        wanted = pilot_frames(length) if args.phase == "pilot" else all_frames
        old = np.stack([all_counts(base["by_video"][video][str(iou)]) for iou in EVAL_IOUS])
        scores = np.zeros((2, 2, len(specs), len(params), 3), dtype=np.int64)
        if args.video and video not in args.video:
            scores[...] = old[:, :2, None, None, :]
            per_video[video], constants[video] = scores, old[:, 2:]
            continue
        frames_total += len(wanted)
        data, offsets, _ = load_frame_boxes(root / "predictions" / f"{video}.npz", all_frames)
        predictions = [data[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
        current = [[p[p[:, 4] == cid, :4] for p in predictions] for cid in range(2)]
        details = detail_data(args, specs, video, wanted, length, checkpoint, patch)
        untouched = np.zeros((2, 3, 3), dtype=np.int64)
        valid = set(wanted)
        sizes[video] = len(wanted)
        with annotations.open(f"labels/roi/{video}.jsonl") as lines:
            for frame, line in enumerate(lines):
                if frame not in valid:
                    continue
                truth, ids, _ = label_arrays(json.loads(line))
                for cid in range(2):
                    for k, cached in enumerate(details):
                        candidate = proposals(frame, cached[cid], current[cid], rois[video](frame))
                        scores[:, cid, k] += measure(current[cid][frame], truth[ids == cid], candidate, params)
                if args.phase == "pilot":
                    preds = predictions[frame]
                    for cid in range(2, 5):
                        untouched[:, cid - 2] += per_frame_counts(preds[preds[:, 4] == cid, :4], truth[ids == cid])
        if args.phase == "full":
            np.testing.assert_array_equal(scores[:, :, 0, 0], old[:, :2])
            untouched = old[:, 2:]
        per_video[video], constants[video] = scores, untouched
        print(f"{video}: {args.phase} detail grid | {time.perf_counter() - start:.1f}s", flush=True)
    totals = np.sum(list(per_video.values()), axis=0)
    fixed = np.sum(list(constants.values()), axis=0)
    baseline = np.concatenate((totals[:, :, 0, 0], fixed), axis=1)
    choice = choose(totals[0], fixed[0].sum(axis=0), class_and_micro(baseline[0])["f1"])
    selected = np.concatenate((score_arrays(totals, choice), fixed), axis=1)
    compare = {}
    for mode, (_, stride) in enumerate(specs):
        restricted = choose(totals[0, :, mode:mode + 1], fixed[0].sum(axis=0), class_and_micro(baseline[0])["f1"])
        both = np.concatenate((score_arrays(totals[:, :, mode:mode + 1], restricted), fixed), axis=1)
        compare[str(stride)] = {"by_iou": {str(iou): class_and_micro(both[k]) for k, iou in enumerate(EVAL_IOUS)},
                                "rules": [params[index].tolist() for _, index in restricted]}
    held_reports, held_choices = {}, {}
    for mode, (_, stride) in enumerate(specs):
        held = []
        held_choices[str(stride)] = {}
        for site in sorted({v.split("_")[0] for v in per_video}):
            train = [v for v in per_video if not v.startswith(site + "_")]
            test = [v for v in per_video if v not in train]
            train_scores = np.sum([per_video[v][0, :, mode:mode + 1] for v in train], axis=0)
            train_fixed = np.sum([constants[v][0] for v in train], axis=(0, 1))
            rules = choose(train_scores, train_fixed, class_and_micro(baseline[0])["f1"])
            held_choices[str(stride)][site] = [params[index].tolist() for _, index in rules]
            evidence = np.sum([per_video[v][:, :, mode:mode + 1] for v in test], axis=0)
            held.append(np.concatenate((score_arrays(evidence, rules), np.sum([constants[v] for v in test], axis=0)), axis=1))
        combined = np.sum(held, axis=0)
        held_reports[str(stride)] = {str(iou): class_and_micro(combined[k]) for k, iou in enumerate(EVAL_IOUS)}
    output = {"frames": frames_total if args.phase == "pilot" else base["frames"], "applied_frames": frames_total,
              "phase": args.phase, "model": args.model, "source_baseline": str(root), "videos_with_detail": sizes,
              "baseline": {str(iou): class_and_micro(baseline[k]) for k, iou in enumerate(EVAL_IOUS)},
              "by_iou": {str(iou): class_and_micro(selected[k]) for k, iou in enumerate(EVAL_IOUS)},
              "choice": [{"stride": specs[m][1], "rule": params[index].tolist()} for m, index in choice],
              "by_stride": compare, "held_campus": held_reports, "held_campus_rules": held_choices}
    write_json(work / "grid.json", output)
    print(args.phase, output["choice"], [class_and_micro(r)["f1"] for r in selected], flush=True)


def verify(args, work, root, base, manifest, rois, annotations):
    decision = json.loads((work / "grid.json").read_text())
    assert decision["phase"] == "full" and args.phase == "full"
    specs = family_specs(args.phase, args.stride)
    coco_summary, m05, patch, _ = source_configs()
    checkpoint = (coco_summary if args.model == "coco" else m05)["checkpoint_sha256"]
    root_out = work / ("predictions_held" if args.held else "predictions")
    root_out.mkdir(exist_ok=True)
    results = {}
    start = time.perf_counter()
    for video in sorted(manifest["videos_included"]):
        length = manifest["per_video"][video]["frames"]
        frames = np.arange(length)
        before = root / "predictions" / f"{video}.npz"
        if video in decision["videos_with_detail"]:
            data, offsets, info = load_frame_boxes(before, frames)
            before_frames = [data[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
            current = [[p[p[:, 4] == cid, :4] for p in before_frames] for cid in range(2)]
            details = detail_data(args, specs, video, frames, length, checkpoint, patch)[0]
            predictions = []
            if args.held:
                rules = np.asarray(decision["held_campus_rules"][str(args.stride)][video.split("_")[0]])
            else:
                rules = np.asarray([c["rule"] for c in decision["choice"]])
            for i, frame in enumerate(before_frames):
                parts = [frame[frame[:, 4] >= 2]]
                for cid in range(2):
                    proposal = proposals(i, details[cid], current[cid], rois[video](i))
                    preds = add(current[cid][i], proposal, rules[cid])
                    parts.append(labeled_boxes(preds, cid))
                predictions.append(np.concatenate(parts))
            saved_path = root_out / f"{video}.npz"
            signature = json.dumps({"baseline": json.loads(info), "detail_checkpoint": checkpoint,
                                    "rules": rules.tolist(), "stride": args.stride}, sort_keys=True)
            save_frame_boxes(saved_path, frames, predictions, signature)
        else:
            saved_path = before
        results[video] = score_saved(saved_path, frames, video, annotations)
        print(f"{video}: detail pipeline rescored | {time.perf_counter() - start:.1f}s", flush=True)
    total = np.sum(list(results.values()), axis=0)
    expected = decision["held_campus"][str(args.stride)] if args.held else decision["by_iou"]
    for k, iou in enumerate(EVAL_IOUS):
        np.testing.assert_array_equal(total[k], all_counts(expected[str(iou)]))
    result = {**decision, "videos": len(results), "by_iou": {str(iou): class_and_micro(total[k]) for k, iou in enumerate(EVAL_IOUS)},
              "selection_excludes_held_campus": args.held,
              "by_video": {v: {str(iou): class_and_micro(counts[k]) for k, iou in enumerate(EVAL_IOUS)}
                           for v, counts in results.items()}}
    write_json(work / ("summary_held.json" if args.held else "summary.json"), result)
    print("verified", [class_and_micro(row)["f1"] for row in total], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("grid", "verify"))
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--model", choices=("coco", "m05"), default="coco")
    parser.add_argument("--base", choices=("fusion", "dedup", "recover", "recover_gap6", "recover_single", "calibration_recover",
                                           "calibration_recover_single", "candidate_calibration_recover", "candidate_calibration_recover_single",
                                           "smooth_calibration_recover_single", "smooth_candidate_calibration_recover_single"),
                        default="recover")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--video", action="append")
    parser.add_argument("--held", action="store_true", help="Rescore crop rules selected using the other campuses")
    args = parser.parse_args()
    if args.stride < 1 or (args.phase == "pilot" and (args.stride != 1 or args.video)):
        parser.error("Pilot requires all videos and stride 1; full mode accepts a positive stride and video filter")
    root = FUSION if args.base == "fusion" else OUT / args.base
    base = json.loads((root / "summary.json").read_text())
    suffix = "_".join(sorted(args.video)) if args.video else "all"
    work = OUT / f"detail_{args.model}_{args.base}_{args.phase}_{args.stride}_{suffix}"
    work.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(ARCHIVE) as images, zipfile.ZipFile(LABELS) as annotations:
        manifest, rois = manifest_and_rois(images)
        if args.video and not set(args.video) <= set(manifest["videos_included"]):
            parser.error("Unknown video ID")
        command = score if args.stage == "grid" else verify
        command(args, work, root, base, manifest, rois, annotations)


if __name__ == "__main__":
    main()

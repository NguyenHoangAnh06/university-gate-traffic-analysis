"""Sweep Faster R-CNN COCO operating thresholds on CampusFlow V268."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import zipfile

from numba import njit
import numpy as np
import torch
from torchvision.models.detection.transform import resize_boxes
from torchvision.ops import boxes as box_ops

import campusflow_coco_baselines as base
from campusflow_m04_ablation_score import label_arrays, match_classes, match_indices, overlaps_xyxy


OUT = base.OUT / "M05_threshold_sweep"
CONF = np.asarray([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                   0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
IOU = np.asarray([0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75])
NMS = np.asarray([0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90])
BASE = (NMS.tolist().index(0.70), IOU.tolist().index(0.50), CONF.tolist().index(0.25))


def replay_nms(model, mapping):
    """Capture only final RoI NMS while keeping the stock RPN and RoI decode."""
    original = model.roi_heads.postprocess_detections
    native_nms = box_ops.batched_nms
    frames = []
    mapping_tensor = torch.full((91,), -1, device="cuda", dtype=torch.int64)
    for label, index in mapping.items():
        mapping_tensor[label] = index

    def predict(images):
        frames.clear()
        sizes = [tuple(image.shape[-2:]) for image in images]

        def postprocess(logits, regression, proposals, image_shapes):
            def capture(boxes, scores, labels, threshold):
                assert threshold == base.NMS_IOU
                index_lists = [native_nms(boxes, scores, labels, value)[:base.MAX_DETECTIONS] for value in NMS]
                lengths = [len(indices) for indices in index_lists]
                selected = torch.cat(index_lists)
                kept = (mapping_tensor[labels[selected]] >= 0) & (scores[selected] >= CONF[0])
                original_boxes = resize_boxes(boxes[selected], image_shapes[len(frames)], sizes[len(frames)])
                rows = torch.cat((original_boxes, scores[selected, None],
                                  mapping_tensor[labels[selected], None].to(boxes),
                                  kept[:, None].to(boxes)), dim=1).cpu().numpy()
                start = 0
                outputs = []
                for length in lengths:
                    group = rows[start:start + length]
                    outputs.append(group[group[:, 6] > 0, :6])
                    start += length
                frames.append(outputs)
                return index_lists[BASE[0]]

            box_ops.batched_nms = capture
            try:
                return original(logits, regression, proposals, image_shapes)
            finally:
                box_ops.batched_nms = native_nms

        model.roi_heads.postprocess_detections = postprocess
        try:
            stock = model(images)
        finally:
            model.roi_heads.postprocess_detections = original
        assert len(frames) == len(images)
        return frames, stock

    return predict


@njit(cache=True)
def all_counts(scores, overlap, gt_count):
    matches = match_indices(overlap, IOU)
    counts = np.zeros((len(IOU), len(CONF), 3), dtype=np.int64)
    for i in range(len(IOU)):
        for j in range(len(CONF)):
            tp = fp = 0
            for row in range(len(scores)):
                if scores[row] < np.float32(CONF[j]):
                    break
                if matches[i, row] >= 0:
                    tp += 1
                else:
                    fp += 1
            counts[i, j, 0] = tp
            counts[i, j, 1] = fp
            counts[i, j, 2] = gt_count - tp
    return counts


def evaluate_sweep(proposals, label, polygons):
    truth, gt_labels, _ = label_arrays(label)
    total = np.zeros((len(NMS), len(IOU), len(CONF), len(base.CLASSES), 3), dtype=np.int64)
    filtered = []
    for k, row in enumerate(proposals):
        row = row[base.saved.in_roi(row[:, :4], polygons)]
        row = row[np.argsort(-row[:, 4], kind="stable")]
        for j in range(len(base.CLASSES)):
            pred = row[row[:, 5] == j]
            gt = truth[gt_labels == j]
            total[k, :, :, j] = all_counts(pred[:, 4], overlaps_xyxy(pred[:, :4], gt), len(gt))
        filtered.append(row)
    return total, filtered


def diagnostics(directory, config, video):
    from campusflow_m04_ablation_score import ERRORS, fp_records

    nms, _, conf = config
    with np.load(directory / f"{video}.npz", allow_pickle=False) as cache:
        rows, offsets = cache["predictions"], cache["offsets"]
    errors = np.zeros((len(base.CLASSES), len(ERRORS)), dtype=np.int64)
    motorcycle = np.zeros((3, 2), dtype=np.int64)
    with zipfile.ZipFile(base.ARCHIVE) as archive:
        labels = base.saved.json_lines(archive, f"labels/roi/{video}.jsonl")
        for i, label in enumerate(labels):
            start, end = offsets[i, nms:nms + 2]
            pred = rows[start:end]
            pred = pred[pred[:, 4] >= np.float32(CONF[conf])]
            truth, gt_labels, indexed = label_arrays(label)
            pred_labels = pred[:, 5].astype(np.int64)
            overlap = overlaps_xyxy(pred[:, :4], truth)
            matches = match_classes(overlap, pred_labels, gt_labels, np.asarray([0.50]))[0]
            if video == "huce_001":
                # Rows already passed the selected confidence. The helper's own
                # 0.25 cutoff is bypassed with uniform scores in sorted order.
                classified, _ = fp_records(video, i, (pred[:, :4], np.ones(len(pred)), pred_labels,
                                                        np.arange(len(pred))),
                                          overlap, matches, gt_labels, indexed)
                errors += classified
            else:
                matched = np.zeros(len(truth), dtype=bool)
                matched[matches[matches >= 0]] = True
                heights = np.digitize(truth[:, 3] - truth[:, 1], [32, 64])
                for group in range(3):
                    labels_in_group = (gt_labels == 1) & (heights == group)
                    motorcycle[group] += ((matched & labels_in_group).sum(), labels_in_group.sum())
    if video == "huce_001":
        return dict(by_class={name: dict(zip(ERRORS, map(int, row)))
                              for name, row in zip(base.CLASSES, errors, strict=True)},
                    totals=dict(zip(ERRORS, map(int, errors.sum(axis=0)))))
    return dict(motorcycle_by_height=[dict(tp=int(tp), gt=int(gt), fn=int(gt - tp))
                                      for tp, gt in motorcycle])


def configuration(choices, global_counts, videos):
    nms, iou, conf = choices
    return dict(nms=float(NMS[nms]), evaluation_iou=float(IOU[iou]), confidence=float(CONF[conf]),
                **base.summarize(global_counts[choices]),
                per_video={name: base.summarize(values[choices]) for name, values in videos.items()})


def write_results(directory, videos):
    totals = np.sum(list(videos.values()), axis=0)
    overall = totals.sum(axis=3)
    tp, fp, fn = np.moveaxis(overall, -1, 0)
    f1 = 2 * tp / (2 * tp + fp + fn)
    rank = sorted(np.ndindex(f1.shape), key=lambda key: (f1[key], IOU[key[1]], -NMS[key[0]], CONF[key[2]]),
                  reverse=True)
    fixed = next(key for key in rank if key[1] == BASE[1])
    csv_path = directory / "threshold_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("rank", "confidence", "evaluation_iou", "nms", "TP", "FP", "FN",
                         "precision", "recall", "micro_f1"))
        for number, key in enumerate(rank, 1):
            n, i, c = key
            metrics = base.metrics(overall[key])
            writer.writerow((number, CONF[c], IOU[i], NMS[n], *metrics.values()))
    result = {
        "protocol": dict(confidence=CONF.tolist(), evaluation_iou=IOU.tolist(), roi_nms=NMS.tolist(),
                         rpn_nms=0.70, pre_nms_score_floor=base.AP_SCORE_FLOOR, max_detections=base.MAX_DETECTIONS),
        "baseline": configuration(BASE, totals, videos),
        "best_any_evaluation_iou": configuration(rank[0], totals, videos),
        "best_at_evaluation_iou_050": configuration(fixed, totals, videos),
        "top_at_evaluation_iou_050": [configuration(key, totals, {}) for key in rank if key[1] == BASE[1]][:15],
        "best_by_evaluation_iou": [configuration(next(key for key in rank if key[1] == i), totals, {})
                                   for i in range(len(IOU))],
    }
    base.save_json(directory / "sweep_summary.json", result)
    for key, config in (("baseline", BASE), ("best_at_evaluation_iou_050", fixed)):
        result[key]["diagnostics"] = {video: diagnostics(directory, config, video)
                                      for video in ("huce_001", "neu_001")}
        verify_diagnostics(result[key])
    base.save_json(directory / "sweep_summary.json", result)


def verify_diagnostics(result):
    huce = result["diagnostics"]["huce_001"]["by_class"]
    neu = result["diagnostics"]["neu_001"]["motorcycle_by_height"]
    for name in base.CLASSES:
        assert sum(huce[name].values()) == result["per_video"]["huce_001"]["by_class"][name]["FP"]
    for key in ("TP", "FN"):
        assert sum(row[key.lower()] for row in neu) == result["per_video"]["neu_001"]["by_class"]["motorcycle"][key]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    model, mapping, source = base.load_model("M05")
    predict = replay_nms(model, mapping)
    reference = json.loads((base.OUT / "M05/M05_metrics.json").read_text(encoding="utf-8"))
    assert source["sha256"] == reference["protocol"]["sha256"]
    directory = OUT / "probe" if args.probe else OUT
    directory.mkdir(parents=True, exist_ok=True)
    protocol = json.dumps([source["sha256"], CONF.tolist(), IOU.tolist(), NMS.tolist()])
    completed = {}
    with zipfile.ZipFile(base.ARCHIVE) as archive, ThreadPoolExecutor(max_workers=2) as pool:
        manifest, rois = base.manifest_and_rois(archive)
        all_paths = archive.namelist()
        for video in sorted(manifest["videos_included"]):
            paths = sorted(name for name in all_paths
                           if name.startswith(f"final_v268/frames/{video}/") and name.endswith(".jpg"))
            target = directory / f"{video}.npz"
            if target.exists() and not args.probe:
                with np.load(target, allow_pickle=False) as cache:
                    assert cache["protocol"].item() == protocol and cache["frames"].item() == len(paths)
                    completed[video] = cache["counts"]
                print(f"{video}: resumed", flush=True)
                continue
            if args.probe:
                paths = paths[:args.probe]
            labels = base.saved.json_lines(archive, f"labels/roi/{video}.jsonl")
            counts = np.zeros((len(NMS), len(IOU), len(CONF), len(base.CLASSES), 3), dtype=np.int64)
            predictions, offsets = [], []
            cursor = 0
            pending = [pool.submit(base.image_array, archive, path) for path in paths[:2]]
            for start in range(0, len(paths), 2):
                images = [item.result().cuda().float().div_(255) for item in pending]
                end = start + len(images)
                pending = [pool.submit(base.image_array, archive, path) for path in paths[end:end + 2]]
                batches, stock = predict(images)
                for index, proposals, output in zip(range(start, end), batches, stock, strict=True):
                    label = next(labels)
                    assert label["frame_idx"] == index == int(Path(paths[index]).stem)
                    values, rows = evaluate_sweep(proposals, label, rois[video](index))
                    counts += values
                    positions = [cursor]
                    for row in rows:
                        predictions.append(row)
                        cursor += len(row)
                        positions.append(cursor)
                    offsets.append(positions)
                    if args.probe:
                        stock_counts, _ = base.evaluate_frame(output, label, rois[video](index), mapping)
                        np.testing.assert_array_equal(stock_counts, values[BASE])
                if end % 400 == 0:
                    print(f"{video}: {end}/{len(paths)}", flush=True)
            if not args.probe:
                ref = reference["per_video"][video]["by_class"]
                np.testing.assert_array_equal(counts[BASE], [[ref[name][key] for key in ("TP", "FP", "FN")]
                                                            for name in base.CLASSES])
                assert next(labels, None) is None and len(paths) == manifest["per_video"][video]["frames"]
            with target.with_suffix(".part").open("wb") as handle:
                np.savez(handle, frames=len(paths), protocol=protocol, counts=counts,
                         predictions=np.concatenate(predictions), offsets=np.asarray(offsets))
            target.with_suffix(".part").replace(target)
            completed[video] = counts
            print(f"{video}: {len(paths)} frames checked", flush=True)
            if args.probe:
                return
    write_results(directory, completed)
    print(directory / "sweep_summary.json", flush=True)


if __name__ == "__main__":
    main()

"""Audit Faster R-CNN COCO box errors in huce_001 and vehicle misses in neu_001."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

import campusflow_coco_baselines as base
from campusflow_m04_ablation_score import ERRORS, fp_records, label_arrays, match_classes, overlaps_xyxy


VIDEOS = ("huce_001", "neu_001")
HEIGHTS = ("<32 px", "32–63 px", "≥64 px")
MISS_TYPES = ("shared_candidate", "below_confidence", "other_class", "loose_same_class", "no_near_candidate")


def audit_frame(output, label, polygons, mapping):
    boxes = output["boxes"].cpu().numpy()
    scores = output["scores"].cpu().numpy()
    classes = np.asarray([mapping.get(label_id, -1) for label_id in output["labels"].tolist()], dtype=np.int64)
    keep = np.flatnonzero((classes >= 0) & base.saved.in_roi(boxes, polygons))
    order = keep[np.argsort(-scores[keep], kind="stable")]
    active = scores[order] >= base.CONFIDENCE
    actual, actual_classes, indexed = label_arrays(label)
    overlaps = overlaps_xyxy(boxes[order], actual)
    predicted_classes = classes[order]
    hits = match_classes(overlaps[active], predicted_classes[active], actual_classes, np.asarray([base.EVAL_IOU]))[0]
    matched = np.zeros(len(actual), dtype=bool)
    matched[hits[hits >= 0]] = True
    counts = np.zeros((len(base.CLASSES), 3), dtype=np.int64)
    for cls in range(len(base.CLASSES)):
        predictions = predicted_classes[active] == cls
        tp = np.count_nonzero(predictions & (hits >= 0))
        counts[cls] = tp, predictions.sum() - tp, np.count_nonzero(actual_classes == cls) - tp
    if label["video_id"] == "huce_001":
        filtered = order[active]
        breakdown, _ = fp_records(label["video_id"], label["frame_idx"],
                                  (boxes[filtered], scores[filtered], classes[filtered], filtered),
                                  overlaps[active], hits, actual_classes, indexed)
        return counts, breakdown

    heights = np.digitize(actual[:, 3] - actual[:, 1], [32, 64])
    size = np.zeros((len(base.CLASSES) - 1, len(HEIGHTS), 2), dtype=np.int64)
    reasons = np.zeros((len(base.CLASSES) - 1, len(MISS_TYPES)), dtype=np.int64)
    for cls in range(1, len(base.CLASSES)):
        for group in range(len(HEIGHTS)):
            group_gt = (actual_classes == cls) & (heights == group)
            size[cls - 1, group] = (matched & group_gt).sum(), group_gt.sum()
        miss = (actual_classes == cls) & ~matched
        if not miss.any():
            continue
        same_class = predicted_classes == cls
        iou = overlaps[:, miss]
        qualifying = iou >= base.EVAL_IOU
        candidates = (
            qualifying[active & same_class].any(axis=0),
            qualifying[~active & same_class].any(axis=0),
            qualifying[active & ~same_class].any(axis=0),
            (iou[active & same_class] >= 0.10).any(axis=0),
        )
        categories = np.select(candidates, range(len(candidates)), default=len(candidates))
        reasons[cls - 1] = np.bincount(categories, minlength=len(MISS_TYPES))
    return counts, size, reasons


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    model, mapping, source = base.load_model("M05")
    metrics_path = base.OUT / "M05/M05_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["protocol"]["sha256"] == source["sha256"]
    with zipfile.ZipFile(base.ARCHIVE) as archive, ThreadPoolExecutor(max_workers=2) as pool:
        _, rois = base.manifest_and_rois(archive)
        for video in VIDEOS:
            paths = sorted(name for name in archive.namelist()
                           if name.startswith(f"final_v268/frames/{video}/") and name.endswith(".jpg"))
            labels = base.saved.json_lines(archive, f"labels/roi/{video}.jsonl")
            totals = None
            paths_by_batch = [paths[i:i + 2] for i in range(0, len(paths), 2)]
            pending = [pool.submit(base.image_array, archive, path) for path in paths_by_batch[0]]
            for batch_index, batch_paths in enumerate(paths_by_batch):
                images = [future.result().cuda().float().div_(255) for future in pending]
                if batch_index + 1 < len(paths_by_batch):
                    pending = [pool.submit(base.image_array, archive, path) for path in paths_by_batch[batch_index + 1]]
                for path, output in zip(batch_paths, model(images), strict=True):
                    label = next(labels)
                    index = int(Path(path).stem)
                    assert label["frame_idx"] == index and label["video_id"] == video
                    values = audit_frame(output, label, rois[video](index), mapping)
                    if totals is None:
                        totals = values
                    else:
                        for accumulated, frame_values in zip(totals, values, strict=True):
                            accumulated += frame_values
                    if (index + 1) % 400 == 0:
                        print(f"{video}: {index + 1}/{len(paths)}", flush=True)
            assert next(labels, None) is None
            reference = metrics["per_video"][video]
            assert len(paths) == reference["frames"]
            counts = totals[0]
            verified = [[reference["by_class"][name][key] for key in ("TP", "FP", "FN")]
                        for name in base.CLASSES]
            np.testing.assert_array_equal(counts, verified)
            result = dict(video=video, frames=len(paths), protocol=metrics["protocol"], **base.summarize(counts))
            if video == "huce_001":
                fp = totals[1]
                np.testing.assert_array_equal(fp.sum(axis=1), counts[:, 1])
                result["fp_by_class"] = {label: dict(zip(ERRORS, map(int, row)))
                                         for label, row in zip(base.CLASSES, fp, strict=True)}
            else:
                sizes, reasons = totals[1:]
                np.testing.assert_array_equal(sizes[:, :, 0].sum(axis=1), counts[1:, 0])
                np.testing.assert_array_equal(sizes[:, :, 1].sum(axis=1), counts[1:, 0] + counts[1:, 2])
                np.testing.assert_array_equal(reasons.sum(axis=1), counts[1:, 2])
                result["vehicle_misses_by_class"] = {label: dict(zip(MISS_TYPES, map(int, row)))
                                                     for label, row in zip(base.CLASSES[1:], reasons, strict=True)}
                result["vehicle_by_height"] = {
                    label: {height: dict(tp=int(tp), gt=int(gt), fn=int(gt - tp),
                                         recall=float(tp / gt) if gt else None)
                            for height, (tp, gt) in zip(HEIGHTS, row, strict=True)}
                    for label, row in zip(base.CLASSES[1:], sizes, strict=True)
                }
            target = base.OUT / "M05" / f"{video}_error_analysis.json"
            base.save_json(target, result)
            print(target, flush=True)


if __name__ == "__main__":
    main()

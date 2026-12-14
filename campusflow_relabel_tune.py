"""Tune confidence, final NMS and matching IoU for the relabeled CampusFlow test."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import time
import zipfile

import numpy as np

from campusflow_m04_ablation import (
    ARCHIVE, BASE_NMS, BASE_SCORE, CLASSES, manifest_and_rois, read_json, save_json, saved, write_csv,
)
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy, pred_arrays
from campusflow_relabel_eval import (
    DESTINATION, MATCH_IOU, RUNS, class_and_micro, labeled_predictions,
)


# The previous joint sweep's NMS and IoU values, with a finer confidence grid.
NMS = np.array([0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60,
                0.65, 0.70, 0.75, 0.80, 0.90])
IOU = np.arange(25, 76, 5) / 100
CONF = np.arange(5, 86) / 100
BASE_NMS_INDEX = NMS.tolist().index(BASE_NMS)
BASE_POINT = (IOU.tolist().index(MATCH_IOU), CONF.tolist().index(BASE_SCORE))


def accumulators(length):
    shape = (length, len(CONF), len(CLASSES))
    return np.zeros((length, len(IOU), len(CONF), len(CLASSES)), dtype=np.int64), np.zeros(shape, dtype=np.int64)


def add_counts(totals, boxes, scores, classes, gt, gt_classes):
    tp, predictions = totals
    for cid in range(len(CLASSES)):
        indices = classes == cid
        class_scores = scores[indices].astype(np.float64)
        selected = np.searchsorted(-class_scores, -CONF, side="right")
        predictions[:, cid] += selected
        if selected[0] and (target := gt[gt_classes == cid]).size:
            n = selected[0]
            overlaps = overlaps_xyxy(boxes[indices][:n].astype(np.float64), target)
            match = match_indices(overlaps, IOU)
            prefix = np.pad(np.cumsum(match >= 0, axis=1), ((0, 0), (1, 0)))
            tp[:, :, cid] += prefix[:, selected]


def finalize(accumulated, gt_counts):
    tp, predictions = accumulated
    return np.stack((tp, predictions[:, None, :, :] - tp, gt_counts - tp), axis=-1)


def cache_path(video, kind):
    return DESTINATION / kind / f"{video}.npz"


def store(path, counts, signature, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with partial.open("wb") as handle:
        np.savez_compressed(handle, counts=counts, signature=signature, frames=frames)
    partial.replace(path)


def load(path, signature, frames):
    with np.load(path, allow_pickle=False) as cache:
        if cache["signature"].item() != signature or cache["frames"].item() != frames:
            raise ValueError(f"Cached data do not match the requested sweep: {path}")
        return cache["counts"]


def fixed_video(model, video, expected, signature, baseline_counts):
    path = cache_path(video, "fixed_nms")
    if path.exists():
        return load(path, signature, expected)
    totals = accumulators(1)
    gt_counts = np.zeros(len(CLASSES), dtype=np.int64)
    with zipfile.ZipFile(ARCHIVE) as archive:
        _, rois = manifest_and_rois(archive)
        for pred, label in labeled_predictions(archive, RUNS[model], video, expected):
            boxes, scores, classes, _ = pred_arrays(pred, rois[video](pred["frame"]))
            gt, gt_classes, _ = label_arrays(label)
            gt_counts += np.bincount(gt_classes, minlength=len(CLASSES))
            add_counts((totals[0][0], totals[1][0]), boxes, scores, classes, gt, gt_classes)
    result = finalize(totals, gt_counts)
    np.testing.assert_array_equal(result[0][BASE_POINT], baseline_counts)
    store(path, result, signature, expected)
    print(f"Fixed NMS {video}: {expected} frames, baseline counts verified", flush=True)
    return result


def row_metrics(counts, nms, iou, conf):
    metrics = class_and_micro(counts)
    return {"nms": float(nms), "evaluation_iou": float(iou), "confidence": float(conf),
            **{key: value for key, value in metrics.items() if key != "by_class"}}


def publish(stage, per_video, lengths, nms_values, signature):
    counts = np.stack([per_video[video] for video in sorted(per_video)]).sum(axis=0)
    rows = []
    for k, nms in enumerate(nms_values):
        for i, iou in enumerate(IOU):
            for j, conf in enumerate(CONF):
                rows.append(row_metrics(counts[k, i, j], nms, iou, conf))
    rows.sort(key=lambda row: (-row["f1"], -row["evaluation_iou"], -row["recall"],
                              row["nms"], row["confidence"]))
    complete = per_video.keys() == lengths.keys()
    report = {
        **json.loads(signature), "stage": stage, "complete": complete,
        "videos_scored": sorted(per_video), "frames_scored": sum(lengths[video] for video in per_video),
        "combinations": len(rows),
        "best_by_evaluation_iou": [next(row for row in rows if row["evaluation_iou"] == iou) for iou in IOU],
        "best_at_evaluation_iou_050": next(row for row in rows if row["evaluation_iou"] == MATCH_IOU),
        "best_across_evaluation_ious": rows[0],
        "baseline": next(row for row in rows if (row["nms"], row["evaluation_iou"], row["confidence"])
                         == (BASE_NMS, MATCH_IOU, BASE_SCORE)),
    }
    if complete:
        write_csv(DESTINATION / f"{stage}_grid.csv", rows)
    save_json(DESTINATION / f"{stage}_summary.json", report)
    print(f"{stage}: {len(per_video)}/{len(lengths)} videos, best F1 at IoU 0.50 "
          f"{report['best_at_evaluation_iou_050']['f1']:.6f}", flush=True)
    return report


def baseline_inputs():
    summary = read_json(DESTINATION / "baseline.json")
    model = summary["winner"]
    ref = read_json(DESTINATION / f"{model}_baseline.json")
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest, _ = manifest_and_rois(archive)
    assert manifest["labels_archive_sha256"] == summary["labels_sha256"] == ref["labels_sha256"]
    signature = json.dumps({"model": model, "labels_sha256": ref["labels_sha256"],
                            "checkpoint_sha256": ref["checkpoint_sha256"],
                            "nms_grid": NMS.tolist(), "iou_grid": IOU.tolist(), "confidence_grid": CONF.tolist()})
    lengths = {video: row["frames"] for video, row in manifest["per_video"].items()}
    return model, ref, lengths, signature


def fixed(model, ref, lengths, signature):
    by_video = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {}
        for video, frames in lengths.items():
            by_class = ref["per_video"][video]["by_class"]
            counts = np.array([[by_class[cls][key] for key in ("TP", "FP", "FN")] for cls in CLASSES])
            jobs[pool.submit(fixed_video, model, video, frames, signature, counts)] = video
        for job in as_completed(jobs):
            by_video[jobs[job]] = job.result()
    return publish("fixed_nms", by_video, lengths, [BASE_NMS], signature)


def predict_nms(model, images):
    """Replay only the final RoI NMS. RPN NMS and checkpoint inference stay stock."""
    import torch
    from torchvision.models.detection.transform import resize_boxes
    from torchvision.ops import boxes as box_ops

    postprocess = model.roi_heads.postprocess_detections
    native_nms = box_ops.batched_nms
    detections_per_image = model.roi_heads.detections_per_img
    original_sizes = [tuple(image.shape[-2:]) for image in images]
    candidates = []

    def capture_final_nms(logits, regression, proposals, image_sizes):
        def capture(boxes, scores, labels, threshold):
            assert threshold == BASE_NMS
            selected = [native_nms(boxes, scores, labels, value)[:detections_per_image] for value in NMS]
            original_boxes = resize_boxes(boxes, image_sizes[len(candidates)], original_sizes[len(candidates)])
            rows = torch.cat((original_boxes, scores[:, None], labels[:, None].to(boxes) - 1), dim=1)
            # Transfer each unique retained box only once, preserving each NMS result's order.
            indices, inverse = torch.unique(torch.cat(selected), sorted=True, return_inverse=True)
            rows_cpu = rows[indices].cpu().numpy()
            lookup = inverse.cpu().numpy()
            groups = []
            start = 0
            for group in selected:
                end = start + len(group)
                groups.append(lookup[start:end])
                start = end
            candidates.append((rows_cpu, groups))
            return selected[BASE_NMS_INDEX]

        box_ops.batched_nms = capture
        try:
            return postprocess(logits, regression, proposals, image_sizes)
        finally:
            box_ops.batched_nms = native_nms

    model.roi_heads.postprocess_detections = capture_final_nms
    try:
        stock = model(images)
    finally:
        model.roi_heads.postprocess_detections = postprocess
    assert len(candidates) == len(images) == len(stock)
    return candidates, stock


def score_nms_frame(totals, candidate, label, roi):
    rows, groups = candidate
    gt, gt_classes, _ = label_arrays(label)
    keep = (rows[:, 4].astype(np.float64) >= CONF[0]) & saved.in_roi(rows[:, :4].astype(np.float64), roi)
    for index, group in enumerate(groups):
        row = rows[group[keep[group]]]
        order = np.argsort(-row[:, 4], kind="stable")
        row = row[order]
        add_counts((totals[0][index], totals[1][index]), row[:, :4], row[:, 4],
                   row[:, 5].astype(np.int8), gt, gt_classes)
    return np.bincount(gt_classes, minlength=len(CLASSES))


def tune(model_id, ref, lengths, signature, pilot_frames=None):
    import torch
    import run_inference

    if model_id != "m05" or ref["checkpoint_sha256"] != run_inference.EXPECTED_HASH:
        raise ValueError("The final RoI NMS sweep expects the original M05 Faster R-CNN checkpoint")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    model = run_inference.load_model()
    batch_size = 2
    by_video = {}
    start_time = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as archive, ThreadPoolExecutor(max_workers=2) as decoder, torch.inference_mode():
        _, rois = manifest_and_rois(archive)
        videos = ["huce_002"] if pilot_frames else sorted(lengths, key=lambda video: (video != "huce_002", video))
        for video in videos:
            frames = lengths[video] if pilot_frames is None else min(pilot_frames, lengths[video])
            path = cache_path(video, "joint_nms")
            if path.exists() and not pilot_frames:
                by_video[video] = load(path, signature, frames)
                print(f"Joint NMS {video}: resumed", flush=True)
                continue
            gt_counts = np.zeros(len(CLASSES), dtype=np.int64)
            totals = accumulators(len(NMS))
            reference_totals = accumulators(1) if pilot_frames else None
            reference = labeled_predictions(archive, RUNS[model_id], video, lengths[video]) if pilot_frames else None
            labels = saved.json_lines(archive, f"labels/roi/{video}.jsonl")

            def decode(start):
                return [decoder.submit(run_inference.image_array, archive,
                                       f"final_v268/frames/{video}/{index:06d}.jpg")
                        for index in range(start, min(start + batch_size, frames))]

            pending = decode(0)
            for start in range(0, frames, batch_size):
                images = [item.result().cuda().float().div_(255) for item in pending]
                end = start + len(images)
                pending = decode(end)
                batches, stock = predict_nms(model, images)
                for index, candidate, output in zip(range(start, end), batches, stock, strict=True):
                    label = next(labels)
                    assert label["frame_idx"] == index and label["video_id"] == video
                    active_roi = rois[video](index)
                    gt_counts += score_nms_frame(totals, candidate, label, active_roi)
                    if pilot_frames:
                        rows, groups = candidate
                        native = rows[groups[BASE_NMS_INDEX]]
                        np.testing.assert_array_equal(native[:, :4], output["boxes"].cpu().numpy())
                        np.testing.assert_array_equal(native[:, 4], output["scores"].cpu().numpy())
                        np.testing.assert_array_equal(native[:, 5], output["labels"].cpu().numpy() - 1)
                        pred, ref_label = next(reference)
                        assert ref_label["frame_idx"] == index
                        boxes, scores, classes, _ = pred_arrays(pred, active_roi)
                        gt, gt_classes, _ = label_arrays(label)
                        add_counts((reference_totals[0][0], reference_totals[1][0]),
                                   boxes, scores, classes, gt, gt_classes)
                if end % 200 == 0 or end == frames:
                    print(f"Joint NMS {video}: {end}/{frames} | {time.perf_counter() - start_time:.1f}s", flush=True)
            result = finalize(totals, gt_counts)
            if pilot_frames:
                original = finalize(reference_totals, gt_counts)[0][BASE_POINT]
                regenerated = result[BASE_NMS_INDEX][BASE_POINT]
                np.testing.assert_array_equal(regenerated, original)
                save_json(DESTINATION / "nms_pilot.json", {
                    **json.loads(signature), "video": video, "frames": frames,
                    "stock_postprocess_exact": True, "saved_baseline_operating_counts_exact": True,
                    "elapsed_seconds": time.perf_counter() - start_time,
                })
                print("NMS pilot matches stock postprocess and saved operating counts", flush=True)
                return
            assert next(labels, None) is None
            fixed_counts = load(cache_path(video, "fixed_nms"), signature, frames)[0]
            regenerated = result[BASE_NMS_INDEX][BASE_POINT]
            saved_counts = fixed_counts[BASE_POINT]
            reconciliation = {
                "exact_operating_counts": bool(np.array_equal(regenerated, saved_counts)),
                "regenerated": class_and_micro(regenerated), "saved": class_and_micro(saved_counts),
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            save_json(path.with_suffix(".json"), reconciliation)
            print(f"Joint NMS {video}: saved baseline counts exact = "
                  f"{reconciliation['exact_operating_counts']}", flush=True)
            store(path, result, signature, frames)
            by_video[video] = result
            publish("joint_nms", by_video, lengths, NMS, signature)
    return publish("joint_nms", by_video, lengths, NMS, signature)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fixed", "pilot", "sweep"])
    parser.add_argument("--pilot-frames", type=int, default=120)
    args = parser.parse_args()
    inputs = baseline_inputs()
    if args.phase == "fixed":
        fixed(*inputs)
    elif args.phase == "pilot":
        tune(*inputs, pilot_frames=args.pilot_frames)
    else:
        tune(*inputs)


if __name__ == "__main__":
    main()

"""Apply and evaluate different final NMS and confidence settings per M05 class."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import zipfile

import numpy as np
import torch
from torchvision.models.detection.transform import resize_boxes
from torchvision.ops import boxes as box_ops

from campusflow_m04_ablation import ARCHIVE, CLASSES, image_array, manifest_and_rois, read_json, save_json, saved, write_csv
from campusflow_m04_ablation_score import label_arrays, match_classes, overlaps_xyxy
from campusflow_relabel_eval import DESTINATION, class_and_micro
import run_inference


OUT = DESTINATION / "class_thresholds"
EVALUATION_IOUS = (0.25, 0.50)
STOCK_NMS = 0.20


def select_settings(report):
    counts = 0
    for video in report["videos_scored"]:
        with np.load(DESTINATION / "joint_nms" / f"{video}.npz", allow_pickle=False) as cache:
            assert json.loads(cache["signature"].item())["labels_sha256"] == report["labels_sha256"]
            counts = counts + cache["counts"]
    nms = np.asarray(report["nms_grid"])
    confidence = np.asarray(report["confidence_grid"])
    profiles, references = [], []
    for iou in EVALUATION_IOUS:
        data = counts[:, report["iou_grid"].index(iou)]
        tp, fp, fn = np.moveaxis(data, -1, 0)
        f1 = 2 * tp / (2 * tp + fp + fn)
        thresholds, independently_scored = [], []
        for cid in range(len(CLASSES)):
            best = f1[:, :, cid]
            options = np.argwhere(best == best.max())
            # Resolve ties by preferring the prior shared NMS, then lower confidence.
            k, j = min(options, key=lambda opt: (abs(nms[opt[0]] - STOCK_NMS), confidence[opt[1]]))
            thresholds.append({"nms": float(nms[k]), "confidence": float(confidence[j])})
            independently_scored.append(data[k, j, cid])
        profiles.append(thresholds)
        references.append(np.asarray(independently_scored))
    return profiles, np.stack(references)


def predict(model, images, profiles):
    """Merge the kept candidates from each class before applying the global cap."""
    head = model.roi_heads
    native = box_ops.batched_nms
    postprocess = head.postprocess_detections
    image_sizes = [tuple(image.shape[-2:]) for image in images]
    all_thresholds = sorted({STOCK_NMS} | {row["nms"] for profile in profiles for row in profile})
    results = []

    def post(logits, regression, proposals, resized):
        def capture(boxes, scores, labels, threshold):
            assert threshold == STOCK_NMS
            all_kept = {nms: native(boxes, scores, labels, nms) for nms in all_thresholds}
            original = resize_boxes(boxes, resized[len(results)], image_sizes[len(results)])
            output = []
            for profile in profiles:
                # Within a class, preserve the stock NMS ordering for tied scores.
                per_class = [all_kept[row["nms"]][labels[all_kept[row["nms"]]] == cid]
                             for cid, row in enumerate(profile, 1)]
                merged = torch.cat(per_class)
                merged = merged[torch.argsort(scores[merged], descending=True, stable=True)]
                confidence = scores.new_tensor([row["confidence"] for row in profile], dtype=torch.float64)
                accepted = scores[merged].double() >= confidence[labels[merged] - 1]
                cut = int(accepted[head.detections_per_img:].sum().item())
                active = merged[:head.detections_per_img][accepted[:head.detections_per_img]]
                rows = torch.cat((original[active], scores[active, None],
                                  (labels[active, None] - 1).to(boxes)), dim=1)
                output.append((rows.cpu().numpy(), cut))
            results.append(output)
            return all_kept[STOCK_NMS]

        box_ops.batched_nms = capture
        try:
            return postprocess(logits, regression, proposals, resized)
        finally:
            box_ops.batched_nms = native

    head.postprocess_detections = post
    try:
        model(images)
    finally:
        head.postprocess_detections = postprocess
    assert len(results) == len(images)
    return results


def score(rows, gt_boxes, gt_classes, polygon, iou):
    boxes = rows[:, :4].astype(np.float64)
    in_roi = saved.in_roi(boxes, polygon)
    boxes = boxes[in_roi]
    classes = rows[in_roi, 5].astype(np.int8)
    matched = match_classes(overlaps_xyxy(boxes, gt_boxes), classes, gt_classes, np.array([iou]))[0]
    width = len(CLASSES)
    tp = np.bincount(classes[matched >= 0], minlength=width)
    predictions = np.bincount(classes, minlength=width)
    truth = np.bincount(gt_classes, minlength=width)
    return np.column_stack((tp, predictions - tp, truth - tp))


def publish(report, profiles, references, video_counts, coverage, cap_counts, *, complete):
    total = sum(video_counts.values())
    profiles_out = {}
    class_rows, video_rows = [], []
    for k, (iou, profile) in enumerate(zip(EVALUATION_IOUS, profiles, strict=True)):
        measured = class_and_micro(total[k])
        settings = dict(zip(CLASSES, profile, strict=True))
        delta = total[k] - references[k] if complete else None
        profiles_out[str(iou)] = {"evaluation_iou": iou, "settings": settings, **measured,
                                  "active_predictions_cut_by_global_cap": int(cap_counts[k]),
                                  "count_delta_vs_independent_grid": delta.tolist() if complete else None}
        for name, row in measured["by_class"].items():
            class_rows.append({"evaluation_iou": iou, "class": name, **settings[name], **row})
        for video, counts in video_counts.items():
            for name, row in class_and_micro(counts[k])["by_class"].items():
                video_rows.append({"evaluation_iou": iou, "video": video, "class": name, **row})
    result = {"complete": complete, "frames": sum(coverage.values()), "video_frames": coverage,
              "labels_sha256": report["labels_sha256"], "checkpoint_sha256": report["checkpoint_sha256"],
              "profiles": profiles_out}
    save_json(OUT / ("summary.json" if complete else "progress.json"), result)
    if complete:
        write_csv(OUT / "per_class.csv", class_rows)
        write_csv(OUT / "per_video_class.csv", video_rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=int)
    args = parser.parse_args()
    if args.pilot is not None and args.pilot < 1:
        parser.error("Pilot length must be positive")
    report = read_json(DESTINATION / "joint_nms_summary.json")
    assert report["complete"] and report["checkpoint_sha256"] == run_inference.EXPECTED_HASH
    baseline = read_json(DESTINATION / "m05_baseline.json")
    profiles, references = select_settings(report)
    check_profile = [{"nms": STOCK_NMS, "confidence": 0.10} for _ in CLASSES]
    operating = (*profiles, check_profile) if args.pilot else profiles
    signature = json.dumps({"labels": report["labels_sha256"], "checkpoint": report["checkpoint_sha256"],
                            "profiles": profiles, "ious": EVALUATION_IOUS, "batch": 2})
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "cache"
    cache.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    model = run_inference.load_model()
    model.roi_heads.nms_thresh = STOCK_NMS
    coverage, video_counts = {}, {}
    cap_counts = np.zeros(len(profiles), dtype=np.int64)
    start = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as archive, ThreadPoolExecutor(max_workers=2) as pool:
        manifest, rois = manifest_and_rois(archive)
        assert manifest["labels_archive_sha256"] == report["labels_sha256"]
        videos = ["huce_002"] if args.pilot else sorted(manifest["videos_included"])
        for video in videos:
            length = manifest["per_video"][video]["frames"]
            frames = min(args.pilot, length) if args.pilot else length
            path = cache / f"{video}.npz"
            if not args.pilot and path.exists():
                with np.load(path, allow_pickle=False) as data:
                    assert data["signature"].item() == signature and data["frames"].item() == frames
                    video_counts[video] = data["counts"]
                    cap_counts += data["cap_counts"]
                coverage[video] = frames
                print(f"{video}: verified cached result", flush=True)
                continue

            counts = np.zeros((len(profiles), len(CLASSES), 3), dtype=np.int64)
            caps = np.zeros(len(profiles), dtype=np.int64)
            labels = saved.json_lines(archive, f"labels/roi/{video}.jsonl")

            def decode(pos):
                return [pool.submit(image_array, archive, f"final_v268/frames/{video}/{j:06d}.jpg")
                        for j in range(pos, min(pos + 2, frames))]

            pending = decode(0)
            for pos in range(0, frames, 2):
                images = [task.result().cuda().float().div_(255) for task in pending]
                end = pos + len(images)
                pending = decode(end)
                outputs = predict(model, images, operating)
                for frame, out in zip(range(pos, end), outputs, strict=True):
                    label = next(labels)
                    assert label["video_id"] == video and label["frame_idx"] == frame
                    gt_boxes, gt_classes, _ = label_arrays(label)
                    roi = rois[video](frame)
                    for k, iou in enumerate(EVALUATION_IOUS):
                        rows, cuts = out[k]
                        counts[k] += score(rows, gt_boxes, gt_classes, roi, iou)
                        caps[k] += cuts
                    if args.pilot:
                        from campusflow_m05_frame_predictions import CHUNK, PREDICTIONS

                        with np.load(PREDICTIONS / f"{video}_{frame // CHUNK * CHUNK:06d}.npz") as saved_rows:
                            offset = frame % CHUNK
                            r = saved_rows["rows"][saved_rows["offsets"][offset]:saved_rows["offsets"][offset + 1]]
                            r = r[r[:, 4].astype(np.float64) >= 0.10]
                        np.testing.assert_array_equal(score(out[-1][0], gt_boxes, gt_classes, roi, 0.25),
                                                      score(r, gt_boxes, gt_classes, roi, 0.25))
                if end % 200 == 0 or end == frames:
                    print(f"{video}: {end}/{frames} | {time.perf_counter() - start:.1f}s", flush=True)
            if not args.pilot:
                assert next(labels, None) is None
                previous = baseline["per_video"][video]["by_class"]
                expected = [previous[name]["TP"] + previous[name]["FN"] for name in CLASSES]
                np.testing.assert_array_equal(counts[:, :, 0] + counts[:, :, 2],
                                              np.broadcast_to(expected, counts.shape[:-1]))
                partial = path.with_suffix(".part")
                with partial.open("wb") as handle:
                    np.savez(handle, counts=counts, cap_counts=caps, frames=frames, signature=signature)
                partial.replace(path)
            coverage[video] = frames
            video_counts[video] = counts
            cap_counts += caps
            if not args.pilot:
                publish(report, profiles, references, video_counts, coverage, cap_counts, complete=False)
    if args.pilot:
        save_json(OUT / "pilot.json", {"frames": sum(coverage.values()), "settings": profiles,
                                      "reference_operating_counts_exact": True})
        print("Pilot matches the saved shared-NMS operating-point counts", flush=True)
        return
    assert sum(coverage.values()) == report["frames_scored"]
    publish(report, profiles, references, video_counts, coverage, cap_counts, complete=True)
    print(f"Verified all {sum(coverage.values())} frames", flush=True)


if __name__ == "__main__":
    main()

"""Rescore the stock COCO Faster R-CNN prediction cache on revised CampusFlow labels."""

from hashlib import file_digest
import json
from pathlib import Path
import time
import zipfile

from numba import njit
import numpy as np

from campusflow_coco_baselines import MODELS
from campusflow_coco_threshold_sweep import CONF, IOU, NMS, OUT as SOURCE
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_tiled_inference import COCO_OUT as OUT
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import class_and_micro
from kaggle_baselines.runtime import write_json
import torch


EVAL_IOUS = np.array([.25, .50])
LEVELS = np.array([.05, .06, .07, .08, .09, .10, .11, .12, .13, .14, .15, .16, .18, .20, .22, .25,
                   .28, .31, .35, .40, .45, .50, .55, .60, .65, .70, .73, .75, .79, .80, .85, .90, .92, .95])
CONTROLS = {"stock_025_070": ([.70] * 5, [.25] * 5),
            "previous_finetuned_settings": ([.20, .20, .40, .10, .20], [.05, .11, .73, .31, .79])}


def digest():
    weights = MODELS["M05"][1]
    path = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
    with path.open("rb") as stream:
        value = file_digest(stream, "sha256").hexdigest()
    assert value.startswith(path.stem.rsplit("-", 1)[1])
    return value


def load_predictions(video, length, checkpoint):
    with np.load(SOURCE / f"{video}.npz", allow_pickle=False) as archive:
        assert json.loads(archive["protocol"].item()) == [checkpoint, CONF.tolist(), IOU.tolist(), NMS.tolist()]
        assert archive["frames"].item() == length
        rows, offsets = archive["predictions"], archive["offsets"]
    assert offsets.shape == (length, len(NMS) + 1) and offsets[-1, -1] == len(rows)
    return rows, offsets


@njit(cache=True)
def count_prefixes(scores, ious, levels):
    matched = match_indices(ious, EVAL_IOUS)
    out = np.empty((len(EVAL_IOUS), len(levels), 3), dtype=np.int64)
    for k in range(len(EVAL_IOUS)):
        p, hit = 0, 0
        for level in range(len(levels) - 1, -1, -1):
            threshold = np.float32(levels[level])
            while p < len(scores) and scores[p] >= threshold:
                hit += matched[k, p] >= 0
                p += 1
            out[k, level, 0] = hit
            out[k, level, 1] = p - hit
            out[k, level, 2] = ious.shape[1] - hit
    return out


def optimum(totals):
    grid = totals[0]
    tp, fp, fn = np.moveaxis(grid, -1, 0)
    value = .65
    for _ in range(30):
        utility = 2 * tp - value * (2 * tp + fp + fn)
        choices = [np.unravel_index(np.argmax(utility[:, :, cid]), utility.shape[:2]) for cid in range(len(CLASSES))]
        mixture = np.stack([grid[n, c, cid] for cid, (n, c) in enumerate(choices)])
        current = class_and_micro(mixture)["f1"]
        if abs(current - value) < 1e-12:
            return choices
        value = current
    raise ValueError("Threshold selection did not converge")


def settings(values):
    return list(zip((NMS.tolist().index(x) for x in values[0]),
                    (LEVELS.tolist().index(x) for x in values[1]), strict=True))


def describe(choices, counts, videos):
    def selected(data, i):
        return np.stack([data[i, n, c, cid] for cid, (n, c) in enumerate(choices)])

    return {"settings": {name: {"nms": float(NMS[n]), "confidence": float(LEVELS[c])}
                         for name, (n, c) in zip(CLASSES, choices, strict=True)},
            "by_iou": {str(iou): class_and_micro(selected(counts, i)) for i, iou in enumerate(EVAL_IOUS)},
            "by_video": {v: {str(iou): class_and_micro(selected(data, i)) for i, iou in enumerate(EVAL_IOUS)}
                         for v, data in videos.items()}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    patch = json.loads(LABELS.with_name("ket_qua_cham_lai.json").read_text())
    with LABELS.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == patch["patched_labels_sha256"]
    checkpoint = digest()
    start = time.perf_counter()
    all_counts, sizes = {}, {}
    with zipfile.ZipFile(ARCHIVE) as images, zipfile.ZipFile(LABELS) as labels:
        manifest, rois = manifest_and_rois(images)
        for v in sorted(manifest["videos_included"]):
            length = manifest["per_video"][v]["frames"]
            rows, offsets = load_predictions(v, length, checkpoint)
            sizes[v] = length
            counts = np.zeros((2, len(NMS), len(LEVELS), 5, 3), dtype=np.int64)
            with labels.open(f"labels/roi/{v}.jsonl") as annotations:
                for frame, line in enumerate(annotations):
                    row = json.loads(line)
                    assert row["frame_idx"] == frame and row["video_id"] == v
                    boxes, classes, _ = label_arrays(row)
                    truth = [boxes[classes == cid] for cid in range(5)]
                    roi = rois[v](frame)
                    for n, (a, b) in enumerate(zip(offsets[frame, :-1], offsets[frame, 1:])):
                        values = rows[a:b]
                        values = values[saved.in_roi(values[:, :4], roi)]
                        for cid in range(5):
                            subset = values[values[:, 5] == cid]
                            counts[:, n, :, cid] += count_prefixes(subset[:, 4], overlaps_xyxy(subset[:, :4], truth[cid]), LEVELS)
            all_counts[v] = counts
            print(f"{v}: {length} | {time.perf_counter() - start:.1f}s", flush=True)
    total = np.sum(list(all_counts.values()), axis=0)
    assert sum(sizes.values()) == patch["frames"]
    profiles = {name: settings(config) for name, config in CONTROLS.items()}
    profiles["best_per_class"] = optimum(total)
    result = {"frames": sum(sizes.values()), "frames_by_video": sizes, "labels_sha256": patch["patched_labels_sha256"],
              "labels_source_sha256": patch["original_labels_sha256"], "checkpoint_sha256": checkpoint,
              "cached_confidence_floor": .05, "evaluation_ious": EVAL_IOUS.tolist(), "confidence": LEVELS.tolist(),
              "nms": NMS.tolist(), "profiles": {name: describe(choice, total, all_counts) for name, choice in profiles.items()}}
    write_json(OUT / "baseline.json", result)
    with (OUT / "threshold_counts.npz").open("wb") as stream:
        np.savez_compressed(stream, **all_counts)
    for name, row in result["profiles"].items():
        print(name, row["by_iou"]["0.25"]["f1"], row["settings"], flush=True)


if __name__ == "__main__":
    main()

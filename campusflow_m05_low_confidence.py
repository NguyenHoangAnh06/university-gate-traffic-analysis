"""Measure lower pedestrian confidence thresholds with stock M05 NMS 0.20."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import zipfile

import numpy as np
import torch

from campusflow_m04_ablation import ARCHIVE, image_array, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_frame_predictions import CHUNK, PREDICTIONS
from campusflow_relabel_eval import DESTINATION
from kaggle_baselines.runtime import write_json
import run_inference


OUT = DESTINATION / "score_refinement_025"
CUTOFFS = np.array([.001, .002, .003, .004, .005, .006, .008, .010, .012, .015, .018, .020, .022, .025])
DEFAULT = CUTOFFS.tolist().index(.020)
LABELS = DESTINATION / "frame_audit/review_xe_tai/labels_truck_review.zip"


def counts(boxes, scores, gt, roi):
    boxes = boxes.astype(np.float64)
    order = np.flatnonzero(saved.in_roi(boxes, roi))
    scores = scores[order].astype(np.float64)
    stable = np.argsort(-scores, kind="stable")
    scores, coords = scores[stable], boxes[order[stable]]
    prefixes = np.searchsorted(-scores, -CUTOFFS, side="right")
    matched = match_indices(overlaps_xyxy(coords, gt), np.array([.25]))[0]
    tp = np.r_[0, np.cumsum(matched >= 0)][prefixes]
    return np.column_stack((tp, prefixes - tp, len(gt) - tp))


def sampled_pairs(length, probe):
    if not probe:
        return list(range(0, length, 2))
    # Evenly space short groups across each video while preserving original batch boundaries.
    centers = np.linspace(0, max(0, length-16), 4, dtype=int)
    starts = {i for center in centers for i in range(center//2*2, min(length, center//2*2+16), 2)}
    return sorted(starts)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "full"))
    args = parser.parse_args()
    probe = args.phase == "pilot"
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / "low_confidence_progress"
    cache_path.mkdir(exist_ok=True)
    patch = json.loads(LABELS.with_name("ket_qua_cham_lai.json").read_text())
    config = {"labels_sha256": patch["patched_labels_sha256"],
              "checkpoint_sha256": run_inference.EXPECTED_HASH, "iou": .25,
              "nms": .20, "confidence": CUTOFFS.tolist(), "batch": 2}
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    model = run_inference.load_model()
    model.roi_heads.nms_thresh = .20
    reports = {}
    start = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as label_pack, ThreadPoolExecutor(max_workers=2) as pool:
        manifest, roi_by_video = manifest_and_rois(archive)
        for video in sorted(manifest["videos_included"]):
            frames = manifest["per_video"][video]["frames"]
            starts = sampled_pairs(frames, probe)
            wanted = [index for pos in starts for index in range(pos, min(pos+2, frames))]
            target = cache_path / f"{video}.json"
            if target.exists() and not probe:
                result = json.loads(target.read_text())
                assert result["signature"] == config and result["frames"] == frames
                reports[video] = result
                continue
            targets = dict()
            selected = set(wanted)
            with label_pack.open(f"labels/roi/{video}.jsonl") as labels:
                for line in labels:
                    row = json.loads(line)
                    if row["frame_idx"] in selected:
                        gt, classes, _ = label_arrays(row)
                        targets[row["frame_idx"]] = gt[classes == 0]
            result_counts = np.zeros((len(CUTOFFS), 3), dtype=np.int64)
            block_loaded = -1

            def decode(pos):
                return [(j, pool.submit(image_array, archive, f"final_v268/frames/{video}/{j:06d}.jpg"))
                        for j in range(pos, min(pos+2, frames))]

            pending = decode(starts[0])
            for n, pos in enumerate(starts):
                batch = [(i, work.result().cuda().float().div_(255)) for i, work in pending]
                pending = decode(starts[n+1]) if n+1 < len(starts) else []
                outputs = model([image for _, image in batch])
                for (frame, _), item in zip(batch, outputs, strict=True):
                    mask = item["labels"] == 1
                    boxes = item["boxes"][mask].cpu().numpy()
                    scores = item["scores"][mask].cpu().numpy()
                    roi = roi_by_video[video](frame)
                    found = counts(boxes, scores, targets[frame], roi)
                    block = frame//CHUNK*CHUNK
                    if (probe or frame % 50 == 0) and block != block_loaded:
                        with np.load(PREDICTIONS / f"{video}_{block:06d}.npz", allow_pickle=False) as cached:
                            old_rows, offsets = cached["rows"], cached["offsets"]
                        block_loaded = block
                    if probe or frame % 50 == 0:
                        i = frame-block
                        rows = old_rows[offsets[i]:offsets[i+1]]
                        rows = rows[rows[:,5] == 0]
                        fixed = counts(rows[:,:4], rows[:,4], targets[frame], roi)
                        np.testing.assert_array_equal(fixed[DEFAULT], found[DEFAULT])
                    result_counts += found
                if not probe and (pos+len(batch)) % 300 == 0:
                    print(f"{video}: {pos+len(batch)}/{frames} | {time.perf_counter()-start:.1f}s", flush=True)
            result = {"signature": config, "frames": len(wanted), "counts": result_counts.tolist()}
            if not probe:
                write_json(target, result)
            reports[video] = result
            print(f"{video}: {len(wanted)} frames verified | {time.perf_counter()-start:.1f}s", flush=True)
    total = np.sum([row["counts"] for row in reports.values()], axis=0)
    delta = total - total[DEFAULT]
    # A micro F1 candidate beats the current result when this quantity is positive.
    utility = 2*delta[:,0] - .7145*(delta[:,0]+delta[:,1])
    best = int(utility.argmax())
    write_json(OUT / f"low_confidence_{args.phase}.json", {
        "signature": config, "frames": sum(row["frames"] for row in reports.values()),
        "counts": total.tolist(), "by_video": reports, "best": float(CUTOFFS[best]),
        "utility_vs_002": utility.tolist(),
    })
    print("Best threshold", CUTOFFS[best], "utility", utility[best], flush=True)


if __name__ == "__main__":
    main()

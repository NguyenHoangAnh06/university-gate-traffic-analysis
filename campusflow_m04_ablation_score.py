"""Score M04 ablations and export auditable frame-level FP data."""
import argparse
from collections import Counter
import csv
import gzip
import itertools
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
from numba import njit

from campusflow_m04_ablation import (
    ARCHIVE, AREA_RANGES, BASE_NMS, BASE_SCORE, CLASSES, CLASS_MAP, CONFIDENCE, EVAL_IOU, IOU_THRESHOLDS,
    KEY, MAX_DETECTIONS, NMS, OUT, ROOT, RUN, interpolated_ap, iou, manifest_and_rois, match_image,
    read_json, rows_for_video, save_json, saved, verify_counts, write_csv,
)

BASE = NMS.index(BASE_NMS)
H1_BASE = CONFIDENCE.index(BASE_SCORE)
H3_BASE = EVAL_IOU.index(0.50)
AP_THRESHOLDS = np.asarray(IOU_THRESHOLDS, dtype=np.float64)
ERRORS = ("duplicate", "localization", "classification", "combined", "unmatched/background candidate")
FP_FIELDS = ["video","frame","class","prediction_index","confidence_score","x1","y1","x2","y2",
             "max_iou_same_class","max_iou_any_class","best_gt_id","best_gt_class","best_gt_track_id",
             "gt_already_matched","best_same_class_gt_id","best_same_class_gt_already_matched","error_type"]


@njit(cache=True)
def match_indices(overlap, thresholds):
    """All-area CampusFlow matching. Last GT breaks equal-IoU ties."""
    matched = np.full((len(thresholds), overlap.shape[0]), -1, dtype=np.int32)
    for step, threshold in enumerate(thresholds):
        used = np.zeros(overlap.shape[1], dtype=np.bool_)
        for row in range(overlap.shape[0]):
            best_score, best = threshold, -1
            for col in range(overlap.shape[1]):
                score = overlap[row, col]
                if not used[col] and score >= best_score:
                    best_score, best = score, col
            if best >= 0:
                used[best] = True
                matched[step, row] = best
    return matched


@njit(cache=True)
def overlaps_xyxy(pred, gt):
    matrix = np.zeros((len(pred), len(gt)), dtype=np.float64)
    for i in range(len(pred)):
        a = pred[i]
        area_a = max(a[2]-a[0],0.0) * max(a[3]-a[1],0.0)
        for j in range(len(gt)):
            b = gt[j]
            iw = max(min(a[2],b[2])-max(a[0],b[0]),0.0)
            ih = max(min(a[3],b[3])-max(a[1],b[1]),0.0)
            if iw == 0.0 or ih == 0.0:
                continue
            intersection = iw * ih
            area_b = (b[2]-b[0]) * (b[3]-b[1])
            matrix[i,j] = intersection / (area_a + area_b - intersection)
    return matrix


def label_arrays(label):
    indexed = [(idx, obj) for idx, obj in enumerate(label["detections"]) if obj["class"] in CLASS_MAP]
    boxes = np.asarray([obj["xyxy"] for _, obj in indexed], dtype=np.float64).reshape(-1,4)
    classes = np.asarray([CLASS_MAP[obj["class"]] for _, obj in indexed], dtype=np.int8)
    return boxes, classes, indexed


def pred_arrays(pred, polygons):
    boxes = np.asarray(pred["boxes"], dtype=np.float64).reshape(-1,4)
    scores = np.asarray(pred["scores"], dtype=np.float64)
    classes = np.asarray(pred["labels"], dtype=np.int8)
    indices = np.flatnonzero(saved.in_roi(boxes, polygons))
    order = indices[np.argsort(-scores[indices], kind="stable")[:MAX_DETECTIONS]]
    return boxes[order], scores[order], classes[order], order


def match_classes(overlaps, classes, gt_classes, thresholds):
    output = np.full((len(thresholds), len(classes)), -1, dtype=np.int32)
    for cls in range(len(CLASSES)):
        pred = np.flatnonzero(classes == cls)
        gt = np.flatnonzero(gt_classes == cls)
        if pred.size and gt.size:
            matched = match_indices(overlaps[np.ix_(pred, gt)], thresholds)
            output[:, pred] = np.where(matched >= 0, gt[np.maximum(matched, 0)], -1)
    return output


def count_at_thresholds(scores, classes, matches, gt_classes, cutoffs):
    counts = np.zeros((len(cutoffs), len(CLASSES), 3), dtype=np.int64)
    one_match = matches.shape[0] == 1
    for step, cutoff in enumerate(cutoffs):
        active = scores >= cutoff
        hit = active & (matches[0 if one_match else step] >= 0)
        counts[step,:,0] = np.bincount(classes[hit], minlength=len(CLASSES))
        counts[step,:,1] = np.bincount(classes[active & ~hit], minlength=len(CLASSES))
        counts[step,:,2] = np.bincount(gt_classes, minlength=len(CLASSES)) - counts[step,:,0]
    return counts


def best_indices(row, indices):
    if not len(indices):
        return -1, 0.0
    selected = indices[::-1]
    index = int(selected[row[selected].argmax()])
    value = float(row[index])
    return (index, value) if value > 0.0 else (-1, 0.0)


def fp_records(video, frame, arrays, overlap, matches, gt_classes, indexed, writer=None):
    boxes, scores, classes, source_indices = arrays
    used = np.zeros(len(gt_classes), dtype=bool)
    same_indices = [np.flatnonzero(gt_classes == cls) for cls in range(len(CLASSES))]
    others = [np.flatnonzero(gt_classes != cls) for cls in range(len(CLASSES))]
    all_indices = np.arange(len(gt_classes))
    breakdown = np.zeros((len(CLASSES), len(ERRORS)), dtype=np.int64)
    hists = np.zeros((2, 20), dtype=np.int64)
    for k in range(np.searchsorted(-scores, -BASE_SCORE, side="right")):
        gt_match = matches[k]
        if gt_match >= 0:
            used[gt_match] = True
            continue
        cls = classes[k]
        row = overlap[k]
        same_id, same = best_indices(row, same_indices[cls])
        other_id, other = best_indices(row, others[cls])
        if same >= 0.50:
            if not used[same_id]:
                raise ValueError("An eligible, unclaimed GT appeared as FP")
            category = 0
        elif other >= 0.50:
            category = 2
        elif same >= 0.10:
            category = 1
        elif other >= 0.10:
            category = 3
        else:
            category = 4
        breakdown[cls,category] += 1
        if writer is None:
            continue
        any_id, any_iou = best_indices(row, all_indices)
        hists[0,min(19,int(same*20))] += 1
        hists[1,min(19,int(any_iou*20))] += 1
        best = indexed[any_id] if any_id >= 0 else (None,{})
        writer.writerow([video,frame,CLASSES[cls],source_indices[k],float(scores[k]),*boxes[k].tolist(),
                         same,any_iou,best[0],best[1].get("class"),best[1].get("track_id"),
                         int(used[any_id]) if any_id >= 0 else "",indexed[same_id][0] if same_id >= 0 else "",
                         int(used[same_id]) if same_id >= 0 else "",ERRORS[category]])
    return breakdown, hists


def store_ap(path, score_parts, class_parts, match_parts, gt_by_class, **counts):
    with path.with_suffix(".part").open("wb") as file:
        np.savez(file, scores=np.concatenate(score_parts).astype(np.float32),
                 classes=np.concatenate(class_parts).astype(np.int8),
                 matched=np.concatenate(match_parts, axis=1), gt=gt_by_class, **counts)
    path.with_suffix(".part").replace(path)


def ap_results(paths):
    by_class = {}
    ap50_classes = {}
    for cls, name in enumerate(CLASSES):
        scores, matches, truth = [], [], 0
        for path in paths:
            with np.load(path) as data:
                keep = data["classes"] == cls
                scores.append(data["scores"][keep])
                matches.append(data["matched"][:, keep])
                truth += int(data["gt"][cls])
        scores = np.concatenate(scores)
        matched = np.concatenate(matches, axis=1)
        aps = [interpolated_ap(scores, hit, truth) for hit in matched]
        by_class[name] = float(np.mean(aps)) if truth else None
        ap50_classes[name] = aps[0]
    return {"mAP50_95":float(np.mean([x for x in by_class.values() if x is not None])),
            "mAP50":float(np.mean([x for x in ap50_classes.values() if x is not None])),
            "AP_by_class":by_class}


def histogram(scores, matches):
    table = np.zeros((2, 100), dtype=np.int64)
    for idx, mask in enumerate((matches >= 0, matches < 0)):
        table[idx] = np.histogram(scores[mask], bins=np.linspace(0,1,101))[0]
    return table


def baseline_sweeps():
    verification = read_json(OUT / "baseline_verification.json")
    assert verification["pilot"]["exact_match"]
    cache = OUT / "scoring_cache"
    cache.mkdir(exist_ok=True)
    archived = read_json(RUN / "metrics.json")
    paths = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest, rois = manifest_and_rois(archive)
        for video in sorted(manifest["videos_included"]):
            path = cache / f"saved_{video}.npz"
            fp_path = cache / f"fp_{video}.csv.gz"
            paths.append(path)
            if path.exists() and fp_path.exists():
                with np.load(path) as data:
                    verify_counts(data["h1"][H1_BASE], archived["per_video"][video], video)
                continue
            score_parts, class_parts, match_parts = [], [], []
            h1 = np.zeros((len(CONFIDENCE), len(CLASSES), 3), dtype=np.int64)
            h3 = np.zeros((len(EVAL_IOU), len(CLASSES), 3), dtype=np.int64)
            error_counts = np.zeros((len(CLASSES), len(ERRORS)), dtype=np.int64)
            iou_hists = np.zeros((2,20), dtype=np.int64)
            confidence_hists = np.zeros((2,100), dtype=np.int64)
            gt_by_class = np.zeros(len(CLASSES), dtype=np.int64)
            with gzip.open(fp_path.with_suffix(".part"), "wt", encoding="utf-8", newline="", compresslevel=2) as fp_file:
                fp_writer = csv.writer(fp_file)
                fp_writer.writerow(FP_FIELDS)
                for index, (pred, label) in enumerate(rows_for_video(archive, video)):
                    polygons = rois[video](index)
                    arrays = pred_arrays(pred, polygons)
                    boxes, scores, classes, _ = arrays
                    gt, gt_classes, indexed = label_arrays(label)
                    if (pred["width"],pred["height"]) != (label["width"],label["height"]) or not saved.in_roi(gt, polygons).all():
                        raise ValueError(f"Frame geometry or ROI mismatch {video}/{index}")
                    overlaps = overlaps_xyxy(boxes, gt)
                    aps = match_classes(overlaps, classes, gt_classes, AP_THRESHOLDS)
                    base = aps[0]
                    operating = scores >= BASE_SCORE
                    iou_matches = match_classes(overlaps[operating], classes[operating], gt_classes, np.asarray(EVAL_IOU))
                    if not np.array_equal(iou_matches[H3_BASE], base[operating]):
                        raise ValueError(f"Different baseline matching prefix {video}/{index}")
                    h1 += count_at_thresholds(scores, classes, aps[:1], gt_classes, CONFIDENCE)
                    h3 += count_at_thresholds(scores[operating], classes[operating], iou_matches, gt_classes, [BASE_SCORE]*len(EVAL_IOU))
                    by_error, distributions = fp_records(video,index,arrays,overlaps,base,gt_classes,indexed,fp_writer)
                    error_counts += by_error
                    iou_hists += distributions
                    confidence_hists += histogram(scores[operating], base[operating])
                    score_parts.append(scores)
                    class_parts.append(classes)
                    match_parts.append(aps >= 0)
                    gt_by_class += np.bincount(gt_classes, minlength=len(CLASSES))
            assert index+1 == manifest["per_video"][video]["frames"]
            verify_counts(h1[H1_BASE], archived["per_video"][video], video)
            assert np.array_equal(h1[H1_BASE], h3[H3_BASE]) and np.array_equal(error_counts.sum(axis=1),h1[H1_BASE,:,1])
            store_ap(path,score_parts,class_parts,match_parts,gt_by_class,h1=h1,h3=h3,errors=error_counts,
                     iou_hists=iou_hists,confidence_hists=confidence_hists)
            fp_path.with_suffix(".part").replace(fp_path)
            print(f"Baseline sweeps and FP analysis complete: {video}", flush=True)
    with gzip.open(OUT / "fp_details.csv.gz.part", "wb", compresslevel=2) as target:
        for idx, video in enumerate(sorted(manifest["videos_included"])):
            with gzip.open(cache / f"fp_{video}.csv.gz", "rb") as source:
                if idx:
                    source.readline()
                for chunk in iter(lambda:source.read(1<<20),b""):
                    target.write(chunk)
    (OUT / "fp_details.csv.gz.part").replace(OUT / "fp_details.csv.gz")
    baseline = np.sum([load_field(p,"h1")[H1_BASE] for p in paths],axis=0)
    verify_counts(baseline,archived["all_frames"],"all CampusFlow frames")
    report = ap_results(paths)
    for key in ("mAP50_95","mAP50"):
        if abs(report[key]-archived["all_frames"][key]) > 1e-12:
            raise ValueError(f"AP reproduction failed for {key}: {report[key]} vs {archived['all_frames'][key]}")
    observed = dict(zip(("TP","FP","FN"),map(int,baseline.sum(axis=0))))
    save_json(OUT / "saved_baseline_result.json", {"counts":observed,"AP":report,"frames":manifest["frames_total"],
        "video_count":len(paths),"per_video_and_class_exact":True,"frame_50_reference_exact":True})
    print("Full archived M04 baseline reproduced, including COCO-style AP", flush=True)


def load_field(path, field):
    with np.load(path) as data:
        return data[field]


def duplicate_counts(overlap, classes, gt_classes, scores, base):
    codes = np.zeros(len(CLASSES), dtype=np.int64)
    for cls in range(len(CLASSES)):
        pred = np.flatnonzero((classes == cls) & (scores >= BASE_SCORE) & (base < 0))
        gt = np.flatnonzero(gt_classes == cls)
        if pred.size and gt.size:
            codes[cls] = int((overlap[np.ix_(pred,gt)].max(axis=1) >= 0.50).sum())
    return codes


def nms_video(path, archive, video, polygons, destination):
    with np.load(path) as data:
        offsets, all_boxes, all_scores, all_classes = [data[name] for name in ("offsets","boxes","scores","classes")]
        sizes, times, frames = [data[name] for name in ("sizes","timing","frames")]
        assert np.array_equal(data["thresholds"],NMS)
    counts = np.zeros((len(NMS),len(CLASSES),3),dtype=np.int64)
    duplicate = np.zeros((len(NMS),len(CLASSES)),dtype=np.int64)
    gt_by_class = np.zeros(len(CLASSES),dtype=np.int64)
    scores_by_nms = [[] for _ in NMS]
    classes_by_nms = [[] for _ in NMS]
    matches_by_nms = [[] for _ in NMS]
    for frame, label in zip(frames, saved.json_lines(archive,f"labels/roi/{video}.jsonl"), strict=True):
        assert frame == label["frame_idx"]
        gt, gt_classes, _ = label_arrays(label)
        roi = polygons(frame)
        start, stop = offsets[frame * len(NMS)], offsets[(frame+1)*len(NMS)]
        unique, inverse = np.unique(all_boxes[start:stop], axis=0, return_inverse=True)
        in_roi = saved.in_roi(unique.astype(np.float64), roi)
        overlap = overlaps_xyxy(unique.astype(np.float64),gt)
        gt_by_class += np.bincount(gt_classes,minlength=len(CLASSES))
        for index in range(len(NMS)):
            a,b = offsets[frame*len(NMS)+index:frame*len(NMS)+index+2]
            lookup = inverse[a-start:b-start]
            active = np.flatnonzero(in_roi[lookup])
            # Original evaluator uses a stable score sort within the post-NMS limit.
            active = active[np.argsort(-all_scores[a:b][active],kind="stable")]
            scores = all_scores[a:b][active].astype(np.float64)
            classes = all_classes[a:b][active]
            selected = overlap[lookup[active]]
            matches = match_classes(selected,classes,gt_classes,AP_THRESHOLDS)
            counts[index] += count_at_thresholds(scores,classes,matches[:1],gt_classes,[BASE_SCORE])[0]
            duplicate[index] += duplicate_counts(selected,classes,gt_classes,scores,matches[0])
            scores_by_nms[index].append(scores)
            classes_by_nms[index].append(classes)
            matches_by_nms[index].append(matches >= 0)
    for index, value in enumerate(NMS):
        store_ap(destination[index],scores_by_nms[index],classes_by_nms[index],matches_by_nms[index],gt_by_class,
                 counts=counts[index],duplicates=duplicate[index],size_sum=sizes.sum(axis=0)[[0,index+1]],
                 nms_ms=times[:,index].sum(),shared_ms=times[:,-2].sum(),sweep_total_wall_ms=times[:,-1].sum(),
                 after_image_cap=np.minimum(sizes[:,index+1],MAX_DETECTIONS).sum(), in_roi_count=sum(map(len,scores_by_nms[index])),frames=len(frames))
    return counts[BASE]


def nms_sweeps(wait):
    verification = read_json(OUT / "baseline_verification.json")
    assert verification["pilot"]["exact_match"]
    cache = OUT / "scoring_cache"
    cache.mkdir(exist_ok=True)
    archived = read_json(RUN / "metrics.json")
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest, rois = manifest_and_rois(archive)
        pending = set(manifest["videos_included"])
        while pending:
            done = set()
            for video in sorted(pending):
                path = OUT / "nms_cache" / f"{video}.npz"
                if not path.exists():
                    continue
                dest = [cache / f"nms_{value:.2f}_{video}.npz" for value in NMS]
                counts = load_field(dest[BASE],"counts") if all(p.exists() for p in dest) else nms_video(path,archive,video,rois[video],dest)
                verify_counts(counts,archived["per_video"][video],f"regenerated NMS=.50 {video}")
                print(f"NMS sweeps scored and baseline reconciled: {video}", flush=True)
                done.add(video)
            pending.difference_update(done)
            if pending and not wait:
                raise FileNotFoundError(f"Missing NMS outputs for {sorted(pending)} in {OUT / 'nms_cache'}")
            if pending:
                time.sleep(10)
        aps = {}
        for value in NMS:
            paths = [cache / f"nms_{value:.2f}_{video}.npz" for video in sorted(manifest["videos_included"])]
            aps[f"{value:.2f}"] = ap_results(paths)
            print(f"NMS={value:.2f} AP50:95 = {aps[f'{value:.2f}']['mAP50_95']:.6f}", flush=True)
        ref = archived["all_frames"]["mAP50_95"]
        actual = aps[f"{BASE_NMS:.2f}"]["mAP50_95"]
        save_json(OUT / "nms_ap_result.json", {"AP":aps,"baseline_mAP50_95_delta":actual-ref,
                  "operating_counts_exact_per_video_and_class":True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["baseline","nms"])
    parser.add_argument("--wait",action="store_true")
    args = parser.parse_args()
    if args.phase == "baseline":
        baseline_sweeps()
    else:
        nms_sweeps(args.wait)

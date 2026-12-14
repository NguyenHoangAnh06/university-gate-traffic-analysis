"""Diagnose per-frame M05 matches, false positives, and missed annotations."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import heapq
import json
import time
import zipfile

import cv2
import numpy as np

from campusflow_m04_ablation import CLASSES, manifest_and_rois, read_json, save_json, saved, write_csv
from campusflow_m04_ablation_score import label_arrays, match_classes, overlaps_xyxy
from campusflow_m05_frame_predictions import ARCHIVE, CHUNK, OUT, PREDICTIONS
from campusflow_relabel_eval import DESTINATION


FP_KINDS = ("duplicate", "wrong_class", "bicycle", "outside_roi", "localization",
            "weak_other_overlap", "unmatched")
FN_KINDS = ("competition", "wrong_class", "low_confidence", "outside_roi",
            "localization", "no_candidate")
HEIGHTS = ("<16 px", "16-31 px", "32-63 px", ">=64 px")


def xyxy(detections):
    return np.asarray([box["xyxy"] for box in detections], dtype=np.float64).reshape(-1, 4)


def max_per_row(overlaps):
    if overlaps.shape[1] == 0:
        return np.zeros(overlaps.shape[0]), np.full(overlaps.shape[0], -1, dtype=int)
    indices = overlaps.argmax(axis=1)
    return overlaps[np.arange(len(overlaps)), indices], indices


def box_key(box):
    return box["class"], tuple(box["xyxy"]), box.get("track_id")


def outside_boxes(full, roi):
    remaining = Counter(box_key(box) for box in roi)
    outside = []
    for box in full:
        key = box_key(box)
        if remaining[key]:
            remaining[key] -= 1
        else:
            outside.append(box)
    assert not any(remaining.values())
    return outside


def candidate_examples(examples, seq, category, video, frame, cid, rows, gt, scores):
    if not len(rows):
        return
    # Only one example per frame and per error pair. Render spatially spaced choices later.
    index = int(np.argmax(scores))
    score = float(scores[index])
    exemplar = (score, seq, {
        "kind": category, "class": CLASSES[cid], "video": video, "frame": frame,
        "prediction": rows[index][:5].tolist(), "reference": gt[index],
    })
    heap = examples[(category, CLASSES[cid], video)]
    if len(heap) < 12:
        heapq.heappush(heap, exemplar)
    elif exemplar > heap[0]:
        heapq.heapreplace(heap, exemplar)


def classify(rows, full, label, polygon, cfg, counters, examples, hotspots, frame_key):
    video, frame = frame_key
    confidence, threshold = cfg["confidence"], cfg["evaluation_iou"]
    gt, truth_classes, indexed = label_arrays(label)
    all_boxes = rows[:, :4].astype(np.float64)
    all_classes = rows[:, 5].astype(np.int8)
    scores = rows[:, 4].astype(np.float64)
    inside = saved.in_roi(all_boxes, polygon)
    operating = scores >= confidence
    active = np.flatnonzero(inside & operating)
    active = active[np.argsort(-scores[active], kind="stable")]
    overlap = overlaps_xyxy(all_boxes, gt)
    matches = match_classes(overlap[active], all_classes[active], truth_classes, np.array([threshold]))[0]
    confirmed = np.zeros(len(gt), dtype=bool)
    confirmed[matches[matches >= 0]] = True
    matched_counts = np.bincount(truth_classes[confirmed], minlength=len(CLASSES))
    truth_counts = np.bincount(truth_classes, minlength=len(CLASSES))
    false_positives = np.bincount(all_classes[active[matches < 0]], minlength=len(CLASSES))
    frame_counts = np.column_stack((matched_counts, false_positives, truth_counts - matched_counts))
    bikes = [box for box in label["detections"] if box["class"] == "bicycle"]
    outside = outside_boxes(full["detections"], label["detections"])
    frame_rows = []
    for cid, name in enumerate(CLASSES):
        gt_ids = np.flatnonzero(truth_classes == cid)
        others = np.flatnonzero(truth_classes != cid)
        fp_ids = active[(matches < 0) & (all_classes[active] == cid)]
        fp_boxes = all_boxes[fp_ids]
        same, same_id = max_per_row(overlap[np.ix_(fp_ids, gt_ids)])
        different, different_id = max_per_row(overlap[np.ix_(fp_ids, others)])
        bike, bike_id = max_per_row(overlaps_xyxy(fp_boxes, xyxy(bikes)))
        excluded, excluded_id = max_per_row(overlaps_xyxy(fp_boxes, xyxy(outside)))
        remaining = np.ones(len(fp_ids), dtype=bool)
        local = {}
        for kind, values, condition, references, indices in (
            ("duplicate", same, same >= threshold, [indexed[i][1] for i in gt_ids], same_id),
            ("wrong_class", different, different >= threshold, [indexed[i][1] for i in others], different_id),
            ("bicycle", bike, bike >= threshold, bikes, bike_id),
            ("outside_roi", excluded, excluded >= threshold, outside, excluded_id),
            ("localization", same, same >= 0.10, [indexed[i][1] for i in gt_ids], same_id),
            ("weak_other_overlap", different, different >= 0.10, [indexed[i][1] for i in others], different_id),
            ("unmatched", scores[fp_ids], remaining, [], np.full(len(fp_ids), -1)),
        ):
            chosen = np.flatnonzero(remaining & condition)
            remaining[chosen] = False
            local["FP_" + kind] = len(chosen)
            for k in chosen:
                ref = references[indices[k]] if indices[k] >= 0 else None
                if kind == "wrong_class":
                    counters["fp_confusion"][(name, ref["class"])] += 1
                    if values[k] >= 0.50:
                        counters["fp_confusion_iou50"][(name, ref["class"])] += 1
                if kind == "outside_roi":
                    counters["fp_outside"][(name, ref["class"])] += 1
            refs = [references[indices[k]] if indices[k] >= 0 else None for k in chosen]
            candidate_examples(examples, frame, kind, video, frame, cid, rows[fp_ids[chosen]], refs, values[chosen])
            if kind == "unmatched" and len(chosen):
                boxes = fp_boxes[chosen]
                centers = (boxes[:, :2] + boxes[:, 2:]) / 2
                cells = np.floor_divide(centers, 48).astype(int)
                hotspots[(video, name)].update(set(map(tuple, cells)))

        missing = gt_ids[~confirmed[gt_ids]]
        same_cls = all_classes == cid
        unknown = np.ones(len(missing), dtype=bool)
        for kind, pred_mask, cutoff in (
            ("competition", inside & operating & same_cls, threshold),
            ("wrong_class", inside & operating & ~same_cls, threshold),
            ("low_confidence", inside & ~operating & same_cls, threshold),
            ("outside_roi", ~inside & operating & same_cls, threshold),
            ("localization", inside & operating & same_cls, 0.10),
        ):
            pred_ids = np.flatnonzero(pred_mask)
            best_pair, best_box = max_per_row(overlap[np.ix_(pred_ids, missing)].T)
            selected = np.flatnonzero(unknown & (best_pair >= cutoff))
            local["FN_" + kind] = len(selected)
            unknown[selected] = False
            if kind == "wrong_class":
                counters["fn_confusion"].update((name, CLASSES[all_classes[pred_ids[best_box[k]]]])
                                                for k in selected)
        local["FN_no_candidate"] = int(unknown.sum())
        if unknown.any():
            missed = missing[unknown]
            heights = gt[missed, 3] - gt[missed, 1]
            candidate_examples(examples, frame, "missed", video, frame, cid,
                               np.zeros((len(missed), 5)), [indexed[idx][1] for idx in missed], heights)

        for idx in gt_ids:
            obj = indexed[idx][1]
            hit = int(confirmed[idx])
            height = HEIGHTS[np.searchsorted([16, 32, 64], gt[idx, 3] - gt[idx, 1], side="right")]
            counters["size"][(name, height, hit)] += 1
            if obj.get("role_review"):
                counters["role"][(name, obj["role_review"], hit)] += 1

        tp, fp, fn = map(int, frame_counts[cid])
        assert sum(v for k, v in local.items() if k.startswith("FP_")) == fp
        assert sum(v for k, v in local.items() if k.startswith("FN_")) == fn
        frame_rows.append({"video": video, "frame": frame, "class": name,
                           "TP": tp, "FP": fp, "FN": fn, **local})
    return frame_counts, frame_rows


def load_chunk(video, lo, data, limit):
    path = PREDICTIONS / f"{video}_{lo:06d}.npz"
    with np.load(path, allow_pickle=False) as rows:
        config = json.loads(rows["signature"].item())
        np.testing.assert_array_equal(rows["frames"], np.arange(lo, limit))
        assert config == data
        return rows["rows"], rows["offsets"]


def summarize_failure(frames):
    return {kind: [{**dict(zip(("class", "reference", "matched"), key)), "count": count}
                   for key, count in counts.most_common()]
            for kind, counts in frames.items()}


def write_examples(archive, examples):
    dest = OUT / "examples"
    dest.mkdir(exist_ok=True)
    chosen = []
    for (kind, cls) in sorted({key[:2] for key in examples}):
        pool = sorted((item for key, heap in examples.items() if key[:2] == (kind, cls)
                       for item in heap), key=lambda row: (row[0], row[1], row[2]["video"]), reverse=True)
        selected = []
        for score, _, item in pool:
            if any(old["video"] == item["video"] and abs(old["frame"] - item["frame"]) < 90 for old in selected):
                continue
            if sum(old["video"] == item["video"] for old in selected) >= 1:
                continue
            selected.append(item)
            if len(selected) == 3:
                break
        chosen.extend(selected)
    for item in chosen:
        video, frame = item["video"], item["frame"]
        raw = archive.read(f"final_v268/frames/{video}/{frame:06d}.jpg")
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        coordinates = []
        for detected, color, text in ((item["prediction"][:4], (50, 115, 255),
                                        f"Pred {item['class']} {item['prediction'][4]:.2f}"),
                                       (item["reference"]["xyxy"] if item["reference"] else [], (68, 240, 90),
                                        f"GT {item['reference']['class']}" if item["reference"] else "")):
            if not detected or max(detected) <= 0:
                continue
            points = np.rint(detected).astype(int)
            coordinates.append(points)
            a, b, c, d = map(int, points)
            cv2.rectangle(image, (a, b), (c, d), color, 2)
            cv2.putText(image, text, (a, max(15, b - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, color, 1, cv2.LINE_AA)
        if coordinates:
            boxes = np.asarray(coordinates)
            x1, y1 = np.maximum(boxes[:, :2].min(axis=0) - (80, 55), 0)
            x2, y2 = np.minimum(boxes[:, 2:].max(axis=0) + (80, 55), image.shape[1::-1])
            image = image[y1:y2, x1:x2]
        name = f"{item['class']}_{item['kind']}_{video}_{frame:06d}.jpg"
        assert cv2.imwrite(str(dest / name), image)
        item["file"] = f"examples/{name}"
    save_json(OUT / "examples.json", chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true")
    mode.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    best = read_json(DESTINATION / "joint_nms_summary.json")
    cfg = best["best_across_evaluation_ious"]
    grid = (best["nms_grid"], best["iou_grid"], best["confidence_grid"])
    idx = tuple(values.index(cfg[key]) for values, key in zip(grid, ("nms", "evaluation_iou", "confidence")))
    signature = {"labels_sha256": best["labels_sha256"], "nms": cfg["nms"],
                 "checkpoint_sha256": best["checkpoint_sha256"]}
    counters = defaultdict(Counter)
    examples = defaultdict(list)
    hotspots = defaultdict(Counter)
    totals = defaultdict(Counter)
    coverage = {}
    path = OUT / ("frame_counts_partial.csv.gz" if args.partial else "frame_counts.csv.gz")
    temp = path.with_suffix(".part")
    with zipfile.ZipFile(ARCHIVE) as archive, gzip.open(temp, "wt", encoding="utf-8", newline="") as output:
        manifest, polygons = manifest_and_rois(archive)
        writer = None
        for video in best["videos_scored"]:
            count = manifest["per_video"][video]["frames"]
            roi = saved.json_lines(archive, f"labels/roi/{video}.jsonl")
            full = saved.json_lines(archive, f"labels/full/{video}.jsonl")
            evaluated = 0
            total_matches = np.zeros((len(CLASSES), 3), dtype=np.int64)
            for lo in range(0, count, CHUNK):
                hi = min(lo + CHUNK, count)
                chunk_path = PREDICTIONS / f"{video}_{lo:06d}.npz"
                if args.partial and not chunk_path.exists():
                    break
                if args.wait:
                    while not chunk_path.exists():
                        time.sleep(2)
                rows, offsets = load_chunk(video, lo, signature, hi)
                for j, (labels_full, label) in enumerate(zip(full, roi), lo):
                    assert label["frame_idx"] == labels_full["frame_idx"] == j
                    detections = rows[offsets[j - lo]:offsets[j - lo + 1]]
                    counts, by_class = classify(detections, labels_full, label, polygons[video](j),
                                                cfg, counters, examples, hotspots, (video, j))
                    total_matches += counts
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=list(by_class[0]))
                        writer.writeheader()
                    writer.writerows(by_class)
                    for row in by_class:
                        values = {key: value for key, value in row.items() if key not in ("video", "frame", "class")}
                        totals[(video, row["class"])].update(values)
                    evaluated += 1
                    if j == hi - 1:
                        break
            if evaluated:
                coverage[video] = evaluated
            if evaluated == count:
                with np.load(DESTINATION / "joint_nms" / f"{video}.npz", allow_pickle=False) as cache:
                    np.testing.assert_array_equal(total_matches, cache["counts"][idx])
            print(f"{video}: {evaluated}/{count} frames audited", flush=True)
        if not args.partial:
            assert sum(coverage.values()) == best["frames_scored"]
        write_examples(archive, examples)
    temp.replace(path)
    class_totals = defaultdict(Counter)
    for (_, cls), counts in totals.items():
        class_totals[cls].update(counts)
    write_csv(OUT / ("video_class_partial.csv" if args.partial else "video_class.csv"),
              ({"video": video, "class": cls, **counts} for (video, cls), counts in totals.items()))
    write_csv(OUT / ("unmatched_hotspots_partial.csv" if args.partial else "unmatched_hotspots.csv"),
              ({"video": video, "class": cls, "tile_x": int(x * 48), "tile_y": int(y * 48),
                "tile_pixels": 48, "frames_with_unmatched_fp": count}
               for (video, cls), bins in hotspots.items() for (x, y), count in bins.most_common(5)))
    save_json(OUT / ("partial_summary.json" if args.partial else "summary.json"), {
        "complete": not args.partial, "coverage": coverage, "config": cfg,
        "per_class": class_totals, "diagnostics": summarize_failure(counters),
    })


if __name__ == "__main__":
    main()

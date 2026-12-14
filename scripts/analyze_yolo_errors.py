"""Diagnose saved detections against the V268 ROI reference."""
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import evaluate_yolo_per_video as benchmark

NIGHT = {"hust_001", "neu_001", "huce_001"}
FOCUS = {"person", "motorcycle"}
OUT = benchmark.REPORT / "error_analysis"
INCLUDED_CLASSES = set(benchmark.CLASS_IDS)


def overlaps(refs, preds):
    a = np.array([d["xyxy"] for d in refs], dtype=float).reshape(-1, 4)
    b = np.array([d["xyxy"] for d in preds], dtype=float).reshape(-1, 4)
    wh = np.maximum(0, np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2]))
    inter = wh.prod(axis=2)
    union = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1) - inter
    return inter / np.maximum(union, 1e-12)


def write_csv(name, fields, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def save_example(model, video, frame, label, ref, pred):
    image = cv2.imread(str(benchmark.DATASET / "frames" / video / f"{frame:06}.jpg"))
    if image is None:
        raise RuntimeError(f"Missing image {video}:{frame}")
    for obj, color, source in ((ref, (55, 220, 55), "V268"), (pred, (0, 145, 255), "YOLO")):
        if obj is None:
            continue
        x1, y1, x2, y2 = map(round, obj["xyxy"])
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        suffix = f" {obj['conf']:.2f}" if source == "YOLO" else ""
        caption_y = max(46, y1 - 8) if source == "V268" else min(image.shape[0] - 8, y2 + 20)
        cv2.putText(image, f"{source} {obj['class']}{suffix}", (x1, caption_y), 0, .65, color, 2)
    cv2.rectangle(image, (0, 0), (image.shape[1], 35), (15, 15, 15), -1)
    cv2.putText(image, f"{model} | {video} | frame {frame} | {label}", (10, 25), 0, .7, (255, 255, 255), 2)
    name = f"{model}_{video}_{frame:06}_{label.replace(' ', '_')}.jpg"
    if not cv2.imwrite(str(OUT / "examples" / name), image):
        raise RuntimeError(f"Could not write {name}")
    return name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "examples").mkdir(exist_ok=True)
    videos = json.loads((benchmark.DATASET / "dataset_manifest.json").read_text(encoding="utf-8"))["videos_included"]
    baseline = {r["model"]: (r["tp"], r["fp"], r["fn"]) for r in json.loads((benchmark.REPORT / "metrics.json").read_text(encoding="utf-8"))}
    ref_counts, fp_counts, confusion, run_counts = Counter(), Counter(), Counter(), Counter()
    samples, long_runs = [], []
    sample_counts = Counter()
    for model in benchmark.MODEL_NAMES:
        tp = fp = fn = 0
        for video in videos:
            lighting = "night" if video in NIGHT else "day"
            active = {}

            def close_run(key):
                start, end = active.pop(key)
                length = end - start + 1
                bucket = "1" if length == 1 else "2-4" if length < 5 else "5-9" if length < 10 else "10-19" if length < 20 else "20+"
                run_counts[model, video, lighting, key[0], bucket] += 1
                if length >= 10:
                    long_runs.append((model, video, lighting, *key, start, end, length, length / 10))

            with (benchmark.DATASET / "labels/roi" / f"{video}.jsonl").open(encoding="utf-8") as refs_file, (benchmark.PREDICTIONS / model / f"{video}.jsonl").open(encoding="utf-8") as preds_file:
                for left, right in zip(refs_file, preds_file, strict=True):
                    left, right = json.loads(left), json.loads(right)
                    frame = left["frame_idx"]
                    if frame != right["frame_idx"] or video != right["video_id"]:
                        raise ValueError(f"Frame mismatch {model}/{video}/{frame}")
                    refs = [d for d in left["detections"] if d["class"] in INCLUDED_CLASSES]
                    preds = sorted((d for d in right["detections"] if d["class"] in INCLUDED_CLASSES), key=lambda d: d["conf"], reverse=True)
                    scores = overlaps(refs, preds)
                    ref_names = np.array([d["class"] for d in refs], dtype=str)
                    pred_names = np.array([d["class"] for d in preds], dtype=str)
                    same = ref_names[:, None] == pred_names
                    high = sum(d["conf"] >= .25 for d in preds)
                    matched = np.zeros(len(refs), bool)
                    used = np.zeros(high, bool)
                    for j in range(high):
                        if not refs:
                            break
                        column = np.where(same[:, j] & ~matched, scores[:, j], -1)
                        i = len(refs) - 1 - int(column[::-1].argmax())
                        if column[i] >= .5:
                            matched[i] = used[j] = True
                    tp += int(matched.sum())
                    fp += high - int(used.sum())
                    fn += len(refs) - int(matched.sum())
                    missed_tracks, hit_tracks = set(), set()

                    def example(label, ref, pred, iou):
                        obj = ref if ref is not None else pred
                        key = model, label, obj["class"]
                        if video == "neu_001" and obj["class"] in FOCUS and sample_counts[key] < 2:
                            name = save_example(model, video, frame, f"{label} {obj['class']}", ref, pred)
                            samples.append((model, video, frame, label, obj["class"], round(iou, 4), name))
                            sample_counts[key] += 1

                    for i, ref in enumerate(refs):
                        name = ref["class"]
                        x1, y1, x2, y2 = ref["xyxy"]
                        area = (x2 - x1) * (y2 - y1)
                        size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
                        if ref.get("track_id") is not None:
                            (hit_tracks if matched[i] else missed_tracks).add((name, ref["track_id"]))
                        kind = "matched"
                        if not matched[i]:
                            kind = "no saved match"
                            for label, indices, minimum in (
                                ("duplicate competition", np.flatnonzero(same[i, :high]), .5),
                                ("below confidence", high + np.flatnonzero(same[i, high:]), .5),
                                ("wrong class", np.flatnonzero(~same[i, :high]), .5),
                                ("localization", np.flatnonzero(same[i, :high]), .1),
                            ):
                                if len(indices):
                                    j = int(indices[scores[i, indices].argmax()])
                                    if scores[i, j] >= minimum:
                                        kind = label
                                        if kind == "wrong class":
                                            confusion[model, video, lighting, name, preds[j]["class"]] += 1
                                        example(kind, ref, preds[j], scores[i, j])
                                        break
                            if kind == "no saved match":
                                example(kind, ref, None, 0)
                        ref_counts[model, video, lighting, name, size, kind] += 1
                    for j in np.flatnonzero(~used):
                        same_scores = np.where(same[:, j], scores[:, j], -1)
                        kind = "no matching reference"
                        if len(refs):
                            i = int(same_scores.argmax())
                            if same_scores[i] >= .5 and matched[i]:
                                kind = "duplicate"
                                example(kind, refs[i], preds[j], same_scores[i])
                            elif np.where(~same[:, j], scores[:, j], -1).max() >= .5:
                                kind = "wrong class"
                            elif same_scores[i] >= .1:
                                kind = "localization"
                        fp_counts[model, video, lighting, preds[j]["class"], kind] += 1
                    missed_tracks -= hit_tracks
                    for key in active.keys() - missed_tracks:
                        close_run(key)
                    for key in missed_tracks:
                        if key in active and active[key][1] + 1 != frame:
                            close_run(key)
                        active[key] = (active.get(key, (frame, frame))[0], frame)
            for key in list(active):
                close_run(key)
            print(model, video, flush=True)
        if (tp, fp, fn) != baseline[model]:
            raise ValueError(f"Benchmark counts differ for {model}: {(tp, fp, fn)} vs {baseline[model]}")
    base = ["model", "video", "lighting", "class"]
    for name, fields, counts in (
        ("reference_errors.csv", base + ["size", "outcome"], ref_counts),
        ("unmatched_predictions.csv", base + ["outcome"], fp_counts),
        ("class_confusions.csv", base + ["predicted_class"], confusion),
        ("miss_run_counts.csv", base + ["run_frames"], run_counts),
    ):
        write_csv(name, fields + ["count"], [(*key, count) for key, count in sorted(counts.items())])
    write_csv("miss_runs_at_least_1s.csv", base + ["track_id", "start_frame", "end_frame", "frames", "seconds"], sorted(long_runs, key=lambda r: -r[-2]))
    write_csv("examples.csv", ["model", "video", "frame", "outcome", "class", "iou", "image"], samples)
    print(f"Saved {len(samples)} examples and {len(long_runs)} runs", flush=True)


if __name__ == "__main__":
    main()

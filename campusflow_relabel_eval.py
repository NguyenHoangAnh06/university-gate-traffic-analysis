"""Rescore CampusFlow checkpoints against the revised ROI annotations."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import zipfile

import numpy as np

from campusflow_m04_ablation import (
    ARCHIVE, BASE_SCORE, CLASSES, IOU_THRESHOLDS, ROOT,
    manifest_and_rois, read_json, save_json, saved, write_csv,
)
from campusflow_m04_ablation_score import (
    count_at_thresholds, label_arrays, match_classes, overlaps_xyxy, pred_arrays,
)
from p05.evaluation import AREA_RANGES, interpolated_ap, match_image


OUTPUTS = ROOT / "outputs"
DESTINATION = OUTPUTS / "campusflow_v268_relabel_eval"
RUNS = {
    **{model: OUTPUTS / "campusflow_v268_remaining_test" / model
       for model in ("m02", "m03", "m04")},
    "m05": OUTPUTS / "campusflow_v268_m05_test",
}
NAMES = {"m02": "SSD300", "m03": "RetinaNet", "m04": "FCOS", "m05": "Faster R-CNN"}
MATCH_IOU = 0.50


def labeled_predictions(archive, run, video, expected_frames):
    path = run / "predictions" / f"{video}.jsonl"
    with path.open("rb") as predictions:
        labels = saved.json_lines(archive, f"labels/roi/{video}.jsonl")
        count = 0
        for count, (raw, label) in enumerate(zip(predictions, labels, strict=True), 1):
            pred = json.loads(raw)
            if (label["video_id"], label["frame_idx"], label["width"], label["height"]) != (
                video, count - 1, pred["width"], pred["height"]
            ) or pred["frame"] != count - 1:
                raise ValueError(f"Prediction and label mismatch at {video}/{count - 1}")
            yield pred, label
        if count != expected_frames:
            raise ValueError(f"{video}: expected {expected_frames} frames, read {count}")


def metrics(counts):
    tp, fp, fn = map(int, counts)
    return {
        "TP": tp, "FP": fp, "FN": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }


def class_and_micro(counts):
    by_class = {name: metrics(row) for name, row in zip(CLASSES, counts, strict=True)}
    return {**metrics(counts.sum(axis=0)), "macro_f1": float(np.mean(
        [row["f1"] for row in by_class.values()])), "by_class": by_class}


def ap_metrics(score_parts, class_parts, match_parts, gt_counts):
    scores = np.concatenate(score_parts)
    classes = np.concatenate(class_parts)
    matches = np.concatenate(match_parts, axis=1)
    matrix = []
    for cid, name in enumerate(CLASSES):
        is_class = classes == cid
        class_scores = scores[is_class]
        ap = [interpolated_ap(class_scores, hit[is_class], int(gt_counts[cid])) for hit in matches]
        if ap[0] is not None:
            matrix.append((name, ap))
    return {"mAP50": float(np.mean([ap[0] for _, ap in matrix])),
            "mAP50_95": float(np.mean([ap for _, ap in matrix])),
            "AP_by_class": {name: float(np.mean(ap)) for name, ap in matrix}}


def verify_frame(pred, label, polygons, counts):
    from campusflow_m04_ablation import CLASS_MAP

    record, _ = saved.prepare(pred, label, polygons, CLASS_MAP)
    reference = []
    for cls in record["classes"]:
        score, match, gt_count = match_image(cls, MATCH_IOU, AREA_RANGES[0])
        above = score >= BASE_SCORE
        tp = int((above & (match == 1)).sum())
        reference.append((tp, int((above & (match == 0)).sum()), gt_count - tp))
    np.testing.assert_array_equal(counts, reference)


def score_model(model, manifest_hash):
    run = RUNS[model]
    previous = read_json(run / "metrics.json")
    if previous["protocol"] != saved.PROTOCOL:
        raise ValueError(f"{model}: previous inference protocol differs")
    output = DESTINATION / f"{model}_baseline.json"
    if output.exists():
        existing = read_json(output)
        if (existing["labels_sha256"], existing["checkpoint_sha256"]) == (
            manifest_hash, previous["checkpoint_sha256"]
        ):
            return existing
    by_video = {}
    complete_counts = np.zeros((len(CLASSES), 3), dtype=np.int64)
    score_parts, class_parts, match_parts = [], [], []
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest, polygons = manifest_and_rois(archive)
        assert manifest["labels_archive_sha256"] == manifest_hash
        for video in sorted(manifest["videos_included"]):
            stats = manifest["per_video"][video]
            counts = np.zeros_like(complete_counts)
            for pred, label in labeled_predictions(archive, run, video, stats["frames"]):
                current_roi = polygons[video](pred["frame"])
                boxes, scores, classes, _ = pred_arrays(pred, current_roi)
                gt, gt_classes, _ = label_arrays(label)
                overlaps = overlaps_xyxy(boxes, gt)
                matches = match_classes(overlaps, classes, gt_classes, IOU_THRESHOLDS)
                frame_counts = count_at_thresholds(scores, classes, matches[:1], gt_classes, [BASE_SCORE])[0]
                if pred["frame"] in (0, 50, stats["frames"] - 1):
                    verify_frame(pred, label, current_roi, frame_counts)
                counts += frame_counts
                score_parts.append(scores)
                class_parts.append(classes)
                match_parts.append(matches >= 0)
            complete_counts += counts
            by_video[video] = {"frames": stats["frames"], **class_and_micro(counts)}
            print(f"{model.upper()} {video}: {stats['frames']} frames", flush=True)
        gt_counts = complete_counts[:, 0] + complete_counts[:, 2]
        result = {
            "model": model, "architecture": NAMES[model], "frames": manifest["frames_total"],
            "labels_sha256": manifest_hash, "checkpoint_sha256": previous["checkpoint_sha256"],
            "protocol": {**saved.PROTOCOL, "evaluation_iou": MATCH_IOU},
            **class_and_micro(complete_counts),
            **ap_metrics(score_parts, class_parts, match_parts, gt_counts),
            "per_video": by_video,
        }
    save_json(output, result)
    return result


def baseline():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest, _ = manifest_and_rois(archive)
    manifest_hash = manifest["labels_archive_sha256"]
    with ProcessPoolExecutor(max_workers=len(RUNS)) as pool:
        tasks = [pool.submit(score_model, model, manifest_hash) for model in RUNS]
        rows = [task.result() for task in as_completed(tasks)]
    rows.sort(key=lambda row: (-row["f1"], -row["mAP50_95"], row["model"]))
    previous = [read_json(RUNS[row["model"]] / "metrics.json") for row in rows]
    summaries = []
    fields = ("model", "architecture", "frames", "TP", "FP", "FN", "precision", "recall",
              "f1", "macro_f1", "mAP50", "mAP50_95", "checkpoint_sha256")
    for rank, (row, old) in enumerate(zip(rows, previous, strict=True), 1):
        old_f1 = 2 * old["all_frames"]["TP"] / (
            2 * old["all_frames"]["TP"] + old["all_frames"]["FP"] + old["all_frames"]["FN"]
        )
        summaries.append({"rank": rank, **{key: row[key] for key in fields},
                          "previous_f1": old_f1, "f1_delta": row["f1"] - old_f1})
    write_csv(DESTINATION / "baseline.csv", summaries)
    report = {"labels_sha256": manifest_hash, "protocol": rows[0]["protocol"],
              "winner": rows[0]["model"], "models": summaries}
    save_json(DESTINATION / "baseline.json", report)
    print(f"Baseline winner: {report['winner'].upper()} (micro F1 = {rows[0]['f1']:.6f})", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["baseline"])
    parser.parse_args()
    baseline()


if __name__ == "__main__":
    main()

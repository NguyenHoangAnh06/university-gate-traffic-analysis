"""Score untouched TorchVision detectors on the CampusFlow V268 draft ROIs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
from torchvision.models import detection

from campusflow_m04_ablation import (
    ARCHIVE, CLASSES, IOU_THRESHOLDS, image_array, interpolated_ap, manifest_and_rois, save_json, saved,
)
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy


OUT = ARCHIVE.parent / "outputs/campusflow_v268_coco_baselines_iou50_ap"
CONFIDENCE = 0.25
EVAL_IOU = 0.50
AP_SCORE_FLOOR = 0.001
NMS_IOU = 0.70
MAX_DETECTIONS = 500
TOPK = 1000
AP_THRESHOLDS = np.asarray(IOU_THRESHOLDS)
AP_DTYPE = np.dtype([("score", np.float32), ("label", np.int8), ("matched", np.bool_, len(AP_THRESHOLDS))])
MODELS = {
    "M02": (detection.ssd300_vgg16, detection.SSD300_VGG16_Weights.COCO_V1),
    "M03": (detection.retinanet_resnet50_fpn, detection.RetinaNet_ResNet50_FPN_Weights.COCO_V1),
    "M04": (detection.fcos_resnet50_fpn, detection.FCOS_ResNet50_FPN_Weights.COCO_V1),
    "M05": (detection.fasterrcnn_resnet50_fpn, detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1),
}
MODEL_NAMES = {
    "M02": "SSD300 VGG16",
    "M03": "RetinaNet ResNet-50-FPN",
    "M04": "FCOS ResNet-50-FPN",
    "M05": "Faster R-CNN ResNet-50-FPN",
}


def load_model(model_id):
    build, weights = MODELS[model_id]
    if model_id == "M05":
        options = dict(box_score_thresh=AP_SCORE_FLOOR, box_nms_thresh=NMS_IOU,
                       box_detections_per_img=MAX_DETECTIONS, rpn_post_nms_top_n_test=TOPK)
    else:
        options = dict(score_thresh=AP_SCORE_FLOOR, nms_thresh=NMS_IOU,
                       detections_per_img=MAX_DETECTIONS, topk_candidates=TOPK)
    model = build(weights=weights, **options).eval().cuda()
    names = weights.meta["categories"]
    labels = dict(zip((names.index(name) for name in ("person", *CLASSES[1:])), range(len(CLASSES))))
    filename = weights.url.rsplit("/", 1)[-1]
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / filename
    with checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if not digest.startswith(checkpoint.stem.rsplit("-", 1)[1]):
        raise ValueError(f"Invalid TorchVision checkpoint {checkpoint}")
    return model, labels, dict(model=build.__name__, weights_url=weights.url, sha256=digest)


def evaluate_frame(output, label, roi, mapping):
    boxes = output["boxes"].cpu().numpy()
    scores = output["scores"].cpu().numpy()
    ids = output["labels"].cpu().tolist()
    classes = np.asarray([mapping.get(label_id, -1) for label_id in ids])
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError(f"Non-finite predictions for {label['video_id']}/{label['frame_idx']}")
    keep = (classes >= 0) & saved.in_roi(boxes, roi)
    indices = np.flatnonzero(keep)
    order = indices[np.argsort(-scores[indices], kind="stable")]
    truth, truth_classes, _ = label_arrays(label)
    ap = np.empty(len(order), dtype=AP_DTYPE)
    ap["score"] = scores[order]
    ap["label"] = classes[order]
    counts = []
    for cls in range(len(CLASSES)):
        selected = ap["label"] == cls
        predicted = boxes[order[selected]]
        expected = truth[truth_classes == cls]
        overlap = overlaps_xyxy(predicted, expected)
        matched = match_indices(overlap, AP_THRESHOLDS).T >= 0
        ap["matched"][selected] = matched
        above = ap["score"][selected] >= CONFIDENCE
        tp = int(np.count_nonzero(above & matched[:, 0]))
        counts.append((tp, int(above.sum()) - tp, len(expected) - tp))
    return np.asarray(counts, dtype=np.int64), ap


def average_precision(predictions, counts):
    ground_truth = counts[:, 0] + counts[:, 2]
    tables = []
    for cls, total in enumerate(ground_truth):
        if total == 0:
            continue
        rows = predictions[predictions["label"] == cls]
        tables.append([interpolated_ap(rows["score"], matched, total) for matched in rows["matched"].T])
    table = np.asarray(tables)
    return dict(mAP50=float(table[:, 0].mean()), mAP50_95=float(table.mean()))


def benchmark(model, model_id, archive, paths, batch_size):
    # Time the same 12 evenly spaced frames per video at the operating cutoff.
    selected = [frames[index] for frames in paths.values()
                for index in np.linspace(0, len(frames) - 1, 12, dtype=int)]
    head = model.roi_heads if model_id == "M05" else model
    head.score_thresh = float(np.nextafter(np.float32(CONFIDENCE), np.float32(0)))
    try:
        seconds = 0.0
        for pos in range(0, len(selected), batch_size):
            images = [image_array(archive, path).cuda().float().div_(255)
                      for path in selected[pos:pos + batch_size]]
            torch.cuda.synchronize()
            start = time.perf_counter()
            model(images)
            torch.cuda.synchronize()
            if pos:
                seconds += time.perf_counter() - start
        frames = len(selected) - batch_size
        return dict(fps=frames / seconds, benchmark_frames=frames, benchmark_seconds=seconds)
    finally:
        head.score_thresh = AP_SCORE_FLOOR


def metrics(counts):
    tp, fp, fn = map(int, counts)
    return dict(TP=tp, FP=fp, FN=fn, precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else 0.0,
                F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)


def summarize(counts):
    by_class = {name: metrics(row) for name, row in zip(CLASSES, counts, strict=True)}
    return dict(**metrics(counts.sum(axis=0)), by_class=by_class)


def metric_row(label, scores, *, overall=False):
    keys = ("precision", "recall", "F1", "mAP50", "mAP50_95") if overall else ("precision", "recall", "F1")
    rates = [f"{100 * scores[key]:.2f}%".replace(".", ",") for key in keys]
    if overall:
        rates.append(f"{scores['fps']:.2f}".replace(".", ","))
    return "| " + " | ".join((label, *rates)) + " |"


def write_report(directory=OUT):
    rows = [
        "# Baseline CampusFlow V268",
        "",
        "Confidence ≥ 0,25 · Evaluation IoU ≥ 0,50 · NMS IoU 0,70.",
        "",
        "Bốn mô hình dùng trọng số TorchVision COCO_V1. Tập chấm gồm 21.927 khung hình từ 11 video "
        "CampusFlow V268 với nhãn tham chiếu bản nháp và ROI gốc. Precision, Recall và F1 toàn tập "
        "được tính từ tổng TP, FP và FN của 5 lớp. Chọn mô hình theo Micro F1 toàn tập trước khi làm tròn.",
        "",
        "mAP dùng nội suy 101 điểm, điểm detector từ ngưỡng 0,001 và tối đa 500 hộp sau NMS mỗi ảnh. "
        "Tốc độ đo trên cùng mẫu 12 ảnh lấy đều từ mỗi video, dùng confidence 0,25, batch 2 và bỏ batch đầu để làm nóng. "
        "Thời gian đo gồm resize trong mô hình, forward và NMS, bỏ thời gian đọc ảnh, chuyển ảnh lên GPU và chấm điểm.",
        "",
        "| Mô hình | Precision | Recall | F1 | mAP50 | mAP50:95 | Ảnh/giây |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    results = {}
    expected_gt = None
    for model_id, name in MODEL_NAMES.items():
        path = directory / model_id / f"{model_id}_metrics.json"
        if not path.exists():
            rows.append(f"| {model_id} {name} · đang chờ kết quả | — | — | — | — | — | — |")
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        protocol = result["protocol"]
        assert result["frames"] == 21927 and result["videos"] == 11
        assert (protocol["confidence"], protocol["evaluation_iou"], protocol["nms_iou"]) == (
            CONFIDENCE, EVAL_IOU, NMS_IOU)
        gt = {name: scores["TP"] + scores["FN"] for name, scores in result["by_class"].items()}
        if expected_gt is not None and expected_gt != gt:
            raise ValueError(f"GT totals differ for {model_id}")
        expected_gt = gt
        results[model_id] = result
        rows.append(metric_row(f"[{model_id} {name}]({model_id}/{path.name})", result, overall=True))
    if len(results) == len(MODELS):
        best = max(results, key=lambda model_id: results[model_id]["F1"])
        winner = results[best]
        tied = [model_id for model_id, result in results.items() if result["F1"] == winner["F1"]]
        rows.extend(["", f"## {best} {MODEL_NAMES[best]} có F1 cao nhất", ""])
        if len(tied) > 1:
            rows.extend([f"Các mô hình đồng hạng gồm {', '.join(tied)}. "
                         f"Bảng chi tiết dùng {best} theo thứ tự ID.", ""])
        rows.extend(["### Theo video", "", "| Video | Precision | Recall | F1 |",
                     "|---|---:|---:|---:|"])
        rows.extend(metric_row(video, scores) for video, scores in winner["per_video"].items())
        rows.extend(["", "### Theo nhãn", "", "| Nhãn | Precision | Recall | F1 |",
                     "|---|---:|---:|---:|"])
        rows.extend(metric_row(label, winner["by_class"][label]) for label in CLASSES)
    else:
        rows.extend(["", "Bảng theo video và theo nhãn sẽ xuất hiện sau khi có đủ điểm của bốn mô hình."])
    path = directory / "experiment_report.md"
    temporary = path.with_suffix(".part")
    temporary.write_text("\n".join(rows) + "\n", encoding="utf-8")
    temporary.replace(path)


@torch.inference_mode()
def run_model(model_id, batch_size, probe):
    model, mapping, source = load_model(model_id)
    directory = OUT / ("probe" if probe else model_id)
    directory.mkdir(parents=True, exist_ok=True)
    protocol = dict(**source, confidence=CONFIDENCE, evaluation_iou=EVAL_IOU,
                    nms_iou=NMS_IOU, max_detections=MAX_DETECTIONS, topk=TOPK,
                    ap_score_floor=AP_SCORE_FLOOR, ap_iou=AP_THRESHOLDS.tolist(),
                    batch=batch_size, precision="FP32 with TF32 permitted", torch=torch.__version__)
    with zipfile.ZipFile(ARCHIVE) as archive, ThreadPoolExecutor(max_workers=2) as pool:
        manifest, roi = manifest_and_rois(archive)
        videos = sorted(manifest["videos_included"])
        paths = {video: [] for video in videos}
        for path in sorted(archive.namelist()):
            if path.startswith("final_v268/frames/") and path.endswith(".jpg"):
                paths[path.split("/")[-2]].append(path)
        assert len(videos) == 11 and sum(map(len, paths.values())) == manifest["frames_total"] == 21927
        if probe:
            videos = videos[:1]
        speed = {} if probe else benchmark(model, model_id, archive, paths, batch_size)
        per_video = {}
        score_rows = []
        all_counts = np.zeros((len(CLASSES), 3), dtype=np.int64)
        start = time.perf_counter()
        for video in videos:
            frames = paths[video][:probe] if probe else paths[video]
            target = directory / f"{model_id}_{video}.npz"
            if not probe and target.exists():
                with np.load(target, allow_pickle=False) as completed:
                    if json.loads(completed["protocol"].item()) != protocol or completed["frames"].item() != len(frames):
                        raise ValueError(f"Incompatible completed video {target}")
                    counts = completed["counts"]
                    ap = completed["ap"]
            else:
                counts = np.zeros_like(all_counts)
                frame_scores = []
                labels = saved.json_lines(archive, f"labels/roi/{video}.jsonl")
                pending = [pool.submit(image_array, archive, p) for p in frames[:batch_size]]
                for pos in range(0, len(frames), batch_size):
                    loaded = [future.result() for future in pending]
                    end = pos + len(loaded)
                    pending = [pool.submit(image_array, archive, p) for p in frames[end:end + batch_size]]
                    images = [image.cuda().float().div_(255) for image in loaded]
                    for index, image, output in zip(range(pos, end), images, model(images), strict=True):
                        label = next(labels)
                        if ((video, index, image.shape[-1], image.shape[-2]) !=
                                (label["video_id"], label["frame_idx"], label["width"], label["height"])
                                or int(Path(frames[index]).stem) != index):
                            raise ValueError(f"Misaligned frame {video}/{index}")
                        frame_counts, frame_ap = evaluate_frame(output, label, roi[video](index), mapping)
                        counts += frame_counts
                        frame_scores.append(frame_ap)
                    if end % 400 == 0:
                        print(f"{model_id} {video} {end}/{len(frames)}", flush=True)
                if not probe and (next(labels, None) is not None or manifest["per_video"][video]["frames"] != len(frames)):
                    raise ValueError(f"Incomplete video {video}")
                ap = np.concatenate(frame_scores)
                temporary = target.with_suffix(".part")
                with temporary.open("wb") as file:
                    np.savez(file, protocol=json.dumps(protocol), frames=len(frames), counts=counts, ap=ap)
                temporary.replace(target)
            score_rows.append(ap)
            all_counts += counts
            per_video[video] = dict(frames=len(frames), **summarize(counts))
            print(f"{model_id} {video} {len(frames)} frames | {time.perf_counter() - start:.1f}s elapsed", flush=True)
    result = dict(protocol=protocol, dataset=manifest["dataset"], label_state=manifest["label_state"],
                  frames=sum(row["frames"] for row in per_video.values()), videos=len(per_video),
                  **summarize(all_counts), **average_precision(np.concatenate(score_rows), all_counts),
                  **speed, per_video=per_video)
    save_json(directory / f"{model_id}_metrics.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--probe", type=int)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        OUT.mkdir(parents=True, exist_ok=True)
        write_report()
        return
    if not 1 <= args.batch <= 12 or (args.probe is not None and args.probe < 1):
        parser.error("batch size must be between 1 and 12 and probe size must be positive")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if not args.probe:
        OUT.mkdir(parents=True, exist_ok=True)
        write_report()
    for model_id in args.models:
        print(f"Starting {model_id}", flush=True)
        run_model(model_id, args.batch, args.probe)
        if not args.probe:
            write_report()


if __name__ == "__main__":
    main()

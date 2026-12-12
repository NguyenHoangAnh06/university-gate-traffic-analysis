"""Reproduce and ablate the CampusFlow V268 M04 detector without retraining."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "outputs/campusflow_v268_remaining_test/m04"
OUT = ROOT / "outputs/campusflow_v268_m04_ablation"
WEIGHTS = ROOT / "outputs/fcos_resnet50_fpn-amp-recovery/best.pt"
ARCHIVE = ROOT / "labeled_data.zip"
sys.path.insert(0, str(ROOT / "outputs/campusflow_v268_m05_test"))
import compute_metrics as saved
from run_inference import image_array
from p05.evaluation import AREA_RANGES, IOU_THRESHOLDS, interpolated_ap, iou, match_image

CLASSES = saved.CLASSES
CLASS_MAP = dict(zip(("person", *CLASSES[1:]), range(len(CLASSES))))
KEY = "by_class_at_score_0_25_iou_0_50"
CONFIDENCE = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70)
NMS = (0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70)
EVAL_IOU = (0.10, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 0.90)
BASE_NMS = saved.PROTOCOL["nms_threshold"]
BASE_SCORE = saved.PROTOCOL["operating_score"]
MAX_DETECTIONS = saved.PROTOCOL["max_detections"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    temp.replace(path)


def manifest_and_rois(archive):
    manifest = json.loads(archive.read("final_v268/dataset_manifest.json"))
    configs = json.loads(archive.read("final_v268/roi_config.json"))["videos"]
    return manifest, {video: saved.roi_segments(config) for video, config in configs.items()}


def saved_predictions(video):
    return saved.prediction_lines(RUN / "predictions" / f"{video}.jsonl", None)


def rows_for_video(archive, video):
    labels = saved.json_lines(archive, f"labels/roi/{video}.jsonl")
    for index, (pred, label) in enumerate(zip(saved_predictions(video), labels, strict=True)):
        if pred["frame"] != index or label["frame_idx"] != index or label["video_id"] != video:
            raise ValueError(f"Misaligned frame {video}/{index}")
        yield pred, label


def original_counts(pred, label, polygons):
    record, _ = saved.prepare(pred, label, polygons, CLASS_MAP)
    counts = []
    for cls in record["classes"]:
        scores, status, gt = match_image(cls, 0.50, AREA_RANGES[0])
        active = scores >= BASE_SCORE
        tp = int((active & (status == 1)).sum())
        counts.append((tp, int((active & (status == 0)).sum()), gt - tp))
    return np.asarray(counts, dtype=np.int64)


def verify_counts(counts, reference, scope):
    expected = [[reference[KEY][name][metric] for metric in ("TP", "FP", "FN")] for name in CLASSES]
    if not np.array_equal(counts, expected):
        raise ValueError(f"Baseline differs at {scope}: actual {counts.tolist()} vs {expected}")


def pilot():
    archived = read_json(RUN / "metrics.json")
    if archived["protocol"] != saved.PROTOCOL:
        raise ValueError("Protocol differs from original metrics.json")
    with WEIGHTS.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != archived["checkpoint_sha256"] or digest != read_json(WEIGHTS.parent / "resume_summary.json")["best_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    video = "huce_002"
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest, rois = manifest_and_rois(archive)
        known = archived["all_frames"]
        if (len(manifest["videos_included"]), manifest["frames_total"], known["images"]) != (11, 21927, 21927):
            raise ValueError("Unexpected dataset size")
        if [known[k] for k in ("TP", "FP", "FN")] != [737555, 1385905, 409259]:
            raise ValueError("Stored baseline differs from requested baseline")
        total = np.zeros((len(CLASSES), 3), dtype=np.int64)
        for pred, label in rows_for_video(archive, video):
            frame = label["frame_idx"]
            counts = original_counts(pred, label, rois[video](frame))
            if frame == 50:
                frame_50 = counts[0].tolist()
                print("Pilot huce_002/000050 pedestrian:", frame_50, flush=True)
                if frame_50 != [31, 67, 18]:
                    raise ValueError("Requested frame check differs from original evaluator")
            total += counts
        verify_counts(total, archived["per_video"][video], video)
    result = dict(checkpoint_sha256=digest, protocol=saved.PROTOCOL, evaluation_iou=0.50,
                  expected_full={k: known[k] for k in ("TP", "FP", "FN", "precision", "recall", "mAP50_95", "images")},
                  pilot={"video":video, "frames":archived["per_video"][video]["images"],
                         "frame_000050_pedestrian":dict(zip(("TP","FP","FN"),frame_50)),
                         "by_class":dict(zip(CLASSES,total.tolist())), "exact_match":True})
    save_json(OUT / "baseline_verification.json", result)
    print("Pilot video baseline reconciled", flush=True)


def load_checkpoint():
    import torch
    from kaggle_baselines.models import make_model

    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    with WEIGHTS.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != read_json(RUN / "metrics.json")["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {WEIGHTS}")
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    identity = checkpoint["identity"]
    assert checkpoint["progress"]["epoch"] == 5 and identity["model"] == "fcos_resnet50_fpn"
    assert identity["protocol"] == saved.PROTOCOL
    model = make_model(identity["model"], identity["config"], pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.cuda().eval(), identity["config"]


@contextmanager
def capture_nms(thresholds):
    """Reuse torchvision postprocess verbatim through its pre-NMS call site."""
    import torch
    from torchvision.ops import boxes as box_ops

    original = box_ops.batched_nms
    calls = []

    def record(boxes, scores, labels, threshold):
        assert threshold == BASE_NMS
        measured = {}
        for value in thresholds:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            kept = original(boxes, scores, labels, value)
            end.record()
            measured[value] = (kept, start, end)
        calls.append((boxes, scores, labels, measured))
        return measured[threshold][0]

    box_ops.batched_nms = record
    try:
        yield calls
    finally:
        box_ops.batched_nms = original


def run_batches(model, image_batch, thresholds):
    import torch
    from torchvision.models.detection.transform import resize_boxes
    from time import perf_counter

    with torch.inference_mode():
        originals = [tuple(image.shape[-2:]) for image in image_batch]
        images, _ = model.transform(image_batch, None)
        features = list(model.backbone(images.tensors).values())
        outputs = model.head(features)
        anchors = model.anchor_generator(images, features)
        sizes = [feature.shape[-2] * feature.shape[-1] for feature in features]
        outputs = {name: list(value.split(sizes, dim=1)) for name, value in outputs.items()}
        anchors = [list(value.split(sizes)) for value in anchors]
        shared_start, shared_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        # Measure CPU enqueue plus synchronized wall time for the complete batched sweep.
        started = perf_counter()
        shared_start.record()
        with capture_nms(thresholds) as calls:
            original_stock = model.postprocess_detections(outputs, anchors, images.image_sizes)
        shared_end.record()
        stock = model.transform.postprocess(original_stock, images.image_sizes, originals)
        cpu_stock = [{key: value.cpu().numpy() for key, value in row.items()} for row in stock]
        wall_ms = (perf_counter() - started) * 1000
        elapsed_nms = {value: 0.0 for value in thresholds}
        results = []
        for idx, (boxes, scores, labels, measured) in enumerate(calls):
            original_boxes = resize_boxes(boxes, images.image_sizes[idx], originals[idx])
            after = {value: len(entry[0]) for value, entry in measured.items()}
            index_sets = {value: entry[0][:MAX_DETECTIONS] for value, entry in measured.items()}
            count = sum(len(indices) for indices in index_sets.values())
            selected = torch.cat(list(index_sets.values()))
            boxes_out = original_boxes[selected].cpu().numpy()
            scores_out = scores[selected].cpu().numpy()
            labels_out = labels[selected].cpu().numpy()
            assert len(boxes_out) == count
            cursor, rows = 0, {}
            for value, indices in index_sets.items():
                end = cursor + len(indices)
                rows[value] = (boxes_out[cursor:end], scores_out[cursor:end], labels_out[cursor:end])
                cursor = end
                _, t0, t1 = measured[value]
                elapsed_nms[value] += t0.elapsed_time(t1)
            for key, ours in zip(("boxes","scores","labels"), rows[BASE_NMS], strict=True):
                if not np.array_equal(cpu_stock[idx][key], ours):
                    raise ValueError(f"Captured and stock paths differ after resize: {key}")
            results.append((len(boxes), after, rows))
        shared_ms = max(0.0, shared_start.elapsed_time(shared_end) - sum(elapsed_nms.values()))
    return results, elapsed_nms, shared_ms, wall_ms


def store_video(path, frames, boxes, scores, classes, offsets, timings, sizes):
    temp = path.with_suffix(".part")
    with temp.open("wb") as file:
        np.savez(file, frames=np.asarray(frames), boxes=np.concatenate(boxes), scores=np.concatenate(scores),
                 classes=np.concatenate(classes).astype(np.int8), offsets=np.asarray(offsets),
                 timing=np.asarray(timings), sizes=np.asarray(sizes), thresholds=np.asarray(NMS))
    temp.replace(path)


def infer():
    import torch
    import torchvision

    verification = read_json(OUT / "baseline_verification.json")
    assert verification["pilot"]["exact_match"]
    cache = OUT / "nms_cache"
    cache.mkdir(exist_ok=True)
    model, config = load_checkpoint()
    print(f"Inference using {torch.__version__}, {torchvision.__version__}, {torch.cuda.get_device_name()}", flush=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest, rois = manifest_and_rois(archive)
        videos = ["huce_002", *sorted(set(manifest["videos_included"]) - {"huce_002"})]
        video = videos[0]
        # Match original batch-4 alignment and check both candidates and operating point on the clip.
        if "inference_pilot" not in verification:
            refs = itertools.islice(rows_for_video(archive, video), 120)
            exact, max_abs_boxes, max_abs_scores = 0, 0.0, 0.0
            for start in range(0, 120, 4):
                imgs = [image_array(archive, f"final_v268/frames/{video}/{i:06d}.jpg").cuda().float().div_(255)
                        for i in range(start, start+4)]
                result, _, _, _ = run_batches(model, imgs, NMS)
                for (_, _, rows), (pred, label) in zip(result, itertools.islice(refs, 4), strict=True):
                    boxes, scores, labels = rows[BASE_NMS]
                    observed = dict(frame=pred["frame"], width=pred["width"], height=pred["height"],
                                    boxes=boxes.tolist(), scores=scores.tolist(), labels=labels.tolist())
                    if not np.array_equal(original_counts(pred, label, rois[video](pred["frame"])),
                                          original_counts(observed, label, rois[video](pred["frame"]))):
                        raise ValueError(f"Inference pilot operating counts differ at {video}/{pred['frame']}")
                    if np.array_equal(labels, pred["labels"]) and np.shape(boxes) == np.shape(pred["boxes"]):
                        max_abs_boxes = max(max_abs_boxes, float(np.max(np.abs(boxes - pred["boxes"]), initial=0)))
                        max_abs_scores = max(max_abs_scores, float(np.max(np.abs(scores - pred["scores"]), initial=0)))
                        exact += int(np.array_equal(boxes, pred["boxes"]) and np.array_equal(scores, pred["scores"]))
            verification["inference_pilot"] = dict(frames=120, operating_counts_exact=True,
                predictions_bit_exact_frames=exact, max_abs_box_delta_when_shapes_and_labels_match=max_abs_boxes,
                max_abs_score_delta_when_shapes_and_labels_match=max_abs_scores, batch=4,
                torch=torch.__version__, torchvision=torchvision.__version__,
                min_size=config["min_size"], max_size=config["max_size"])
            save_json(OUT / "inference_pilot.json", verification["inference_pilot"])
            print("GPU pilot: 120 frames reproduce baseline counts", flush=True)
        boot = time.perf_counter()
        for video in videos:
            path = cache / f"{video}.npz"
            length = manifest["per_video"][video]["frames"]
            if path.exists():
                with np.load(path) as existing:
                    assert np.array_equal(existing["frames"], np.arange(length)) and np.array_equal(existing["thresholds"], NMS)
                continue
            all_boxes, all_scores, all_classes = [], [], []
            offsets, timings, sizes = [0], [], []
            for start in range(0, length, 4):
                imgs = [image_array(archive, f"final_v268/frames/{video}/{i:06d}.jpg").cuda().float().div_(255)
                        for i in range(start, min(start+4, length))]
                result, elapsed, shared, wall = run_batches(model, imgs, NMS)
                timings.append([*(elapsed[value] for value in NMS), shared, wall])
                for before, after, outputs in result:
                    sizes.append([before, *(after[value] for value in NMS)])
                    for value in NMS:
                        boxes, scores, classes = outputs[value]
                        all_boxes.append(boxes)
                        all_scores.append(scores)
                        all_classes.append(classes)
                        offsets.append(offsets[-1] + len(scores))
                if (start + len(result)) % 200 == 0 or start + len(result) == length:
                    print(f"{video} {start+len(result)}/{length} | {time.perf_counter()-boot:.1f}s", flush=True)
            store_video(path, range(length), all_boxes, all_scores, all_classes, offsets, timings, sizes)
            print(f"Complete inference cache {path.name}", flush=True)


def main():
    parser = ArgumentParser()
    parser.add_argument("phase", choices=["pilot","infer"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"pilot":pilot,"infer":infer}[args.phase]()


if __name__ == "__main__":
    main()

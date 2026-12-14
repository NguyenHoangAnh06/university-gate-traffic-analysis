"""Mine training images, fine-tune the M05 RoI head, and evaluate revised CampusFlow."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import random
import time
import zipfile

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from campusflow_m04_ablation import ARCHIVE, CLASSES, image_array, manifest_and_rois, read_json, saved
from campusflow_m04_ablation_score import label_arrays, overlaps_xyxy
from campusflow_m05_class_thresholds import EVALUATION_IOUS, STOCK_NMS, predict, score
from campusflow_relabel_eval import DESTINATION, class_and_micro
from detection_data.dataset import annotation_record, detection_collate
from detection_data.sources import OUTPUT, sha256
from kaggle_baselines.data import ImageRoots, reader, release_files
from kaggle_baselines.models import prepare_batch
from kaggle_baselines.runtime import save, seed_everything, write_json
from kaggle_baselines.train import training_loss
from p05.evaluation import AREA_RANGES, image_record, interpolated_ap, match_image, union_ioa
from p05.pipeline import optimizer_and_schedule
import run_inference


OUT = DESTINATION / "truck_finetune"
LABELS = DESTINATION / "frame_audit/review_xe_tai/labels_truck_review.zip"
REVISED = LABELS.with_name("ket_qua_cham_lai.json")
SOURCES = ("bdd100k", "visdrone2019")
MODEL = "fasterrcnn_resnet50_fpn"
TRUCK = CLASSES.index("truck")
SEED = 42
MINED_SCORE = 0.25
THRESHOLDS = np.arange(5, 100) / 100
TRAIN_SIZE = 500
MIX_SIZE = 350
SCAN_SIZE = 450
HARD_SIZE = 120
VALIDATION_BDD_SIZE = 1500


def configure():
    torch.set_num_threads(2)
    seed_everything(SEED, torch.device("cuda"))
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    OUT.mkdir(parents=True, exist_ok=True)


def datasets():
    roots = ImageRoots.local()
    return {split: {source: reader(source, split, MODEL, OUTPUT, roots) for source in SOURCES}
            for split in ("train", "val")}


def take(rng, pool, count):
    return rng.sample(pool, min(count, len(pool)))


def sample_ids(dataset, indices):
    return [dataset.rows[i]["image_id"] for i in indices]


def membership_signature(data):
    return {f"{source}/{split}": sha256(OUTPUT / source / "manifests" / f"{split}.jsonl")
            for split, sets in data.items() for source in sets}


def sample_train(dataset, validation_hashes, rng):
    trucks, small, similar, no_truck, available = [], [], [], [], []
    with dataset.annotations.open("rb") as stream:
        for idx, row in enumerate(dataset.rows):
            if row["sha256"] in validation_hashes:
                continue
            available.append(idx)
            ann = annotation_record(stream, row)
            positives = ann["positive_annotations"]
            truck_boxes = [box["bbox_xyxy"] for box in positives if box["class_id"] == TRUCK]
            if truck_boxes:
                trucks.append(idx)
                if any(b[3] - b[1] <= 64 for b in truck_boxes):
                    small.append(idx)
            else:
                no_truck.append(idx)
                if any(box["class_id"] in (2, 3) for box in positives):
                    similar.append(idx)
    positive = take(rng, small, TRAIN_SIZE // 2)
    taken = set(positive)
    positive += take(rng, [i for i in trucks if i not in taken], TRAIN_SIZE - len(positive))
    scan = take(rng, similar, SCAN_SIZE * 2 // 3)
    taken = set(scan)
    scan += take(rng, [i for i in no_truck if i not in taken], SCAN_SIZE - len(scan))
    return {"truck_pool": len(trucks), "truck_small_pool": len(small),
            "train_truck": positive, "scan": scan, "available": available}


def stream_batches(dataset, indices, pool, batch=2):
    def submit(start):
        return [pool.submit(dataset.__getitem__, i) for i in indices[start:start + batch]]

    pending = submit(0)
    for start in range(0, len(indices), batch):
        samples = [task.result() for task in pending]
        pending = submit(start + len(samples))
        yield indices[start:start + len(samples)], samples


def other_boxes(annotation):
    return np.asarray([a["bbox_xyxy"] for key in ("other_annotations", "invalid_annotations")
                       for a in annotation[key] if a.get("bbox_xyxy")], dtype=np.float64).reshape(-1, 4)


def mine_image(output, sample):
    _, target, metadata = sample
    annotations = metadata["annotations"]
    selected = (output["labels"] == TRUCK + 1) & (output["scores"] >= MINED_SCORE)
    scores = output["scores"][selected].cpu().numpy()
    boxes = output["boxes"][selected].cpu().numpy().astype(np.float64)
    truth = target["boxes"].numpy().astype(np.float64)
    classes = target["labels"].numpy() - 1
    assert not np.any(classes == TRUCK)
    overlap = overlaps_xyxy(boxes, truth)
    vehicle_overlap = overlap[:, np.isin(classes, [2, 3])].max(axis=1, initial=0)
    all_overlap = overlap.max(axis=1, initial=0)
    extra = overlaps_xyxy(boxes, other_boxes(annotations)).max(axis=1, initial=0)
    ignore = np.asarray([a["bbox_xyxy"] for a in annotations["ignore_regions"]],
                        dtype=np.float64).reshape(-1, 4)
    for i in np.argsort(-scores, kind="stable"):
        if extra[i] >= 0.2 or (len(ignore) and union_ioa(boxes[i], ignore) >= 0.25):
            continue
        if vehicle_overlap[i] >= 0.5 or all_overlap[i] < 0.1:
            return {"score": float(scores[i]), "bbox_xyxy": boxes[i].tolist(),
                    "type": "car_or_bus_confusion" if vehicle_overlap[i] >= .5 else "background_candidate"}
    return None


@torch.inference_mode()
def prepare(data):
    path = OUT / "selection.json"
    signature = {"manifests": membership_signature(data), "parent_sha256": run_inference.EXPECTED_HASH,
                 "seed": SEED, "truck_per_source": TRAIN_SIZE, "replay_per_source": MIX_SIZE,
                 "mining_per_source": SCAN_SIZE, "hard_per_source": HARD_SIZE,
                 "validation_bdd_size": VALIDATION_BDD_SIZE}
    if path.exists():
        selection = read_json(path)
        assert selection["signature"] == signature
        return selection
    release_files(OUTPUT)
    rng = random.Random(SEED)
    sel = {"signature": signature, "sources": {}}
    val_hashes = {r["sha256"] for ds in data["val"].values() for r in ds.rows}
    model = run_inference.load_model()
    model.roi_heads.nms_thresh = STOCK_NMS
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for source in SOURCES:
            train, val = data["train"][source], data["val"][source]
            sample = sample_train(train, val_hashes, rng)
            hard = []
            for indices, samples in stream_batches(train, sample["scan"], pool):
                images = [item[0].cuda() for item in samples]
                for idx, result, item in zip(indices, model(images), samples, strict=True):
                    found = mine_image(result, item)
                    if found is not None:
                        hard.append({"index": idx, "image_id": train.rows[idx]["image_id"], **found})
            picked = []
            for kind in ("car_or_bus_confusion", "background_candidate"):
                matching = sorted((a for a in hard if a["type"] == kind), key=lambda row: -row["score"])
                picked.extend(matching[:HARD_SIZE // 2])
            seen = {row["index"] for row in picked}
            picked.extend(sorted((a for a in hard if a["index"] not in seen),
                                 key=lambda row: -row["score"])[:HARD_SIZE - len(picked)])
            chosen = set(sample["train_truck"]) | {r["index"] for r in picked}
            replay = take(rng, [i for i in sample["available"] if i not in chosen], MIX_SIZE)
            validation = (take(rng, list(range(len(val))), VALIDATION_BDD_SIZE)
                          if source == "bdd100k" else list(range(len(val))))
            validation = sorted(validation)
            sel["sources"][source] = {
                "truck_pool": sample["truck_pool"], "truck_small_pool": sample["truck_small_pool"],
                "truck_train": sample["train_truck"], "truck_train_ids": sample_ids(train, sample["train_truck"]),
                "mined_candidates": len(hard), "mined_scanned_images": len(sample["scan"]), "hard": picked,
                "replay": replay, "replay_ids": sample_ids(train, replay),
                "validation": validation, "validation_ids": sample_ids(val, validation),
            }
            print(f"{source}: mined {len(hard)} candidates from {len(sample['scan'])} train images; "
                  f"selected {len(picked)} in {time.perf_counter() - start:.1f}s", flush=True)
    write_json(path, sel)
    return sel


def train_subset(data, selection):
    subsets = []
    for name in SOURCES:
        source = selection["sources"][name]
        dataset = data["train"][name]
        indices = source["truck_train"] + [row["index"] for row in source["hard"]] + source["replay"]
        assert len(indices) == len(set(indices))
        all_ids = source["truck_train_ids"] + [row["image_id"] for row in source["hard"]] + source["replay_ids"]
        assert sample_ids(dataset, indices) == all_ids
        subsets.append(Subset(dataset, indices))
    return ConcatDataset(subsets)


def train(data, selection, *, probe=False):
    checkpoint = OUT / "candidate.pt"
    if checkpoint.exists() and not probe:
        return checkpoint
    data_train = train_subset(data, selection)
    model = run_inference.load_model()
    model.requires_grad_(False)
    model.roi_heads.box_head.requires_grad_(True)
    model.roi_heads.box_predictor.requires_grad_(True)
    model.train()
    model.backbone.eval()
    model.rpn.eval()
    config = {"learning_rate": .0005, "momentum": .9, "weight_decay": .0001,
              "warmup_updates": 30, "lr_min_factor": .1, "horizontal_flip": .5}
    batch_size, accum = 2, 2
    loader = DataLoader(data_train, shuffle=True, batch_size=batch_size, collate_fn=detection_collate,
                        generator=torch.Generator().manual_seed(SEED), num_workers=0)
    total = (len(loader) + accum - 1) // accum
    optimizer, scheduler = optimizer_and_schedule(model, config, total)
    optimizer.zero_grad(set_to_none=True)
    device = torch.device("cuda")
    samples = 0
    losses = []
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    started = time.perf_counter()
    for step, batch in enumerate(loader):
        loss = training_loss(model, MODEL, batch, config, device)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite RoI training loss at batch {step}")
        size = len(batch[0])
        group_start = (step // accum) * accum * batch_size
        group_size = min(accum * batch_size, len(data_train) - group_start)
        (loss * (size / group_size)).backward()
        samples += size
        losses.append(float(loss.detach()))
        if (step + 1) % accum == 0 or step + 1 == len(loader):
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 10.0,
                                          error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        if (step + 1) % 100 == 0 or step + 1 == len(loader) or (probe and step == 3):
            print(f"Train {samples}/{len(data_train)} images, loss {np.mean(losses[-100:]):.4f}, "
                  f"{time.perf_counter() - started:.1f}s", flush=True)
        if probe and step == 3:
            return None
    assert samples == len(data_train)
    save(checkpoint, {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                      "parent_sha256": run_inference.EXPECTED_HASH,
                      "selection_sha256": sha256(OUT / "selection.json"), "training_images": samples,
                      "trainable_parameters": trainable, "updates": total, "config": config,
                      "mean_loss": float(np.mean(losses))})
    return checkpoint


def load_candidate(checkpoint):
    model = run_inference.load_model()
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert payload["parent_sha256"] == run_inference.EXPECTED_HASH
    assert payload["selection_sha256"] == sha256(OUT / "selection.json")
    model.load_state_dict(payload["model"], strict=True)
    return model.eval()


def prior_test():
    before = read_json(REVISED)
    assert before["checkpoint_sha256"] == run_inference.EXPECTED_HASH
    return before


def val_rows(rows, item):
    _, target, metadata = item
    ignore = [box["bbox_xyxy"] for box in metadata["annotations"]["ignore_regions"]]
    pred = {"boxes": rows[:, :4], "scores": rows[:, 4], "labels": rows[:, 5].astype(np.int64)}
    record = image_record(pred, target["boxes"].numpy(), target["labels"].numpy() - 1, ignore, 500)
    return [match_image(prepared, .50, AREA_RANGES[0]) for prepared in record["classes"]]


def operating_point(parts, confidence):
    totals = []
    for (scores, labels, truth), conf in zip(parts, confidence, strict=True):
        active = scores >= conf
        tp = int(np.sum(active & (labels == 1)))
        fp = int(np.sum(active & (labels == 0)))
        totals.append((tp, fp, truth - tp))
    return class_and_micro(np.asarray(totals))


def merge_parts(frames):
    return [(np.concatenate([item[i][0] for item in frames]),
             np.concatenate([item[i][1] for item in frames]),
             sum(item[i][2] for item in frames)) for i in range(len(CLASSES))]


@torch.inference_mode()
def validate(data, selection, checkpoint, candidate):
    tag = "candidate" if candidate else "baseline"
    path = OUT / f"validation_{tag}.json"
    model_sha = sha256(checkpoint) if candidate else run_inference.EXPECTED_HASH
    selection_sha = sha256(OUT / "selection.json")
    if path.exists():
        existing = read_json(path)
        assert existing["checkpoint_sha256"] == model_sha and existing["selection_sha256"] == selection_sha
        return existing
    model = load_candidate(checkpoint) if candidate else run_inference.load_model()
    model.roi_heads.nms_thresh = STOCK_NMS
    config = [prior_test()["profiles"]["0.5"]["settings"][name] for name in CLASSES]
    low = [{**value, "confidence": .001} for value in config]
    confidence = [value["confidence"] for value in config]
    frames = []
    by_source = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for source in SOURCES:
            validation = selection["sources"][source]["validation"]
            dataset = data["val"][source]
            assert sample_ids(dataset, validation) == selection["sources"][source]["validation_ids"]
            group = []
            for _, samples in stream_batches(dataset, validation, pool):
                response = predict(model, [item[0].cuda() for item in samples], [low])
                for results, item in zip(response, samples, strict=True):
                    group.append(val_rows(results[0][0], item))
                if len(group) % 250 == 0 or len(group) == len(validation):
                    print(f"Validation {tag} {source}: {len(group)}/{len(validation)}", flush=True)
            source_parts = merge_parts(group)
            by_source[source] = {"frames": len(group), "fixed": operating_point(source_parts, confidence),
                                 "truck_AP50": interpolated_ap(*source_parts[TRUCK])}
            frames.extend(group)
    parts = merge_parts(frames)
    truck_scores = []
    for threshold in THRESHOLDS:
        updated = list(confidence)
        updated[TRUCK] = float(threshold)
        truck_scores.append((float(threshold), operating_point(parts, updated)))
    threshold, calibrated = max(truck_scores,
                                key=lambda row: (row[1]["by_class"]["truck"]["f1"], row[1]["by_class"]["truck"]["recall"]))
    result = {"frames": len(frames), "checkpoint_sha256": model_sha, "selection_sha256": selection_sha,
              "truck_AP50": interpolated_ap(*parts[TRUCK]), "by_source": by_source,
              "fixed": operating_point(parts, confidence), "truck_confidence_from_validation": threshold,
              "calibrated": calibrated}
    write_json(path, result)
    print(f"Validation {tag} truck AP50 {result['truck_AP50']:.6f}, "
          f"best F1 {calibrated['by_class']['truck']['f1']:.6f} at {threshold:.2f}", flush=True)
    return result


@torch.inference_mode()
def evaluate_campusflow(checkpoint, validation):
    model = load_candidate(checkpoint)
    model.roi_heads.nms_thresh = STOCK_NMS
    model_sha = sha256(checkpoint)
    before = prior_test()
    labels_sha = sha256(LABELS)
    assert labels_sha == before["patched_labels_sha256"]
    fixed = [[before["profiles"][str(iou)]["settings"][name] for name in CLASSES] for iou in EVALUATION_IOUS]
    calibrated = [dict(item) for item in fixed[1]]
    calibrated[TRUCK]["confidence"] = validation["truck_confidence_from_validation"]
    profiles = [*fixed, calibrated]
    eval_ious = [*EVALUATION_IOUS, .50]
    signature = {"checkpoint_sha256": model_sha, "labels_sha256": labels_sha,
                 "profiles": profiles, "eval_ious": eval_ious, "batch": 2}
    parts = OUT / "test_progress"
    parts.mkdir(exist_ok=True)
    totals, by_video = [], {}
    start = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as frames_zip, zipfile.ZipFile(LABELS) as labels_zip, ThreadPoolExecutor(max_workers=2) as pool:
        manifest, polygons = manifest_and_rois(frames_zip)
        for video in sorted(manifest["videos_included"]):
            length = manifest["per_video"][video]["frames"]
            path = parts / f"{video}.json"
            if path.exists():
                old = read_json(path)
                assert old["signature"] == signature and old["frames"] == length
                counts = np.asarray(old["counts"])
            else:
                counts = np.zeros((len(profiles), len(CLASSES), 3), dtype=np.int64)

                def decode(pos):
                    return [pool.submit(image_array, frames_zip, f"final_v268/frames/{video}/{j:06d}.jpg")
                            for j in range(pos, min(pos + 2, length))]

                with labels_zip.open(f"labels/roi/{video}.jsonl") as labels:
                    pending = decode(0)
                    for pos in range(0, length, 2):
                        images = [job.result().cuda().float().div_(255) for job in pending]
                        end = pos + len(images)
                        pending = decode(end)
                        for frame, output in zip(range(pos, end), predict(model, images, profiles), strict=True):
                            label = json.loads(next(labels))
                            assert (label["video_id"], label["frame_idx"]) == (video, frame)
                            gt, classes, _ = label_arrays(label)
                            roi = polygons[video](frame)
                            for k, ((rows, _), iou) in enumerate(zip(output, eval_ious, strict=True)):
                                counts[k] += score(rows, gt, classes, roi, iou)
                        if end % 300 == 0 or end == length:
                            print(f"CampusFlow {video}: {end}/{length} | {time.perf_counter()-start:.1f}s", flush=True)
                    assert next(labels, None) is None
                write_json(path, {"signature": signature, "frames": length, "counts": counts.tolist()})
            totals.append(counts)
            by_video[video] = length
    assert sum(by_video.values()) == before["frames"]
    all_counts = np.stack(totals).sum(axis=0)
    expected = [before["profiles"]["0.5"]["after"]["by_class"][name]["TP"]
                + before["profiles"]["0.5"]["after"]["by_class"][name]["FN"] for name in CLASSES]
    np.testing.assert_array_equal(all_counts[:, :, 0] + all_counts[:, :, 2],
                                  np.broadcast_to(expected, all_counts.shape[:-1]))
    points = {}
    for k, name in enumerate(("fixed_025", "fixed_050", "validation_calibrated_050")):
        iou = str(eval_ious[k])
        points[name] = {"iou": eval_ious[k], "settings": dict(zip(CLASSES, profiles[k], strict=True)),
                        "parent_fixed": before["profiles"][iou]["after"], "candidate": class_and_micro(all_counts[k])}
    write_json(OUT / "test_summary.json", {**signature, "frames": sum(by_video.values()), "results": points})
    print("CampusFlow evaluation verified on", sum(by_video.values()), "frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "smoke", "all"))
    args = parser.parse_args()
    configure()
    data = datasets()
    selection = prepare(data)
    if args.phase == "prepare":
        return
    if args.phase == "smoke":
        train(data, selection, probe=True)
        return
    checkpoint = train(data, selection)
    validate(data, selection, checkpoint, candidate=False)
    validation = validate(data, selection, checkpoint, candidate=True)
    evaluate_campusflow(checkpoint, validation)


if __name__ == "__main__":
    main()

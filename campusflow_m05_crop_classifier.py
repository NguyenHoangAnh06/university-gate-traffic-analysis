"""Train a vehicle crop classifier and test it as a second stage for M05."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time
import zipfile

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois, read_json, saved
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_class_thresholds import score
from campusflow_m05_frame_predictions import CHUNK, PREDICTIONS
from campusflow_m05_truck_finetune import LABELS, OUT as FINETUNE, SOURCES, TRUCK, datasets, stream_batches
from campusflow_relabel_eval import DESTINATION, class_and_micro, metrics
from detection_data.dataset import annotation_record
from detection_data.sources import sha256
from kaggle_baselines.runtime import save, seed_everything, write_json
from p05.evaluation import union_ioa
import run_inference


OUT = DESTINATION / "vehicle_crop_classifier"
CROP_CLASSES = ("car", "bus", "truck", "background")
VEHICLES = tuple(CLASSES.index(name) for name in CROP_CLASSES[:3])
TRUCK_CROP = CROP_CLASSES.index("truck")
SIZE = 128
NMS = .20
MIN_SCORE = .10
BASE_TRUCK = .79
EVAL_IOU = .50
SEED = 42
DEVICE = torch.device("cuda")


def crop(image, box):
    x1, y1, x2, y2 = map(float, box)
    dx, dy = (x2 - x1) * .12, (y2 - y1) * .12
    h, w = image.shape[:2]
    x1, y1 = max(0, int(np.floor(x1 - dx))), max(0, int(np.floor(y1 - dy)))
    x2, y2 = min(w, int(np.ceil(x2 + dx))), min(h, int(np.ceil(y2 + dy)))
    canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    if x2 <= x1 or y2 <= y1:
        return canvas
    factor = min(SIZE / (x2 - x1), SIZE / (y2 - y1))
    width, height = max(1, round((x2-x1)*factor)), max(1, round((y2-y1)*factor))
    resized = cv2.resize(image[y1:y2, x1:x2], (width, height), interpolation=cv2.INTER_LINEAR)
    x, y = (SIZE-width)//2, (SIZE-height)//2
    canvas[y:y+height, x:x+width] = resized
    return canvas


def boxes_from(ann, keys):
    return np.asarray([box["bbox_xyxy"] for key in keys for box in ann[key] if box.get("bbox_xyxy")],
                      dtype=np.float64).reshape(-1, 4)


def background_box(ann, row, rng):
    occupied = boxes_from(ann, ("positive_annotations", "other_annotations", "ignore_regions",
                                 "invalid_annotations"))
    width, height = row["width"], row["height"]
    vehicles = [a["bbox_xyxy"] for a in ann["positive_annotations"] if a["class_id"] in VEHICLES]
    if vehicles:
        a = rng.choice(vehicles)
        w, h = a[2]-a[0], a[3]-a[1]
    else:
        w, h = width * .1, height * .11
    w, h = max(18, w), max(18, h)
    if w >= width or h >= height:
        return None
    for _ in range(12):
        x, y = rng.uniform(0, width-w), rng.uniform(0, height-h)
        trial = np.array([x, y, x+w, y+h])
        if union_ioa(trial, occupied) < .025:
            return trial.tolist()
    return None


def pool_crops(dataset, hard, excluded_hashes, rng):
    pools = defaultdict(list)
    hard = {r["index"]: r for r in hard}
    with dataset.annotations.open("rb") as handle:
        for index, row in enumerate(dataset.rows):
            if row["sha256"] in excluded_hashes:
                continue
            ann = annotation_record(handle, row)
            for label, cid in zip(CROP_CLASSES, VEHICLES):
                suitable = [box["bbox_xyxy"] for box in ann["positive_annotations"]
                            if box["class_id"] == cid and min(np.subtract(box["bbox_xyxy"][2:],
                                                                         box["bbox_xyxy"][:2])) >= 9]
                if suitable:
                    pools[label].append((index, rng.choice(suitable), "ground_truth"))
            if index in hard:
                found = hard[index]
                box = np.asarray([found["bbox_xyxy"]], dtype=np.float64)
                positives = ann["positive_annotations"]
                reference = boxes_from(ann, ("positive_annotations",))
                overlaps = overlaps_xyxy(box, reference)[0]
                if len(overlaps) and max(overlaps) >= .5:
                    cls = CLASSES[positives[int(overlaps.argmax())]["class_id"]]
                    if cls in CROP_CLASSES[:3]:
                        pools["hard_" + cls].append((index, box[0].tolist(), "detector_box"))
                elif found["type"] == "background_candidate" and union_ioa(box[0], boxes_from(
                    ann, ("positive_annotations", "other_annotations", "ignore_regions", "invalid_annotations")
                )) < .15:
                    pools["hard_background"].append((index, box[0].tolist(), "mined_background"))
            if rng.random() < .19:
                picked = background_box(ann, row, rng)
                if picked is not None:
                    pools["background"].append((index, picked, "background"))
    return pools


def create_crops(data, selection):
    manifest = OUT / "crop_manifest.json"
    if manifest.exists():
        records = read_json(manifest)
        assert records["selection_sha256"] == sha256(FINETUNE / "selection.json")
        if all((OUT / row["crop"]).is_file() for row in records["crops"]):
            return records["crops"]
    rng = random.Random(SEED)
    excluded = {row["sha256"] for datasets in data["val"].values() for row in datasets.rows}
    limit = {"car": 1200, "bus": 850, "truck": 1200, "background": 650}
    records = []
    cv2.setNumThreads(0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for src in SOURCES:
            dataset = data["train"][src]
            pools = pool_crops(dataset, selection["sources"][src]["hard"], excluded, rng)
            by_image = defaultdict(list)
            index_to_crop = defaultdict(int)
            for cls in CROP_CLASSES:
                hard = pools["hard_" + cls]
                diverse = rng.sample(pools[cls], min(len(pools[cls]), limit[cls] - len(hard)))
                filename = OUT / "crops" / src / cls
                filename.mkdir(parents=True, exist_ok=True)
                for idx, box, kind in [*hard, *diverse]:
                    row = dataset.rows[idx]
                    index_to_crop[(idx, cls)] += 1
                    path = filename / f"{idx:06d}_{index_to_crop[(idx, cls)]}.jpg"
                    by_image[idx].append((box, path))
                    records.append({"dataset": src, "split": "train", "image_id": row["image_id"],
                                    "image": row["source_image_path"], "class": cls, "type": kind,
                                    "bbox_xyxy": box, "crop": path.relative_to(OUT).as_posix()})

            def extract(item):
                idx, wanted = item
                row = dataset.rows[idx]
                path = dataset.project_root / row["source_image_path"]
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img is None or img.shape[:2] != (row["height"], row["width"]):
                    raise ValueError(f"Could not decode {path}")
                for box, output in wanted:
                    if not cv2.imwrite(str(output), crop(img, box), [cv2.IMWRITE_JPEG_QUALITY, 92]):
                        raise OSError(f"Failed to write {output}")

            for _ in pool.map(extract, by_image.items()):
                pass
            print(src, dict(Counter(row["class"] for row in records if row["dataset"] == src)), flush=True)
    assert len(set(x["crop"] for x in records)) == len(records)
    write_json(manifest, {"selection_sha256": sha256(FINETUNE / "selection.json"), "crops": records})
    return records


class CropDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        img = cv2.imread(str(OUT / row["crop"]), cv2.IMREAD_COLOR)
        assert img.shape == (SIZE, SIZE, 3)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), CROP_CLASSES.index(row["class"])


def classifier(pretrained):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(CROP_CLASSES))
    return model.cuda()


def normalize(batch):
    values = batch.cuda().permute(0, 3, 1, 2).contiguous().float().div_(255)
    mean = values.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = values.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return (values - mean) / std


def fit(records):
    path = OUT / "crop_classifier.pt"
    signature = sha256(OUT / "crop_manifest.json")
    if path.exists():
        payload = torch.load(path, weights_only=True, map_location="cpu")
        assert payload["manifest_sha256"] == signature and tuple(payload["classes"]) == CROP_CLASSES
        model = classifier(False)
        model.load_state_dict(payload["model"], strict=True)
        return model.eval()
    model = classifier(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.001)
    loader = DataLoader(CropDataset(records), shuffle=True, batch_size=32, num_workers=0,
                        generator=torch.Generator().manual_seed(SEED))
    weights = Counter(row["class"] for row in records)
    scale = torch.tensor([(len(records)/weights[cls])**.5 for cls in CROP_CLASSES], device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=scale)
    model.train()
    for epoch in range(4):
        if epoch == 2:
            optimizer.param_groups[0]["lr"] = 7e-5
        loss_sum, n = 0.0, 0
        for batch, labels in loader:
            images = normalize(batch)
            flips = torch.rand(len(images), device=DEVICE) < .5
            images[flips] = images[flips].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels.cuda())
            if not torch.isfinite(loss):
                raise RuntimeError("Crop classifier produced a nonfinite loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            n += len(labels)
        print(f"Crop training epoch {epoch+1}/4: {n} crops, mean loss {loss_sum/n:.4f}", flush=True)
    save(path, {"model": model.state_dict(), "classes": CROP_CLASSES, "manifest_sha256": signature,
                "epochs": 4, "crop_size": SIZE})
    return model.eval()


def vehicles(rows):
    return rows[np.isin(rows[:, 5], VEHICLES) & (rows[:, 4].astype(np.float64) >= MIN_SCORE)]


@torch.inference_mode()
def probabilities(model, crops):
    if not crops:
        return np.empty(0, dtype=np.float32)
    data = torch.from_numpy(np.stack(crops))
    return np.concatenate([model(normalize(batch)).softmax(1)[:, TRUCK_CROP].cpu().numpy()
                           for batch in data.split(96)])


def chosen(rows, truck_probs, rescue, anchor_floor, pairwise=None, detector_support=None):
    anchors = np.flatnonzero((rows[:, 5] == TRUCK) & (rows[:, 4].astype(np.float64) >= BASE_TRUCK))
    anchors = anchors[truck_probs[anchors] >= anchor_floor]
    available = truck_probs >= rescue
    available[anchors] = False
    modified = np.flatnonzero(available)
    if not len(modified):
        return anchors, np.empty(0, dtype=np.int64)
    if pairwise is None:
        boxes = rows[:, :4].astype(np.float64)
        pairwise = overlaps_xyxy(boxes, boxes)
    if detector_support is not None:
        truck_signal = (rows[:, 5] == TRUCK) & (rows[:, 4].astype(np.float64) >= detector_support)
        supported = (pairwise[:, truck_signal] >= .50).any(axis=1)
        modified = modified[supported[modified]]
    suppress = (pairwise[:, anchors] > .50).any(axis=1)
    kept = []
    for index in modified[np.argsort(-truck_probs[modified], kind="stable")]:
        if not suppress[index]:
            kept.append(index)
            suppress |= pairwise[:, index] > .50
    return anchors, np.asarray(kept, dtype=np.int64)


def truck_counts(indices, overlap, ignore):
    matches = match_indices(overlap[indices], np.array([EVAL_IOU]))[0]
    tp = int(np.count_nonzero(matches >= 0))
    fp = int(np.count_nonzero((matches < 0) & ~ignore[indices]))
    return np.array((tp, fp, overlap.shape[1] - tp))


def from_output(result):
    return torch.cat((result["boxes"], result["scores"][:, None],
                      (result["labels"][:, None] - 1).to(result["boxes"])), dim=1).cpu().numpy()


@torch.inference_mode()
def validate(model, data, selection, *, conservative=False):
    report_folder = OUT / "conservative" if conservative else OUT
    path = report_folder / "validation.json"
    checkpoint_sha = sha256(OUT / "crop_classifier.pt")
    if path.exists():
        report = read_json(path)
        assert report["classifier_sha256"] == checkpoint_sha
        return report["selected"]
    detector = run_inference.load_model()
    detector.roi_heads.nms_thresh = NMS
    if conservative:
        thresholds = [(rescue, anchor, support)
                      for rescue in (.65, .85, .95, .985, .995)
                      for anchor in (0., .20, .40, .60)
                      for support in (.20, .35, .50, .65, .75)]
        thresholds.extend((1.01, anchor, None) for anchor in (0., .20, .40, .60))
    else:
        thresholds = [(rescue, anchor, None) for rescue in (.50, .65, .75, .85, .90, .94, .97, .985, .995)
                      for anchor in (0., .20, .40, .60) if anchor <= rescue]
    totals = np.zeros((len(thresholds), 3), dtype=np.int64)
    baseline = np.zeros(3, dtype=np.int64)
    coverage = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for src in SOURCES:
            val = data["val"][src]
            ids = selection["sources"][src]["validation"]
            coverage[src] = len(ids)
            for indices, batch in stream_batches(val, ids, pool):
                outputs = detector([sample[0].cuda() for sample in batch])
                for output, (image, target, meta) in zip(outputs, batch, strict=True):
                    rows = vehicles(from_output(output))
                    boxes = rows[:, :4].astype(np.float64)
                    pixels = np.ascontiguousarray(np.rint(image.permute(1, 2, 0).numpy()*255).astype(np.uint8))
                    prob = probabilities(model, [crop(pixels, box) for box in boxes])
                    truth_boxes = target["boxes"].numpy().astype(np.float64)
                    truth_truck = truth_boxes[target["labels"].numpy() == TRUCK + 1]
                    all_overlap = overlaps_xyxy(boxes, truth_boxes)
                    overlap = overlaps_xyxy(boxes, truth_truck)
                    ignore_regions = boxes_from(meta["annotations"], ("ignore_regions",))
                    ignore = np.array([bool(len(ignore_regions) and union_ioa(box, ignore_regions) >= .5)
                                       for box in boxes], dtype=bool)
                    ignore &= all_overlap.max(axis=1, initial=0) < .50
                    base = np.flatnonzero((rows[:, 5] == TRUCK) & (rows[:, 4].astype(np.float64) >= BASE_TRUCK))
                    baseline += truck_counts(base, overlap, ignore)
                    pairwise = overlaps_xyxy(boxes, boxes)
                    for k, (rescue, floor, support) in enumerate(thresholds):
                        old, add = chosen(rows, prob, rescue, floor, pairwise, detector_support=support)
                        totals[k] += truck_counts(np.concatenate((old, add)), overlap, ignore)
                pos = ids.index(indices[-1])+1
                if pos % 250 == 0 or pos == len(ids):
                    print(f"Crop validation {src}: {pos}/{len(ids)}", flush=True)
    rows = [{"rescue": rescue, "anchor_floor": floor, "detector_support": support, **metrics(counts)}
            for (rescue, floor, support), counts in zip(thresholds, totals, strict=True)]
    allowed = [row for row in rows if row["FP"] <= baseline[1]] if conservative else rows
    selected = max(allowed, key=lambda r: (r["f1"], r["recall"]))
    write_json(path, {"classifier_sha256": checkpoint_sha, "coverage": coverage,
                      "baseline": metrics(baseline), "selected": selected, "grid": rows,
                      "fp_budget": int(baseline[1]) if conservative else None})
    print(f"Validation truck F1 {metrics(baseline)['f1']:.4f} -> {selected['f1']:.4f}; "
          f"rescue {selected['rescue']}, keep floor {selected['anchor_floor']}", flush=True)
    return selected


def reconcile(rows, candidates, probs, operating, setting):
    active = rows[rows[:,4].astype(np.float64) >= operating[rows[:,5].astype(int)]]
    anchors, add = chosen(candidates, probs, setting["rescue"], setting["anchor_floor"],
                          detector_support=setting.get("detector_support"))
    old_truck = candidates[anchors].copy()
    promoted = candidates[add].copy()
    promoted[:, 4] = probs[add]
    promoted[:, 5] = TRUCK
    non_truck = active[active[:, 5] != TRUCK]
    if len(promoted):
        close = overlaps_xyxy(non_truck[:, :4].astype(np.float64),
                              promoted[:, :4].astype(np.float64)).max(axis=1, initial=0)
        non_truck = non_truck[~(np.isin(non_truck[:, 5], VEHICLES) & (close >= .50))]
    # Base trucks are matched first at their original scores, before newly rescued tracks.
    promoted[:, 4] *= .78
    merged = np.concatenate((non_truck, old_truck, promoted))
    return active, merged[np.argsort(-merged[:, 4], kind="stable")], len(add)


def test(model, setting, *, conservative=False):
    source = read_json(LABELS.with_name("ket_qua_cham_lai.json"))
    assert sha256(LABELS) == source["patched_labels_sha256"]
    config = source["profiles"]["0.5"]["settings"]
    operating = np.array([config[name]["confidence"] for name in CLASSES])
    assert operating[TRUCK] == BASE_TRUCK
    checkpoint_sha = sha256(OUT / "crop_classifier.pt")
    signature = {"classifier_sha256": checkpoint_sha, "labels_sha256": source["patched_labels_sha256"],
                 "operating_conf": operating.tolist(), "nms": NMS,
                 "rescue": setting["rescue"], "anchor_floor": setting["anchor_floor"]}
    report_folder = OUT / "conservative" if conservative else OUT
    if conservative:
        signature["detector_support"] = setting["detector_support"]
    progress = report_folder / "campusflow_by_video"
    progress.mkdir(parents=True, exist_ok=True)
    summary = {}
    start = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as frames_zip, zipfile.ZipFile(LABELS) as label_zip, ThreadPoolExecutor(max_workers=4) as pool:
        manifest, polygons = manifest_and_rois(frames_zip)
        for video in sorted(manifest["videos_included"]):
            count = manifest["per_video"][video]["frames"]
            target = progress / f"{video}.json"
            if target.exists():
                prior = read_json(target)
                assert prior["signature"] == signature and prior["frames"] == count
                summary[video] = prior
                continue
            before = np.zeros((len(CLASSES), 3), dtype=np.int64)
            after = np.zeros_like(before)
            promoted = 0

            def frame_crops(item):
                frame, frame_boxes = item
                if not len(frame_boxes):
                    return []
                jpeg = frames_zip.read(f"final_v268/frames/{video}/{frame:06d}.jpg")
                img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                return [cv2.cvtColor(crop(img, box), cv2.COLOR_BGR2RGB) for box in frame_boxes]

            with label_zip.open(f"labels/roi/{video}.jsonl") as labels:
                for lo in range(0, count, CHUNK):
                    path = PREDICTIONS / f"{video}_{lo:06d}.npz"
                    with np.load(path, allow_pickle=False) as cache:
                        frames, p, offsets = (cache[key] for key in ("frames", "rows", "offsets"))
                        info = json.loads(cache["signature"].item())
                        assert info["nms"] == NMS and info["checkpoint_sha256"] == run_inference.EXPECTED_HASH
                        assert info["labels_sha256"] == source["original_labels_sha256"]
                    all_rows = []
                    selected = []
                    regions = []
                    for i, frame in enumerate(frames):
                        roi = polygons[video](int(frame))
                        rows = p[offsets[i]:offsets[i+1]]
                        roi_mask = saved.in_roi(rows[:, :4].astype(np.float64), roi)
                        rows = rows[roi_mask]
                        all_rows.append(rows)
                        selected.append(vehicles(rows))
                        regions.append(roi)
                    items = zip(frames, (row[:, :4] for row in selected), strict=True)
                    image_crops = list(pool.map(frame_crops, items))
                    probs = probabilities(model, [c for img in image_crops for c in img])
                    cursor = 0
                    for frame, rows, candidates, roi in zip(frames, all_rows, selected, regions, strict=True):
                        label = json.loads(next(labels))
                        assert (label["video_id"], label["frame_idx"]) == (video, frame)
                        gt, classes, _ = label_arrays(label)
                        end = cursor + len(candidates)
                        before_rows, after_rows, num = reconcile(rows, candidates, probs[cursor:end], operating, setting)
                        cursor = end
                        before += score(before_rows, gt, classes, roi, EVAL_IOU)
                        after += score(after_rows, gt, classes, roi, EVAL_IOU)
                        promoted += num
                    assert cursor == len(probs)
                    if (int(frames[-1])+1) % 600 == 0 or int(frames[-1])+1 == count:
                        print(f"Crop test {video}: {int(frames[-1])+1}/{count} | {time.perf_counter()-start:.1f}s", flush=True)
                assert next(labels, None) is None
            record = {"signature": signature, "frames": count, "before": before.tolist(),
                      "after": after.tolist(), "promoted": promoted}
            write_json(target, record)
            summary[video] = record

    frames = sum(row["frames"] for row in summary.values())
    assert frames == source["frames"]
    before = np.sum([row["before"] for row in summary.values()], axis=0)
    after = np.sum([row["after"] for row in summary.values()], axis=0)
    assert metrics(before[TRUCK]) == source["profiles"]["0.5"]["after"]["by_class"]["truck"]
    np.testing.assert_array_equal(before[:,0] + before[:,2], after[:,0] + after[:,2])
    write_json(report_folder / "test_summary.json", {
        "signature": signature, "frames": frames, "evaluation_iou": EVAL_IOU,
        "baseline": class_and_micro(before), "with_crop": class_and_micro(after), "by_video": summary,
    })
    print("Crop classifier verified on", frames, "frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "all", "conservative"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    seed_everything(SEED, DEVICE)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    data = datasets()
    selection = read_json(FINETUNE / "selection.json")
    records = create_crops(data, selection)
    if args.phase != "prepare":
        model = fit(records)
        conservative = args.phase == "conservative"
        setting = validate(model, data, selection, conservative=conservative)
        test(model, setting, conservative=conservative)


if __name__ == "__main__":
    main()

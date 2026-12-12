"""Baseline patch sampling and multi-scale sliding-window inference."""
import bisect
import math
import random

import numpy as np
import torch
from torch.nn.functional import interpolate
from torchvision.ops import batched_nms

from detection_data.dataset import PROFILES
from kaggle_baselines.models import PROTOCOL

BACKGROUND = PROFILES["sliding_window"].background_label
SCALES = (32, 64, 128, 256)
PATCH_SIZE = 96


def patch_labels(windows, gt, ignore, uncertain, *, complete_geometry=True):
    """Classify candidate negatives by positive intersection area; edges may touch."""
    def intersects(boxes):
        return ((np.minimum(windows[:, None, 2:], boxes[None, :, 2:]) >
                 np.maximum(windows[:, None, :2], boxes[None, :, :2])).all(axis=2)).any(axis=1)

    labels = np.full(len(windows), "negative", dtype="<U9")
    labels[intersects(gt) | intersects(uncertain) | (not complete_geometry)] = "ambiguous"
    labels[intersects(ignore)] = "ignore"
    return labels


def image_patches(row, annotations, seed):
    positive = annotations["positive_annotations"]
    gt = np.asarray([item["bbox_xyxy"] for item in positive], dtype=float).reshape(-1, 4)
    ignore = np.asarray([item["bbox_xyxy"] for item in annotations["ignore_regions"]],
                        dtype=float).reshape(-1, 4)
    uncertain = np.asarray([item["bbox_xyxy"] for item in annotations["other_annotations"]
                            if item["other_kind"] != "known_out_of_scope"], dtype=float).reshape(-1, 4)
    # Unknown geometry cannot certify background. Degenerate source ID 0 has
    # no area and follows P05's existing decision to preserve metadata only.
    complete = (not any(item["source_role"] != "ignore" for item in annotations["invalid_annotations"])
                and row["annotation_status"] in {"labeled", "no_target", "partial_gt", "ignore_only"})
    crops = np.concatenate((np.floor(gt[:, :2]), np.ceil(gt[:, 2:])), axis=1).astype(np.int32)
    labels = np.asarray([item["class_id"] for item in positive], dtype=np.int32)
    rng = random.Random((seed << 32) + row["numeric_image_id"])
    width, height = row["width"], row["height"]
    scales = [scale for scale in SCALES if scale <= min(width, height)]
    candidates = []
    if complete and scales:
        for _ in range(32):
            size = rng.choice(scales)
            x, y = rng.randrange(width - size + 1), rng.randrange(height - size + 1)
            candidates.append((x, y, x + size, y + size))
    windows = np.asarray(list(dict.fromkeys(candidates)), dtype=np.int32).reshape(-1, 4)
    negative = windows[patch_labels(windows, gt, ignore, uncertain, complete_geometry=complete) == "negative"][:4]
    return np.concatenate((np.column_stack((crops, labels)),
                           np.column_stack((negative, np.full(len(negative), BACKGROUND, dtype=np.int32)))))


class WindowDataset:
    def __init__(self, sources, seed, *, include_image_id=False):
        self.sources = sources
        self.include_image_id = include_image_id
        self.groups = []
        self.offsets = [0]
        self.stats = {}
        self.cached_key = None
        self.cached_image = None
        for source, dataset in sources.items():
            source_stats = dict(source_images=len(dataset), contributing_images=0, positive=0, negative=0)
            with dataset.annotations.open("rb") as stream:
                for index, row in enumerate(dataset.rows):
                    patches = image_patches(row, dataset.read_annotation(stream, row), seed)
                    if len(patches):
                        self.groups.append((source, index, patches))
                        self.offsets.append(self.offsets[-1] + len(patches))
                        source_stats["contributing_images"] += 1
                        negative = int((patches[:, 4] == BACKGROUND).sum())
                        source_stats["negative"] += negative
                        source_stats["positive"] += len(patches) - negative
            self.stats[source] = source_stats

    def __len__(self):
        return self.offsets[-1]

    def order(self, generator):
        # Shuffle source images, then each image's complete patch list. Keep
        # image-local runs so lazy crops can reuse a single JPEG decode.
        for group in torch.randperm(len(self.groups), generator=generator).tolist():
            start, end = self.offsets[group:group + 2]
            yield from (start + index for index in torch.randperm(end - start, generator=generator).tolist())

    def __getitem__(self, index):
        group = bisect.bisect_right(self.offsets, index) - 1
        source, image_index, patches = self.groups[group]
        if self.cached_key != (source, image_index):
            self.cached_image, _, _ = self.sources[source][image_index]
            self.cached_key = (source, image_index)
        x1, y1, x2, y2, label = patches[index - self.offsets[group]]
        sample = crop(self.cached_image, (x1, y1, x2, y2)), int(label)
        if self.include_image_id:
            return (*sample, self.sources[source].rows[image_index]["image_id"])
        return sample


def crop(image, bounds):
    x1, y1, x2, y2 = bounds
    return interpolate(image[None, :, y1:y2, x1:x2], size=(PATCH_SIZE, PATCH_SIZE),
                       mode="bilinear", align_corners=False, antialias=True)[0]


def normalize(images):
    mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (images - mean) / std


def grid(width, height):
    def starts(edge, size):
        last = edge - size
        return sorted({*range(0, last + 1, max(1, math.floor(size * 0.75))), last})

    return [(x, y, x + size, y + size) for size in SCALES if size <= min(width, height)
            for y in starts(height, size) for x in starts(width, size)]


def predict(model, image, batch_size):
    windows = grid(image.shape[-1], image.shape[-2])
    scores = []
    for start in range(0, len(windows), batch_size):
        patches = torch.stack([crop(image, window) for window in windows[start:start + batch_size]])
        scores.append(model(normalize(patches)).float().softmax(dim=-1)[:, :BACKGROUND])
    if not scores:
        return {"boxes": image.new_empty((0, 4)), "scores": image.new_empty(0),
                "labels": torch.empty(0, dtype=torch.long, device=image.device)}
    scores = torch.cat(scores)
    # Rank each scale before class-wise NMS, mirroring dense-head candidate limits.
    boxes = image.new_tensor(windows)
    sizes = boxes[:, 2] - boxes[:, 0]
    candidate_indices = []
    for size in SCALES:
        indices = torch.where(sizes == size)[0]
        flat = scores[indices].flatten()
        ranked = flat.argsort(descending=True, stable=True)[:PROTOCOL["topk_candidates"]]
        ranked = ranked[flat[ranked] > PROTOCOL["score_threshold"]]
        candidate_indices.append(indices[ranked // BACKGROUND] * BACKGROUND + ranked % BACKGROUND)
    indices = torch.cat(candidate_indices)
    selected_boxes, selected_scores, labels = boxes[indices // BACKGROUND], scores.flatten()[indices], indices % BACKGROUND
    keep = batched_nms(selected_boxes, selected_scores, labels, PROTOCOL["nms_threshold"])[:PROTOCOL["max_detections"]]
    return {"boxes": selected_boxes[keep], "scores": selected_scores[keep], "labels": labels[keep]}

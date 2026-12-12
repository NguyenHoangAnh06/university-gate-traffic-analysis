"""Torchvision RetinaNet and the two training-only Ignore adapters."""

import hashlib
import math
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torchvision.models.detection import RetinaNet_ResNet50_FPN_Weights, retinanet_resnet50_fpn
from torchvision.models.detection._utils import Matcher
from torchvision.models.detection.retinanet import RetinaNetHead
from torchvision.models.detection.transform import GeneralizedRCNNTransform, resize_boxes
from torchvision.ops import box_iou

WEIGHTS = RetinaNet_ResNet50_FPN_Weights.COCO_V1
WEIGHT_NAME = WEIGHTS.url.rsplit("/", 1)[-1]
WEIGHT_SHA256 = "eeacb38b7cec8cf93c57867e05eaab621047f19b0d2ec5accaa405f690da15b7"


def rectangle_union(boxes, height, width, *, protect):
    """Rasterize a union. Protect all intersecting GT pixels; mask only full Ignore pixels."""
    boxes = boxes[(boxes[:, 2:] > boxes[:, :2]).all(dim=1)]
    if protect:
        low, high = boxes[:, :2].floor(), boxes[:, 2:].ceil()
    else:
        low, high = boxes[:, :2].ceil(), boxes[:, 2:].floor()
    bounds = boxes.new_tensor([width, height])
    low = low.clamp(min=0).minimum(bounds).to(torch.int64)
    high = high.clamp(min=0).minimum(bounds).to(torch.int64)
    valid = (high > low).all(dim=1)
    x1, y1 = low[valid].unbind(dim=1)
    x2, y2 = high[valid].unbind(dim=1)
    stride = width + 1
    grid = torch.zeros((height + 1) * stride, device=boxes.device, dtype=torch.int32)
    corners = torch.cat((y1 * stride + x1, y2 * stride + x2, y1 * stride + x2, y2 * stride + x1))
    counts = torch.ones_like(x1, dtype=torch.int32)
    grid.scatter_add_(0, corners, torch.cat((counts, counts, -counts, -counts)))
    return grid.reshape(height + 1, stride)[:-1, :-1].cumsum(0, dtype=torch.int32).cumsum(1, dtype=torch.int32) > 0


def protected_pixels(image, ignore, gt):
    """Fill permitted pixels with normalized RGB zero (the stock channel means)."""
    height, width = image.shape[-2:]
    ignored = rectangle_union(ignore, height, width, protect=False)
    protected = rectangle_union(gt, height, width, protect=True)
    mask = ignored & ~protected
    return image.masked_fill(mask, 0), mask


def background_inside(anchors, matched, regions):
    """Select only matcher background with a center inside a half-open ID 0 region."""
    centers = (anchors[:, :2].float() + anchors[:, 2:].float()) * 0.5
    valid = regions[(regions[:, 2:] > regions[:, :2]).all(dim=1)]
    selected = torch.zeros_like(matched, dtype=torch.bool)
    for chunk in valid.split(16):
        if chunk.numel():
            points = centers[:, None, :]
            selected |= ((points >= chunk[None, :, :2]) & (points < chunk[None, :, 2:])).all(-1).any(-1)
    return selected & (matched == Matcher.BELOW_LOW_THRESHOLD)


class IgnoreTransform(GeneralizedRCNNTransform):
    def __init__(self, stock, experiment):
        super().__init__(stock.min_size, stock.max_size, stock.image_mean, stock.image_std,
                         size_divisible=stock.size_divisible, fixed_size=stock.fixed_size)
        self.experiment = experiment
        self.pixel_counts = []

    def forward(self, images, targets=None):
        self.pixel_counts = []
        return super().forward(images, targets)

    def resize(self, image, target=None):
        original_size = image.shape[-2:]
        image, target = super().resize(image, target)
        if self.training and target is not None and self.experiment == "IG02":
            regions = resize_boxes(target["ignore_boxes"], original_size, image.shape[-2:])
            pixels = image.shape[-2] * image.shape[-1]
            if regions.numel():
                image, mask = protected_pixels(image, regions, target["boxes"])
                self.pixel_counts.append((mask.sum().detach(), pixels))
            else:
                self.pixel_counts.append((image.new_zeros((), dtype=torch.int64), pixels))
        if self.training and target is not None and self.experiment == "IG03":
            target["ignore_boxes"] = resize_boxes(target["ignore_boxes"], original_size, image.shape[-2:])
        return image, target


class ExperimentHead(RetinaNetHead):
    """Keep the stock head modules and adapt only their loss inputs."""

    def __init__(self, stock, experiment):
        nn.Module.__init__(self)
        self.classification_head = stock.classification_head
        self.regression_head = stock.regression_head
        self.experiment = experiment
        self.anchor_counts = None

    def compute_loss(self, targets, head_outputs, anchors, matched_idxs):
        classification_matches, counts = [], []
        for target, boxes, matched in zip(targets, anchors, matched_idxs, strict=True):
            if self.experiment == "IG03":
                removed = background_inside(boxes, matched, target["ignore_boxes"])
                cls_matches = matched.masked_fill(removed, Matcher.BETWEEN_THRESHOLDS)
            else:
                cls_matches = matched
                removed = torch.zeros_like(matched, dtype=torch.bool)
            classification_matches.append(cls_matches)
            counts.append(torch.stack(((matched >= 0).sum(), (matched == Matcher.BELOW_LOW_THRESHOLD).sum(),
                                       (matched == Matcher.BETWEEN_THRESHOLDS).sum(), removed.sum())))
        self.anchor_counts = torch.stack(counts).sum(0).detach()
        return {
            "classification": self.classification_head.compute_loss(targets, head_outputs, classification_matches),
            "bbox_regression": self.regression_head.compute_loss(targets, head_outputs, anchors, matched_idxs),
        }


@torch.no_grad()
def cpu_match(matcher, gt, anchors):
    """Build the stock IoU matrix in CPU chunks and run the unmodified stock Matcher."""
    gt = gt.to(device="cpu", dtype=torch.float32)
    boxes = anchors.to(device="cpu", dtype=torch.float32)
    matrix = torch.empty((len(gt), len(boxes)), dtype=torch.float32)
    step = max(1, 4_000_000 // len(boxes))
    for start in range(0, len(gt), step):
        block = gt[start:start + step]
        matrix[start:start + len(block)] = box_iou(block, boxes)
    return matcher(matrix).to(anchors.device)


def loss_with_matching_memory_guard(model, targets, head_outputs, anchors):
    offload = [boxes.is_cuda and len(boxes) * len(target["boxes"]) > model.match_offload_pairs
               for target, boxes in zip(targets, anchors, strict=True)]
    model.match_offload_images = sum(offload)
    if not model.match_offload_images:
        return type(model).compute_loss(model, targets, head_outputs, anchors)
    matches = []
    for target, boxes, use_cpu in zip(targets, anchors, offload, strict=True):
        gt = target["boxes"]
        if use_cpu:
            values = cpu_match(model.proposal_matcher, gt, boxes)
        elif len(gt):
            values = model.proposal_matcher(box_iou(gt, boxes))
        else:
            values = torch.full((len(boxes),), Matcher.BELOW_LOW_THRESHOLD, dtype=torch.int64, device=boxes.device)
        matches.append(values)
    return model.head.compute_loss(targets, head_outputs, anchors, matches)


def make_model(config, experiment, *, pretrained=True):
    if experiment not in ("IG01", "IG02", "IG03"):
        raise ValueError(f"Unknown experiment {experiment}")
    if pretrained:
        cache = Path(config["cache"])
        weights = cache / "checkpoints" / WEIGHT_NAME
        if not weights.is_file():
            raise FileNotFoundError(f"Place the official COCO weights in {weights}")
        with weights.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != WEIGHT_SHA256:
                raise ValueError(f"Unexpected checkpoint hash for {weights}")
        torch.hub.set_dir(str(cache))
    stock = retinanet_resnet50_fpn(
        weights=WEIGHTS if pretrained else None, weights_backbone=None,
        trainable_backbone_layers=config["trainable_backbone_layers"] if pretrained else None,
        min_size=config["min_size"], max_size=config["max_size"], score_thresh=config["score_threshold"],
        nms_thresh=config["nms_threshold"], detections_per_img=config["max_detections"],
        topk_candidates=config["topk_candidates"],
    )
    classification = stock.head.classification_head
    previous = classification.cls_logits
    classification.num_classes = 5
    classification.cls_logits = nn.Conv2d(previous.in_channels, classification.num_anchors * 5,
                                         kernel_size=3, stride=1, padding=1)
    nn.init.normal_(classification.cls_logits.weight, std=0.01)
    nn.init.constant_(classification.cls_logits.bias, -math.log(99))
    stock.head = ExperimentHead(stock.head, experiment)
    stock.transform = IgnoreTransform(stock.transform, experiment)
    stock.match_offload_pairs = config["match_offload_pairs"]
    stock.match_offload_images = 0
    stock.compute_loss = MethodType(loss_with_matching_memory_guard, stock)
    return stock


def initialization_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode("ascii"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
